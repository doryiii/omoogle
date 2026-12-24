#!/usr/bin/env python3
"""YouTube channel sync and incremental video indexer."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import logging
import os
import signal
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import discord.utils

from channel_config import (
    CHANNEL_NAME,
    CHANNEL_URL,
    DEFAULT_DB_FILENAME,
    SYNC_LOCK_FILENAME,
    normalize_channel_url,
)
from omo_index import (
    embed_pending_segments,
    ensure_omo_schema,
    is_video_fully_indexed,
    upsert_video_and_segments,
)
from omo_media import (
    VALID_YT_ID_RE,
    VIDS_ROOT,
    WORKSPACE_DIR,
    ServiceConfig,
    VideoMeta,
    add_service_cli_args,
    atomic_write_text,
    build_video_segments,
    discover_videos,
    extract_deduped_keyframes,
    iter_completed_video_files,
    parse_service_config_or_error,
    transcribe_video,
)
from omo_vlm import analyze_video_segments_parallel

CHANNEL_HANDLE = normalize_channel_url(CHANNEL_URL)
ARCHIVE_FILE = VIDS_ROOT / "download_archive.txt"
DEFAULT_PROD_DB = WORKSPACE_DIR / DEFAULT_DB_FILENAME
SYNC_LOCK_FILE = WORKSPACE_DIR / SYNC_LOCK_FILENAME
YTDLP_FILENAME_TEMPLATE = ("%(upload_date>%Y-%m-%d,release_date>%Y-%m-%d|1970-01-01)s - "
                           "%(title).150B [%(id)s].%(ext)s")

log = logging.getLogger("sync_channel")
_asr_lock = threading.Lock()


def ingest_one_media(
    meta: VideoMeta,
    services: ServiceConfig,
    force: bool = False,
) -> tuple[VideoMeta, list[dict], list[dict]]:
  """Runs serialized ASR alongside concurrent keyframe extraction, segmentation, and VLM."""

  def _do_asr():
    with _asr_lock:
      return transcribe_video(meta, crispasr_url=services.crispasr_url, force=force)

  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    f_asr = pool.submit(_do_asr)
    f_kfs = pool.submit(extract_deduped_keyframes, meta, force=force)
    asr = f_asr.result()
    kfs = f_kfs.result()
  segs = build_video_segments(meta, asr, kfs)
  vlm_workers = 1 if len(segs) == 1 else 3
  vlms = analyze_video_segments_parallel(
      meta,
      segs,
      vlm_url=services.vlm_url,
      vlm_model=services.vlm_model,
      max_workers=vlm_workers,
      force=force,
  )
  return meta, segs, vlms


@contextlib.contextmanager
def acquire_sync_flock(lock_path: Path = SYNC_LOCK_FILE, blocking: bool = True):
  lock_path.parent.mkdir(parents=True, exist_ok=True)
  f = lock_path.open("a+", encoding="utf-8")
  try:
    flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(f.fileno(), flags)
    yield True
  except BlockingIOError:
    yield False
  finally:
    try:
      fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except OSError:
      pass
    f.close()


def _remove_video_media_files(video_path: Path, vids_root: Path = VIDS_ROOT) -> bool:
  """Deletes a raw video file (and companion .info.json) confined inside vids_root."""
  removed = False
  root_resolved = vids_root.resolve()
  for target in (video_path, video_path.with_suffix(".info.json")):
    try:
      if target.is_symlink() or not target.exists() or not target.is_file():
        continue
      resolved = target.resolve()
      if not resolved.is_relative_to(root_resolved):
        continue
      if resolved.name == ARCHIVE_FILE.name:
        continue
      resolved.unlink()
      removed = removed or (target == video_path)
    except OSError as e:
      log.warning("Failed removing %s: %s", target, e)
  return removed


def seed_download_archive(
    vids_root: Path = VIDS_ROOT,
    archive_file: Path = ARCHIVE_FILE,
    db_path: Path | None = None,
) -> int:
  """Records every completed [VIDEO_ID] on disk and in db_path into download_archive.txt."""
  vids_root.mkdir(parents=True, exist_ok=True)
  ordered_lines: list[str] = []
  existing_set: set[str] = set()

  if archive_file.exists():
    for raw in archive_file.read_text(encoding="utf-8", errors="replace").splitlines():
      ln = raw.strip()
      if ln and ln not in existing_set:
        existing_set.add(ln)
        ordered_lines.append(ln)

  candidate_ids: list[str] = [vid for vid, _, _, _ in iter_completed_video_files(vids_root)]
  if db_path is not None and db_path.exists() and db_path.stat().st_size > 0:
    try:
      conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
      try:
        rows = conn.execute("SELECT video_id FROM videos ORDER BY rowid ASC").fetchall()
        candidate_ids.extend(str(r[0]) for r in rows if VALID_YT_ID_RE.match(str(r[0] or "")))
      finally:
        conn.close()
    except sqlite3.Error as e:
      log.warning("Failed reading indexed video IDs from %s: %s", db_path, e)

  added = 0
  for vid in candidate_ids:
    entry = f"youtube {vid}"
    if entry not in existing_set:
      existing_set.add(entry)
      ordered_lines.append(entry)
      added += 1

  if added > 0:
    atomic_write_text(archive_file, "\n".join(ordered_lines) + "\n")
  return added


def _is_default_prod_db(db_path: Path | None) -> bool:
  return db_path is not None and db_path.resolve() == DEFAULT_PROD_DB.resolve()


@contextlib.contextmanager
def _temporary_cookie_copy(cookies_file: str):
  """Copies `cookies_file` to a private 0600 temp file so yt-dlp never mutates or fails on 0400."""
  if not cookies_file:
    yield ""
    return
  data = Path(cookies_file).read_bytes()
  fd, tmp_name = tempfile.mkstemp(prefix=".ytdlp_cookies_", suffix=".txt")
  try:
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as f:
      f.write(data)
    yield tmp_name
  finally:
    with contextlib.suppress(OSError):
      os.unlink(tmp_name)


def _run_cancellable_subprocess(
    cmd: list[str],
    timeout_s: float,
    cancel_event: Optional[threading.Event] = None,
) -> int:
  """Runs `cmd` in its own process group so timeouts or shutdown cleanly terminate all children."""
  proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, start_new_session=True)
  deadline = time.monotonic() + timeout_s
  try:
    while True:
      rc = proc.poll()
      if rc is not None:
        return rc
      if cancel_event is not None and cancel_event.is_set():
        _terminate_process_group(proc)
        return -2
      rem = deadline - time.monotonic()
      if rem <= 0.0:
        _terminate_process_group(proc)
        raise subprocess.TimeoutExpired(cmd, timeout_s)
      time.sleep(min(0.4, rem))
  except BaseException:
    if proc.poll() is None:
      _terminate_process_group(proc)
    raise


def _terminate_process_group(proc: subprocess.Popen) -> None:
  with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
    os.killpg(proc.pid, signal.SIGTERM)
  try:
    proc.wait(timeout=1.5)
  except subprocess.TimeoutExpired:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
      os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
      proc.wait(timeout=1.0)


def download_new_channel_videos(
    vids_root: Path = VIDS_ROOT,
    archive_file: Path = ARCHIVE_FILE,
    db_path: Path | None = DEFAULT_PROD_DB,
    cookies_file: str = "",
    rate_limit: str = "8M",
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, int]:
  """Checks /shorts, /videos, and /streams for any uploads not yet in download_archive.txt."""
  seed_db = db_path if (archive_file != ARCHIVE_FILE or _is_default_prod_db(db_path)) else None
  seeded = seed_download_archive(vids_root, archive_file, db_path=seed_db)
  if seeded:
    log.info("Seeded %d videos into %s", seeded, archive_file)

  videos_dir = (vids_root / "vids") if (vids_root / "vids").exists() else (vids_root / "videos")
  streams_dir = vids_root / "streams"

  tabs = [
      ("shorts", f"{CHANNEL_HANDLE}/shorts", vids_root / "shorts"),
      ("videos", f"{CHANNEL_HANDLE}/videos", videos_dir),
      ("streams", f"{CHANNEL_HANDLE}/streams", streams_dir),
  ]

  rc_by_tab: dict[str, int] = {}
  for tab_name, url, out_dir in tabs:
    if cancel_event is not None and cancel_event.is_set():
      break
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(out_dir / YTDLP_FILENAME_TEMPLATE)
    with _temporary_cookie_copy(cookies_file) as runtime_cookies:
      cmd = [
          "yt-dlp",
          "--ignore-config",
          "--no-progress",
          "--socket-timeout",
          "30",
          "--download-archive",
          str(archive_file),
          "--match-filter",
          "live_status!=?is_live & live_status!=?is_upcoming & live_status!=?post_live",
          "--write-info-json",
          "--no-write-playlist-metafiles",
          "--no-overwrites",
          "--continue",
          "--ignore-errors",
          "--limit-rate",
          rate_limit,
          "-o",
          out_tmpl,
      ]
      if runtime_cookies:
        cmd.extend(["--cookies", runtime_cookies])
      cmd.extend(["--", url])
      log.info("Checking %s: %s...", tab_name, url)
      try:
        rc = _run_cancellable_subprocess(cmd, timeout_s=7200.0, cancel_event=cancel_event)
        rc_by_tab[tab_name] = rc
        if rc != 0:
          log.warning("yt-dlp exited with code %d on %s", rc, tab_name)
      except subprocess.TimeoutExpired:
        log.warning("yt-dlp timed out on %s", tab_name)
        rc_by_tab[tab_name] = -1

  seed_download_archive(vids_root, archive_file, db_path=seed_db)
  return rc_by_tab


def index_unindexed_videos(
    services: ServiceConfig,
    db_path: Path = DEFAULT_PROD_DB,
    vids_root: Path = VIDS_ROOT,
    delete_indexed_media: Optional[bool] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
  """Ingests completed videos on disk not yet in db_path, embeds them, and removes raw media."""
  allow_cleanup = (_is_default_prod_db(db_path)
                   if delete_indexed_media is None else bool(delete_indexed_media))
  archive_target = vids_root / "download_archive.txt"
  conn = sqlite3.connect(str(db_path), timeout=30.0)
  t0 = time.time()
  new_segs = 0
  ingested_vids = 0
  failed_vids = 0
  embedded_segs = 0
  deleted_vids = 0
  try:
    ensure_omo_schema(conn)
    indexed_vids = {r[0] for r in conn.execute("SELECT video_id FROM videos").fetchall()}
    conn.commit()
    all_vids = discover_videos(vids_root)
    new_vids = [v for v in all_vids if v.video_id not in indexed_vids]

    if new_vids:
      log.info("Indexing %d new videos into %s", len(new_vids), db_path.name)
      for idx, meta in enumerate(new_vids, start=1):
        if cancel_event is not None and cancel_event.is_set():
          break
        try:
          _, segs, vlms = ingest_one_media(meta, services=services, force=False)
          if not segs:
            failed_vids += 1
            log.warning("[%d/%d] Skipping %s (0 segments produced)", idx, len(new_vids),
                        meta.video_id)
            continue
          non_skipped = [v for v in vlms if not v.get("skipped")]
          vlm_errors = sum(1 for v in non_skipped if "error" in v)
          if vlm_errors > 0:
            failed_vids += 1
            log.warning(
                "[%d/%d] Skipping %s (VLM failed on %d/%d segments; succeeded segments cached)",
                idx,
                len(new_vids),
                meta.video_id,
                vlm_errors,
                len(non_skipped),
            )
            continue
          sids = upsert_video_and_segments(conn, meta, segs, vlms)
          v_emb = embed_pending_segments(
              db_path,
              omnievie_url=services.omnievie_url,
              video_id=meta.video_id,
          )
          new_segs += len(sids)
          embedded_segs += v_emb["embedded"]
          ingested_vids += 1
          if allow_cleanup and v_emb["failed"] == 0 and is_video_fully_indexed(conn, meta.video_id):
            seed_download_archive(vids_root, archive_target, db_path=db_path)
            if _remove_video_media_files(meta.path, vids_root=vids_root):
              deleted_vids += 1
          log.info(
              "[%d/%d] %s %s -> %d segments (%d embedded) (%s)",
              idx,
              len(new_vids),
              meta.kind,
              meta.video_id,
              len(sids),
              v_emb["embedded"],
              meta.clean_title[:50],
          )
        except Exception as e:
          with contextlib.suppress(sqlite3.Error):
            conn.rollback()
          failed_vids += 1
          log.error("[%d/%d] Failed ingesting %s: %s", idx, len(new_vids), meta.video_id, e)
  finally:
    conn.close()

  # Catch up any previously ingested segments left un-embedded by an interrupted run
  tail_emb = embed_pending_segments(db_path, omnievie_url=services.omnievie_url, force=False)
  embedded_segs += tail_emb["embedded"]
  if allow_cleanup and tail_emb["failed"] == 0:
    on_disk = list(iter_completed_video_files(vids_root))
    if on_disk:
      seed_download_archive(vids_root, archive_target, db_path=db_path)
      conn_ro = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
      try:
        for vid, _, _, path in on_disk:
          if is_video_fully_indexed(conn_ro, vid) and _remove_video_media_files(
              path, vids_root=vids_root):
            deleted_vids += 1
      finally:
        conn_ro.close()

  return {
      "new_videos": ingested_vids,
      "failed_videos": failed_vids,
      "new_segments": new_segs,
      "embedded_segments": embedded_segs,
      "deleted_videos": deleted_vids,
      "elapsed_s": round(time.time() - t0, 2),
  }


def run_sync_cycle(
    services: ServiceConfig,
    db_path: Path = DEFAULT_PROD_DB,
    blocking_lock: bool = True,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
  with acquire_sync_flock(blocking=blocking_lock) as acquired:
    if not acquired:
      log.info("Sync already running; skipping")
      return {"skipped_locked": True, "new_videos": 0, "embedded_segments": 0}
    download_new_channel_videos(
        db_path=db_path,
        cookies_file=services.cookies_file,
        cancel_event=cancel_event,
    )
    if cancel_event is not None and cancel_event.is_set():
      return {"cancelled": True, "new_videos": 0, "embedded_segments": 0}
    return index_unindexed_videos(
        services=services,
        db_path=db_path,
        cancel_event=cancel_event,
    )


def main():
  parser = argparse.ArgumentParser(description=f"Sync and index {CHANNEL_NAME} videos.")
  parser.add_argument("--db", default=str(DEFAULT_PROD_DB))
  add_service_cli_args(parser)
  args = parser.parse_args()

  services = parse_service_config_or_error(parser, args)
  discord.utils.setup_logging()
  stats = run_sync_cycle(
      services=services,
      db_path=Path(args.db),
  )
  log.info("Cycle complete: %s", stats)


if __name__ == "__main__":
  main()
