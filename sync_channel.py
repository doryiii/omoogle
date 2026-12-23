#!/usr/bin/env python3
"""
Continuous YouTube channel sync + incremental OmniEVIE-4B indexer for @omoimei.

Features:
  1. Cross-process file lock (.omo_sync.lock) so manual runs and the bot's 12h loop
     never collide on yt-dlp, download_archive.txt, or SQLite writes.
  2. Auto-seeds vids/download_archive.txt atomically from all completed [VIDEO_ID] files.
  3. Polls /shorts, /videos, and /streams with --trim-filenames, --ignore-config,
     --write-info-json, and live_status filter (skipping is_live, is_upcoming, post_live).
  4. Per-video error isolation so one corrupt/transient video failure never blocks
     indexing or OmniEVIE embedding of other videos.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import sqlite3
import subprocess
import time
from pathlib import Path

from ingest_videos import ingest_one_media
from omo_index import embed_pending_segments, ensure_omo_schema, upsert_video_and_segments
from omo_media import (
    FILENAME_RE,
    VALID_YT_ID_RE,
    VIDEO_EXTS,
    VIDS_ROOT,
    WORKSPACE_DIR,
    atomic_write_text,
    discover_videos,
)

CHANNEL_HANDLE = "https://www.youtube.com/@omoimei"
ARCHIVE_FILE = VIDS_ROOT / "download_archive.txt"
DEFAULT_PROD_DB = WORKSPACE_DIR / "omo_search.db"
SYNC_LOCK_FILE = WORKSPACE_DIR / ".omo_sync.lock"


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


def seed_download_archive(vids_root: Path = VIDS_ROOT, archive_file: Path = ARCHIVE_FILE) -> int:
    """Ensures every completed [VIDEO_ID] on disk is recorded cleanly in download_archive.txt."""
    vids_root.mkdir(parents=True, exist_ok=True)
    ordered_lines: list[str] = []
    existing_set: set[str] = set()

    if archive_file.exists():
        for raw in archive_file.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = raw.strip()
            if ln and ln not in existing_set:
                existing_set.add(ln)
                ordered_lines.append(ln)

    added = 0
    for sub in ("shorts", "videos", "streams", "vids"):
        folder = vids_root / sub
        if not folder.exists() or folder.is_symlink():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_symlink() or not p.is_file() or p.name.endswith((".part", ".ytdl", ".temp")):
                continue
            if p.suffix.lower() not in VIDEO_EXTS:
                continue
            m = FILENAME_RE.match(p.stem)
            if not m:
                continue
            vid = m.group("id")
            if not VALID_YT_ID_RE.match(vid):
                continue
            entry = f"youtube {vid}"
            if entry not in existing_set:
                existing_set.add(entry)
                ordered_lines.append(entry)
                added += 1

    if added > 0:
        atomic_write_text(archive_file, "\n".join(ordered_lines) + "\n")
    return added


def download_new_channel_videos(
    vids_root: Path = VIDS_ROOT,
    archive_file: Path = ARCHIVE_FILE,
    playlist_end: int = 15,
    rate_limit: str = "8M",
) -> dict[str, int]:
    """Incrementally checks /shorts, /videos, and /streams for new completed uploads."""
    seeded = seed_download_archive(vids_root, archive_file)
    if seeded:
        print(f"[sync] Seeded {seeded} existing videos into {archive_file}", flush=True)

    videos_dir = (vids_root / "videos") if (vids_root / "videos").exists() else (vids_root / "vids")
    streams_dir = (vids_root / "streams") if (vids_root / "streams").exists() else videos_dir

    tabs = [
        ("shorts", f"{CHANNEL_HANDLE}/shorts", vids_root / "shorts"),
        ("videos", f"{CHANNEL_HANDLE}/videos", videos_dir),
        ("streams", f"{CHANNEL_HANDLE}/streams", streams_dir),
    ]

    rc_by_tab: dict[str, int] = {}
    for tab_name, url, out_dir in tabs:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_tmpl = str(
            out_dir / "%(upload_date>%Y-%m-%d,release_date>%Y-%m-%d|1970-01-01)s - %(title)s [%(id)s].%(ext)s"
        )
        cmd = [
            "yt-dlp",
            "--ignore-config",
            "--socket-timeout", "30",
            "--trim-filenames", "190",
            "--download-archive", str(archive_file),
            "--playlist-end", str(int(playlist_end)),
            "--match-filter", "live_status!=?is_live & live_status!=?is_upcoming & live_status!=?post_live",
            "--write-info-json",
            "--no-overwrites",
            "--continue",
            "--ignore-errors",
            "--limit-rate", rate_limit,
            "-o", out_tmpl,
            "--",
            url,
        ]
        print(f"[sync] Checking {tab_name}: {url} (top {playlist_end})...", flush=True)
        try:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, check=False, timeout=7200)
            rc_by_tab[tab_name] = proc.returncode
        except subprocess.TimeoutExpired:
            print(f"[sync] WARNING: yt-dlp timed out on {tab_name}", flush=True)
            rc_by_tab[tab_name] = -1

    seed_download_archive(vids_root, archive_file)
    return rc_by_tab


def backfill_missing_info_json(vids_root: Path = VIDS_ROOT, limit: int = 50) -> int:
    """Fetches .info.json metadata (chapters, descriptions, tags) for already-downloaded videos."""
    vids = discover_videos(vids_root)
    missing = [v for v in vids if not v.path.with_suffix(".info.json").exists()]
    fetched = 0
    for v in missing[:limit]:
        if not VALID_YT_ID_RE.match(v.video_id):
            continue
        escaped_stem = str(v.path.resolve().with_suffix("")).replace("%", "%%")
        out_tmpl = f"{escaped_stem}.%(ext)s"
        cmd = [
            "yt-dlp",
            "--ignore-config",
            "--socket-timeout", "30",
            "--skip-download",
            "--write-info-json",
            "--no-overwrites",
            "-o", out_tmpl,
            "--",
            f"https://www.youtube.com/watch?v={v.video_id}",
        ]
        try:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=120)
            if proc.returncode == 0 and v.path.with_suffix(".info.json").exists():
                fetched += 1
        except subprocess.TimeoutExpired:
            continue
    return fetched


def index_unindexed_videos(db_path: Path = DEFAULT_PROD_DB) -> dict:
    """Discovers completed videos on disk not yet in db_path, ingests them, and embeds pending segments."""
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    t0 = time.time()
    new_segs = 0
    ingested_vids = 0
    failed_vids = 0
    try:
        ensure_omo_schema(conn)
        indexed_vids = {r[0] for r in conn.execute("SELECT video_id FROM videos").fetchall()}
        conn.commit()
        all_vids = discover_videos()
        new_vids = [v for v in all_vids if v.video_id not in indexed_vids]

        if new_vids:
            print(f"[sync] Indexing {len(new_vids)} newly discovered videos into {db_path.name}...", flush=True)
            for idx, meta in enumerate(new_vids, start=1):
                try:
                    _, segs, vlms = ingest_one_media(meta, force=False)
                    non_skipped = [v for v in vlms if not v.get("skipped")]
                    if non_skipped and all("error" in v for v in non_skipped):
                        failed_vids += 1
                        print(
                            f"  [{idx}/{len(new_vids)}] WARNING: skipping commit for {meta.video_id} because VLM failed on all active segments",
                            flush=True,
                        )
                        continue
                    sids = upsert_video_and_segments(conn, meta, segs, vlms)
                    new_segs += len(sids)
                    ingested_vids += 1
                    print(
                        f"  [{idx}/{len(new_vids)}] {meta.kind} {meta.video_id} -> {len(sids)} segments ({meta.clean_title[:50]})",
                        flush=True,
                    )
                except Exception as e:
                    failed_vids += 1
                    print(f"  [{idx}/{len(new_vids)}] ERROR ingesting {meta.video_id}: {e}", flush=True)
    finally:
        conn.close()

    # Always run embed_pending_segments (which commits per segment and rebuilds FTS5 at the end)
    emb_stats = embed_pending_segments(db_path, force=False)
    return {
        "new_videos": ingested_vids,
        "failed_videos": failed_vids,
        "new_segments": new_segs,
        "embedded_segments": emb_stats["embedded"],
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_sync_cycle(
    db_path: Path = DEFAULT_PROD_DB,
    playlist_end: int = 15,
    skip_download: bool = False,
    blocking_lock: bool = True,
) -> dict:
    with acquire_sync_flock(blocking=blocking_lock) as acquired:
        if not acquired:
            print("[sync] Another sync process holds .omo_sync.lock; skipping overlapping run.", flush=True)
            return {"skipped_locked": True, "new_videos": 0, "embedded_segments": 0}
        if not skip_download:
            download_new_channel_videos(playlist_end=playlist_end)
        return index_unindexed_videos(db_path=db_path)


def main():
    parser = argparse.ArgumentParser(description="YouTube sync and incremental OmniEVIE-4B indexer for @omoimei.")
    parser.add_argument("--db", default=str(DEFAULT_PROD_DB))
    parser.add_argument("--lookback", type=int, default=15, help="How many recent items per tab to check")
    parser.add_argument("--index-only", action="store_true", help="Index completed files on disk without running yt-dlp")
    parser.add_argument("--seed-archive-only", action="store_true", help="Only seed download_archive.txt from existing files")
    parser.add_argument("--backfill-info", type=int, default=0, help="Backfill .info.json for up to N existing videos")
    args = parser.parse_args()

    if args.seed_archive_only:
        added = seed_download_archive()
        print(f"Seeded {added} entries into {ARCHIVE_FILE}")
        return

    if args.backfill_info > 0:
        cnt = backfill_missing_info_json(limit=args.backfill_info)
        print(f"Backfilled {cnt} .info.json files")

    stats = run_sync_cycle(
        db_path=Path(args.db),
        playlist_end=args.lookback,
        skip_download=args.index_only,
    )
    print(f"[sync] Cycle complete: {stats}", flush=True)


if __name__ == "__main__":
    main()
