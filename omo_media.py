#!/usr/bin/env python3
"""Media discovery, ASR chunking, keyframe deduplication, and segmentation."""

from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import subprocess
import tempfile
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from channel_config import (
    STREAM_DURATION_THRESHOLD_S,
    STREAM_KEYWORD_MIN_DURATION_S,
    STREAM_TITLE_KEYWORDS,
)

WORKSPACE_DIR = Path(__file__).resolve().parent
VIDS_ROOT = WORKSPACE_DIR / "vids"
CACHE_ROOT = WORKSPACE_DIR / ".cache"
FRAMES_ROOT = CACHE_ROOT / "frames"

VIDEO_EXTS = {".mkv", ".webm", ".mp4", ".mov", ".m4v"}
VALID_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}\Z")
FILENAME_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})\s*-\s*(?P<title>.+?)\s*\[(?P<id>[A-Za-z0-9_-]{11})\]\Z")
HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
PTS_TIME_RE = re.compile(r"pts_time:([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
SHOWINFO_PTS_RE = re.compile(
    r"\bn:\s*(?P<n>\d+)\b[^\n]*?\bpts_time:(?P<t>[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|NOPTS)")

MAX_DURATION_S = 86400.0  # 24h sanity ceiling against corrupt container headers
MAX_FRAME_BYTES = 10_000_000

log = logging.getLogger("omo_media")

# Unicode fullwidth punctuation yt-dlp uses in restricted filenames
FULLWIDTH_MAP = str.maketrans({
    "？": "?",
    "｜": "|",
    "：": ":",
    "＂": '"',
    "⧸": "/",
    "／": "/",
    "＊": "*",
    "＜": "<",
    "＞": ">",
})


def normalize_http_endpoint(raw_url: str, flag_name: str, default_path: str = "") -> str:
  """Validates an http(s) endpoint URL and fills default_path if only host:port or /v1 was given."""
  val = (raw_url or "").strip()
  if not val:
    raise ValueError(f"{flag_name} must not be empty")
  parts = urllib.parse.urlsplit(val)
  try:
    port = parts.port
  except ValueError as e:
    raise ValueError(f"{flag_name} has an invalid port (got {raw_url!r})") from e
  if parts.scheme not in ("http", "https") or not parts.hostname or (port is not None and
                                                                     port <= 0):
    raise ValueError(f"{flag_name} must be a valid http:// or https:// URL (got {raw_url!r})")
  if parts.query or parts.fragment:
    raise ValueError(f"{flag_name} must not include query or fragment parameters (got {raw_url!r})")
  clean_path = parts.path.rstrip("/")
  if default_path and (clean_path == "" or
                       (default_path.startswith("/v1/") and clean_path == "/v1")):
    return f"{parts.scheme}://{parts.netloc}{default_path}"
  return f"{parts.scheme}://{parts.netloc}{clean_path}"


@dataclass(frozen=True)
class ServiceConfig:
  omnievie_url: str
  crispasr_url: str
  vlm_url: str
  vlm_model: str
  cookies_file: str = ""

  def __post_init__(self) -> None:
    object.__setattr__(self, "omnievie_url",
                       normalize_http_endpoint(self.omnievie_url, "--omnievie-url"))
    object.__setattr__(
        self,
        "crispasr_url",
        normalize_http_endpoint(self.crispasr_url, "--crispasr-url", "/v1/audio/transcriptions"),
    )
    object.__setattr__(
        self,
        "vlm_url",
        normalize_http_endpoint(self.vlm_url, "--vlm-url", "/v1/chat/completions"),
    )
    model = (self.vlm_model or "").strip()
    if not model:
      raise ValueError("--vlm-model must not be empty")
    object.__setattr__(self, "vlm_model", model)

    raw_cookies = (self.cookies_file or "").strip()
    if raw_cookies:
      cp = Path(raw_cookies).expanduser()
      if not cp.is_file():
        raise ValueError(f"--cookies file not found: {raw_cookies}")
      object.__setattr__(self, "cookies_file", os.path.abspath(str(cp)))
    else:
      object.__setattr__(self, "cookies_file", "")


def add_service_cli_args(parser) -> None:
  """Registers the dependent service CLI flags (validated explicitly per subcommand mode)."""
  parser.add_argument("--omnievie-url", default="", help="OmniEVIE server URL")
  parser.add_argument("--crispasr-url", default="", help="Audio transcriptions URL")
  parser.add_argument("--vlm-url", default="", help="VLM chat completions URL")
  parser.add_argument("--vlm-model", default="", help="VLM model name")
  parser.add_argument("--cookies", default="", help="Optional cookies.txt file for yt-dlp")


def parse_service_config_or_error(parser, args) -> ServiceConfig:
  missing = [
      flag for flag, val in (
          ("--omnievie-url", args.omnievie_url),
          ("--crispasr-url", args.crispasr_url),
          ("--vlm-url", args.vlm_url),
          ("--vlm-model", args.vlm_model),
      ) if not (val or "").strip()
  ]
  if missing:
    parser.error(f"missing required flags: {', '.join(missing)}")
  try:
    return ServiceConfig(
        omnievie_url=args.omnievie_url,
        crispasr_url=args.crispasr_url,
        vlm_url=args.vlm_url,
        vlm_model=args.vlm_model,
        cookies_file=getattr(args, "cookies", ""),
    )
  except ValueError as e:
    parser.error(str(e))


def atomic_write_text(target: Path, content: str) -> None:
  """Crash- and concurrency-safe atomic file write in target's parent directory."""
  target.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
  try:
    with os.fdopen(fd, "w", encoding="utf-8") as f:
      f.write(content)
    os.replace(tmp_name, target)
  except Exception:
    try:
      os.unlink(tmp_name)
    except OSError:
      pass
    raise


def resolve_safe_frame_path(raw_path: str | Path,
                            frames_root: Path = FRAMES_ROOT) -> Optional[Path]:
  """Confines frame reads strictly to regular JPEG files inside frames_root."""
  if not raw_path:
    return None
  try:
    p = Path(raw_path)
    if p.is_symlink():
      return None
    resolved = p.resolve()
    if not resolved.is_relative_to(frames_root.resolve()):
      return None
    if resolved.suffix.lower() not in {".jpg", ".jpeg"}:
      return None
    if not resolved.is_file():
      return None
    sz = resolved.stat().st_size
    if sz <= 0 or sz > MAX_FRAME_BYTES:
      return None
    return resolved
  except OSError:
    return None


def _num_or(val, default: float) -> float:
  if val is None:
    return default
  try:
    f = float(val)
    return f if math.isfinite(f) else default
  except (TypeError, ValueError):
    return default


@dataclass
class VideoMeta:
  video_id: str
  path: Path
  upload_date: str
  raw_title: str
  clean_title: str
  hashtags: list[str]
  kind: str  # "short" | "video" | "stream"
  duration_s: float
  chapters: list[dict] = field(default_factory=list)

  def __post_init__(self) -> None:
    if not VALID_YT_ID_RE.match(self.video_id):
      raise ValueError(f"Invalid YouTube video_id: {self.video_id!r}")


def normalize_title(raw: str) -> tuple[str, list[str]]:
  norm = raw.translate(FULLWIDTH_MAP).strip()
  hashtags = [m.lower() for m in HASHTAG_RE.findall(norm)]
  clean = re.sub(r"(?:\s+#[A-Za-z0-9_]+)+\s*$", "", norm).strip()
  if not clean:
    clean = norm
  return clean, hashtags


def probe_duration(path: Path) -> float:
  try:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            "-i",
            f"file:{path.resolve()}",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
        check=False,
    )
  except (subprocess.TimeoutExpired, OSError):
    return 0.0
  if proc.returncode != 0 or not proc.stdout.strip():
    return 0.0
  dur = _num_or(proc.stdout.strip(), 0.0)
  return dur if (0.0 < dur <= MAX_DURATION_S) else 0.0


def has_media_stream(path: Path, stream_selector: str) -> bool:
  """Returns True if `ffprobe` finds at least one stream matching `stream_selector` ('a' or 'v')."""
  try:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            stream_selector,
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            "-i",
            f"file:{path.resolve()}",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=20,
        check=False,
    )
  except (subprocess.TimeoutExpired, OSError):
    return False
  return proc.returncode == 0 and bool(proc.stdout.strip())


def load_info_json(video_path: Path) -> dict:
  info_path = video_path.with_suffix(".info.json")
  if info_path.exists() and not info_path.is_symlink() and info_path.is_file():
    try:
      data = json.loads(info_path.read_text(encoding="utf-8", errors="replace"))
      return data if isinstance(data, dict) else {}
    except Exception:
      return {}
  return {}


def classify_video_kind(path: Path, duration_s: float, clean_title: str, info: dict) -> str:
  parent = path.parent.name
  if parent == "shorts":
    return "short"
  if parent == "streams":
    return "stream"
  live_status = str(info.get("live_status") or "")
  if live_status == "was_live" or info.get("was_live") is True:
    return "stream"
  if duration_s >= STREAM_DURATION_THRESHOLD_S:
    return "stream"
  tl = clean_title.lower()
  if STREAM_TITLE_KEYWORDS and not isinstance(STREAM_TITLE_KEYWORDS, (str, bytes)):
    if any(str(k).strip().lower() in tl for k in STREAM_TITLE_KEYWORDS if str(k).strip()):
      if duration_s >= STREAM_KEYWORD_MIN_DURATION_S:
        return "stream"
  return "video"


def iter_completed_video_files(vids_root: Path = VIDS_ROOT):
  """Yields (video_id, upload_date, raw_title, path) for completed video files on disk."""
  seen_ids: set[str] = set()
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
      if vid in seen_ids or not VALID_YT_ID_RE.match(vid):
        continue
      seen_ids.add(vid)
      yield vid, m.group("date"), m.group("title"), p


def discover_videos(vids_root: Path = VIDS_ROOT) -> list[VideoMeta]:
  results: list[VideoMeta] = []
  for vid, upload_date, raw_title, p in iter_completed_video_files(vids_root):
    dur = probe_duration(p)
    if not (0.5 < dur <= MAX_DURATION_S):
      log.warning("Skipping %s (invalid or out-of-range duration %.2fs)", p.name, dur)
      continue
    clean_title, hashtags = normalize_title(raw_title)
    info = load_info_json(p)
    chapters = info.get("chapters")
    kind = classify_video_kind(p, dur, clean_title, info)
    results.append(
        VideoMeta(
            video_id=vid,
            path=p,
            upload_date=upload_date,
            raw_title=raw_title.translate(FULLWIDTH_MAP),
            clean_title=clean_title,
            hashtags=hashtags,
            kind=kind,
            duration_s=dur,
            chapters=[c for c in chapters if isinstance(c, dict)]
            if isinstance(chapters, list) else [],
        ))
  return results


# ---------------------------------------------------------------------------
# Crispasr Word-Timestamped Transcription (with 600s chunking for long VODs)
# ---------------------------------------------------------------------------


def transcribe_video(
    meta: VideoMeta,
    crispasr_url: str,
    cache_dir: Path = CACHE_ROOT / "asr",
    chunk_sec: float = 600.0,
    force: bool = False,
) -> dict:
  """Transcribes audio in 600s WAV chunks and returns word-timestamped ASR JSON."""
  crispasr_endpoint = normalize_http_endpoint(crispasr_url, "--crispasr-url",
                                              "/v1/audio/transcriptions")
  cache_dir.mkdir(parents=True, exist_ok=True)
  cache_file = cache_dir / f"{meta.video_id}.json"
  if not force and cache_file.exists():
    try:
      cached = json.loads(cache_file.read_text(encoding="utf-8"))
      if isinstance(cached, dict) and "words" in cached:
        return cached
    except Exception:
      pass

  if not has_media_stream(meta.path, "a"):
    empty_asr = {
        "video_id": meta.video_id,
        "duration": round(meta.duration_s, 2),
        "text": "",
        "words": [],
    }
    atomic_write_text(cache_file, json.dumps(empty_asr, ensure_ascii=False))
    return empty_asr

  num_chunks = max(1, math.ceil(meta.duration_s / chunk_sec))
  all_words: list[dict] = []
  all_texts: list[str] = []
  last_word_start = 0.0
  input_uri = f"file:{meta.path.resolve()}"

  with requests.Session() as sess:
    sess.trust_env = False
    for c_idx in range(num_chunks):
      offset = c_idx * chunk_sec
      rem = meta.duration_s - offset
      if c_idx > 0 and rem < 0.35:
        break
      dur = min(chunk_sec, max(0.35, rem))
      cmd = [
          "ffmpeg",
          "-nostdin",
          "-loglevel",
          "error",
          "-ss",
          f"{offset:.3f}",
          "-t",
          f"{dur:.3f}",
          "-i",
          input_uri,
          "-vn",
          "-ar",
          "16000",
          "-ac",
          "1",
          "-f",
          "wav",
          "-",
      ]
      proc = subprocess.run(
          cmd,
          stdin=subprocess.DEVNULL,
          capture_output=True,
          timeout=180,
          check=False,
      )
      if proc.returncode != 0:
        err_tail = proc.stderr.decode("utf-8", errors="replace").strip()[-200:]
        raise RuntimeError(f"ffmpeg audio extraction failed for {meta.video_id} chunk {c_idx} "
                           f"(rc={proc.returncode}): {err_tail}")
      if len(proc.stdout) < 200:
        continue

      resp = sess.post(
          crispasr_endpoint,
          files={"file": (f"{meta.video_id}_{c_idx}.wav", proc.stdout, "audio/wav")},
          data={
              "response_format": "verbose_json",
              "timestamp_granularities[]": "word",
          },
          timeout=(5.0, 300.0),
      )
      resp.raise_for_status()
      payload = resp.json()

      def _clamp_word(wt: str, rel_s: float, rel_e: float) -> None:
        nonlocal last_word_start
        cs = min(dur, max(0.0, rel_s))
        ce = min(dur, max(cs, rel_e))
        abs_s = round(max(last_word_start, min(meta.duration_s, offset + cs)), 2)
        abs_e = round(max(abs_s, min(meta.duration_s, offset + ce)), 2)
        last_word_start = abs_s
        chunk_words.append({"word": wt, "start": abs_s, "end": abs_e})

      chunk_words: list[dict] = []
      raw_segments = payload.get("segments")
      if isinstance(raw_segments, list) and raw_segments:
        for seg in raw_segments:
          if not isinstance(seg, dict):
            continue
          no_speech = _num_or(seg.get("no_speech_prob"), 0.0)
          if no_speech > 0.85:
            continue
          words = seg.get("words") or []
          if words:
            for w in words:
              if not isinstance(w, dict):
                continue
              wt = str(w.get("word") or "").strip()
              if not wt:
                continue
              ws = _num_or(w.get("start"), 0.0)
              we = _num_or(w.get("end"), ws)
              _clamp_word(wt, ws, we)
          else:
            st_txt = str(seg.get("text") or "").strip()
            if st_txt:
              ss = _num_or(seg.get("start"), 0.0)
              se = _num_or(seg.get("end"), ss)
              _clamp_word(st_txt, ss, se)
      elif isinstance(payload.get("words"), list) and payload["words"]:
        for w in payload["words"]:
          if not isinstance(w, dict):
            continue
          wt = str(w.get("word") or "").strip()
          if not wt:
            continue
          ws = _num_or(w.get("start"), 0.0)
          we = _num_or(w.get("end"), ws)
          _clamp_word(wt, ws, we)
      else:
        top_txt = str(payload.get("text") or "").strip()
        if top_txt:
          _clamp_word(top_txt, 0.0, dur)

      if chunk_words:
        all_words.extend(chunk_words)
        all_texts.append(" ".join(w["word"] for w in chunk_words))

  result = {
      "video_id": meta.video_id,
      "duration": round(meta.duration_s, 2),
      "text": " ".join(all_texts).strip(),
      "words": all_words,
  }
  atomic_write_text(cache_file, json.dumps(result, ensure_ascii=False))
  return result


# ---------------------------------------------------------------------------
# Single-Pass Keyframe Extraction & 64-bit Perceptual dHash Deduplication
# ---------------------------------------------------------------------------


def compute_dhash64(img: Image.Image) -> int:
  """Fast 64-bit horizontal gradient difference hash (9x8 grayscale)."""
  small = img.convert("L").resize((9, 8), Image.BILINEAR)
  arr = np.asarray(small, dtype=np.int16)
  diff = arr[:, 1:] > arr[:, :-1]
  val = 0
  for b in diff.flatten():
    val = (val << 1) | int(b)
  return val


def hamming64(a: int, b: int) -> int:
  return (a ^ b).bit_count()


def _parse_showinfo_pts(stderr_text: str) -> dict[int, float]:
  """Maps showinfo frame index `n` -> `pts_time` so `NOPTS` frames never shift later indices."""
  pts_by_n: dict[int, float] = {}
  for m in SHOWINFO_PTS_RE.finditer(stderr_text):
    t_str = m.group("t")
    if t_str != "NOPTS":
      pts_by_n[int(m.group("n"))] = _num_or(t_str, 0.0)
  return pts_by_n


def extract_deduped_keyframes(
    meta: VideoMeta,
    frames_root: Path = FRAMES_ROOT,
    force: bool = False,
) -> list[dict]:
  vid_dir = frames_root / meta.video_id
  manifest_path = vid_dir / "manifest.json"
  has_video = has_media_stream(meta.path, "v")
  if not force and manifest_path.exists():
    try:
      data = json.loads(manifest_path.read_text(encoding="utf-8"))
      if isinstance(data, list) and (bool(data) or not has_video) and all(
          isinstance(item, dict) and isinstance(item.get("file"), str) and Path(item["file"]).name
          == item["file"] and resolve_safe_frame_path(vid_dir /
                                                      item["file"], frames_root) is not None
          for item in data):
        return data
    except Exception:
      pass

  vid_dir.mkdir(parents=True, exist_ok=True)
  if force:
    for old_jpg in vid_dir.glob("kf_*.jpg"):
      try:
        if not old_jpg.is_symlink():
          old_jpg.unlink()
      except OSError:
        pass

  if not has_video:
    atomic_write_text(manifest_path, "[]")
    return []

  if meta.kind == "short":
    hamming_thresh = 6
    min_gap = 0.8
    heartbeat = 5.0
  elif meta.kind == "video":
    hamming_thresh = 7
    min_gap = 1.5
    heartbeat = 18.0
  else:
    hamming_thresh = 8
    min_gap = 3.0
    heartbeat = 30.0

  kept: list[dict] = []
  input_uri = f"file:{meta.path.resolve()}"

  with tempfile.TemporaryDirectory() as tmpdir:
    tmp_path = Path(tmpdir)
    out_pattern = "raw_%06d.jpg"

    if meta.kind == "stream":
      cmd = [
          "ffmpeg",
          "-nostdin",
          "-hide_banner",
          "-skip_frame",
          "nokey",
          "-i",
          input_uri,
          "-vf",
          "scale='min(640,iw)':-2,showinfo",
          "-fps_mode",
          "vfr",
          "-q:v",
          "4",
          out_pattern,
      ]
      proc = subprocess.run(
          cmd,
          cwd=str(tmp_path),
          stdin=subprocess.DEVNULL,
          capture_output=True,
          text=True,
          errors="replace",
          timeout=900,
          check=False,
      )
      pts_by_n = _parse_showinfo_pts(proc.stderr)
      raw_files = sorted(tmp_path.glob("raw_*.jpg"))
      pts_times = [
          pts_by_n.get(idx, round(float(idx * min_gap), 2)) for idx in range(len(raw_files))
      ]
      if proc.returncode != 0 or not raw_files:
        if proc.returncode != 0:
          log.warning(
              "Keyframe pass failed for %s (rc=%d); falling back to uniform fps",
              meta.video_id,
              proc.returncode,
          )
        for stale_rf in raw_files:
          stale_rf.unlink(missing_ok=True)
        fps = 0.25
        fb_proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                input_uri,
                "-vf",
                f"fps={fps},scale='min(640,iw)':-2",
                "-q:v",
                "4",
                out_pattern,
            ],
            cwd=str(tmp_path),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=900,
            check=False,
        )
        if fb_proc.returncode != 0:
          raise RuntimeError(f"ffmpeg fallback keyframe extraction failed for {meta.video_id} "
                             f"(rc={fb_proc.returncode}): {fb_proc.stderr.strip()[-200:]}")
        raw_files = sorted(tmp_path.glob("raw_*.jpg"))
        pts_times = [round((idx + 0.5) / fps, 2) for idx in range(len(raw_files))]
    else:
      fps = 1.5 if meta.kind == "short" else 1.0
      proc = subprocess.run(
          [
              "ffmpeg",
              "-nostdin",
              "-loglevel",
              "error",
              "-i",
              input_uri,
              "-vf",
              f"fps={fps},scale='min(640,iw)':-2",
              "-q:v",
              "4",
              out_pattern,
          ],
          cwd=str(tmp_path),
          stdin=subprocess.DEVNULL,
          capture_output=True,
          text=True,
          errors="replace",
          timeout=600,
          check=False,
      )
      if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg keyframe extraction failed for {meta.video_id} "
                           f"(rc={proc.returncode}): {proc.stderr.strip()[-200:]}")
      raw_files = sorted(tmp_path.glob("raw_*.jpg"))
      pts_times = [round(idx / fps, 2) for idx in range(len(raw_files))]

    last_hash: Optional[int] = None
    last_t: float = -1e9
    out_idx = 0

    for idx, rf in enumerate(raw_files):
      t = pts_times[idx] if idx < len(pts_times) else round(float(idx), 2)
      t = min(max(0.0, t), max(0.0, meta.duration_s - 0.1))
      if t - last_t < min_gap:
        continue
      try:
        with Image.open(rf) as im:
          dh = compute_dhash64(im)
          dist = 64 if last_hash is None else hamming64(dh, last_hash)
          if last_hash is None or dist >= hamming_thresh or (t - last_t) >= heartbeat:
            fname = f"kf_{out_idx:05d}_{int(round(t*10)):06d}.jpg"
            dst = vid_dir / fname
            im.convert("RGB").save(dst, format="JPEG", quality=85, optimize=True)
            kept.append({
                "t": round(t, 2),
                "file": fname,
                "dhash": f"{dh:016x}",
                "novelty": int(dist),
            })
            last_hash = dh
            last_t = t
            out_idx += 1
      except Exception:
        continue

  if not kept:
    raise RuntimeError(f"No valid keyframes extracted for {meta.video_id}")
  atomic_write_text(manifest_path, json.dumps(kept, indent=2))
  return kept


# ---------------------------------------------------------------------------
# Speech-Aligned Semantic Segmentation + Contact-Sheet Builder
# ---------------------------------------------------------------------------


def select_top_novelty_frames(frames: list[dict], max_k: int) -> list[dict]:
  """Keeps the first + last frame and fills up to max_k with highest-novelty cuts in time order."""
  if len(frames) <= max_k or max_k <= 0:
    return frames[:max_k] if max_k > 0 else []
  if max_k == 1:
    return [frames[len(frames) // 2]]
  must = {0, len(frames) - 1}
  ranked_nov = sorted(range(1,
                            len(frames) - 1),
                      key=lambda i: (-int(frames[i].get("novelty", 0)), i))
  for i in ranked_nov:
    if len(must) >= max_k:
      break
    must.add(i)
  return [frames[i] for i in sorted(must)]


def _chapter_for_time(chapters: list[dict], t_mid: float) -> str:
  for ch in chapters:
    st = _num_or(ch.get("start_time"), 0.0)
    et = _num_or(ch.get("end_time"), 1e12)
    if st <= t_mid < et:
      return str(ch.get("title") or "").strip()
  return ""


def build_video_segments(
    meta: VideoMeta,
    asr_data: dict,
    keyframes: list[dict],
    target_sec: float = 36.0,
    max_sec: float = 52.0,
    min_sec: float = 14.0,
    overlap_sec: float = 4.0,
    frames_root: Path = FRAMES_ROOT,
) -> list[dict]:
  words = asr_data.get("words") or []
  frames_dir = frames_root / meta.video_id

  def _select_segment_frames(s_start: float, s_end: float, max_k: int) -> list[dict]:
    cands = [kf for kf in keyframes if (s_start - 1.0) <= float(kf["t"]) <= (s_end + 1.0)]
    if not cands and keyframes:
      mid = 0.5 * (s_start + s_end)
      cands = [min(keyframes, key=lambda kf: abs(float(kf["t"]) - mid))]
    return select_top_novelty_frames(cands, max_k)

  if meta.kind == "short" or meta.duration_s <= 95.0:
    kfs = _select_segment_frames(0.0, meta.duration_s, max_k=10)
    return [{
        "seg_idx": 0,
        "video_id": meta.video_id,
        "start_s": 0.0,
        "end_s": round(meta.duration_s, 2),
        "chapter": _chapter_for_time(meta.chapters, 0.5 * meta.duration_s),
        "transcript": (asr_data.get("text") or "").strip(),
        "words": words,
        "keyframes": [{
            **kf, "abs_path": str(frames_dir / Path(kf["file"]).name)
        } for kf in kfs],
        "visual_novelty": max((int(kf.get("novelty", 0)) for kf in kfs), default=0),
    }]

  clauses: list[dict] = []
  cur_w: list[dict] = []
  for idx, w in enumerate(words):
    cur_w.append(w)
    next_start = float(words[idx + 1]["start"]) if idx + 1 < len(words) else float(w["end"]) + 10.0
    gap = next_start - float(w["end"])
    ends_punct = str(w["word"]).endswith((".", "?", "!"))
    clause_dur = float(w["end"]) - float(cur_w[0]["start"])
    if gap >= 0.55 or (ends_punct and clause_dur >= 3.5) or clause_dur >= 12.0:
      clauses.append({
          "start": float(cur_w[0]["start"]),
          "end": float(cur_w[-1]["end"]),
          "words": cur_w,
      })
      cur_w = []
  if cur_w:
    clauses.append({
        "start": float(cur_w[0]["start"]),
        "end": float(cur_w[-1]["end"]),
        "words": cur_w
    })

  raw_windows: list[tuple[float, float, list[dict]]] = []
  VOD_SILENCE_STEP = 60.0 if meta.kind == "stream" else 40.0

  def _emit_silent_span(t0: float, t1: float):
    if t1 - t0 < 8.0:
      return
    cur = t0
    while cur + 6.0 < t1:
      nxt = min(t1, cur + VOD_SILENCE_STEP)
      has_kf = any(
          cur <= float(kf["t"]) <= nxt and int(kf.get("novelty", 64)) >= 8 for kf in keyframes)
      if has_kf or meta.kind != "stream":
        raw_windows.append((round(cur, 2), round(nxt, 2), []))
      cur = nxt

  cursor = 0.0
  i = 0
  while i < len(clauses):
    silent_thresh = 10.5 if cursor == 0.0 else 20.0
    if clauses[i]["start"] - cursor >= silent_thresh:
      _emit_silent_span(cursor, clauses[i]["start"])

    win_start = clauses[i]["start"]
    win_clauses = [clauses[i]]
    win_ch = _chapter_for_time(meta.chapters, clauses[i]["start"])
    j = i + 1
    while j < len(clauses):
      cand = clauses[j]
      if cand["start"] - win_clauses[-1]["end"] >= 20.0:
        break
      cand_ch = _chapter_for_time(meta.chapters, cand["start"])
      if win_ch and cand_ch and cand_ch != win_ch and (win_clauses[-1]["end"] -
                                                       win_start) >= min_sec:
        break
      span = cand["end"] - win_start
      if span > max_sec:
        break
      win_clauses.append(cand)
      j += 1
      if span >= target_sec:
        break

    win_end = win_clauses[-1]["end"]
    win_words = [w for cl in win_clauses for w in cl["words"]]
    st_clamped = round(min(meta.duration_s, max(0.0, win_start - 0.5)), 2)
    et_clamped = round(max(st_clamped, min(meta.duration_s, win_end + 0.5)), 2)
    raw_windows.append((st_clamped, et_clamped, win_words))
    cursor = win_end

    if j < len(clauses) and len(win_clauses) >= 3 and (
        win_clauses[-1]["end"] - win_clauses[-1]["start"]) <= (overlap_sec + 4.0):
      i = j - 1
    else:
      i = j

  if meta.duration_s - cursor >= 20.0:
    _emit_silent_span(cursor, meta.duration_s)
  elif raw_windows:
    last_st, _, last_w = raw_windows[-1]
    raw_windows[-1] = (last_st, round(max(last_st, meta.duration_s), 2), last_w)

  if raw_windows and 0.0 < raw_windows[0][0] <= 10.0:
    _, first_et, first_w = raw_windows[0]
    raw_windows[0] = (0.0, first_et, first_w)

  if not raw_windows:
    _emit_silent_span(0.0, meta.duration_s)
  if not raw_windows:
    raw_windows.append((0.0, round(min(meta.duration_s, VOD_SILENCE_STEP), 2), []))

  max_kfs = 8 if meta.kind == "stream" else 10
  segments: list[dict] = []
  for s_idx, (st, et, w_list) in enumerate(raw_windows):
    kfs = _select_segment_frames(st, et, max_k=max_kfs)
    mid = 0.5 * (st + et)
    segments.append({
        "seg_idx": s_idx,
        "video_id": meta.video_id,
        "start_s": st,
        "end_s": et,
        "chapter": _chapter_for_time(meta.chapters, mid),
        "transcript": " ".join(str(w["word"]) for w in w_list).strip(),
        "words": w_list,
        "keyframes": [{
            **kf, "abs_path": str(frames_dir / Path(kf["file"]).name)
        } for kf in kfs],
        "visual_novelty": max((int(kf.get("novelty", 0)) for kf in kfs), default=0),
    })
  return segments


def format_hhmmss(sec: float) -> str:
  s = max(0, int(round(sec)))
  h, rem = divmod(s, 3600)
  m, s2 = divmod(rem, 60)
  return f"{h}:{m:02d}:{s2:02d}" if h > 0 else f"{m:02d}:{s2:02d}"


def build_contact_sheet_jpeg(keyframes: list[dict],
                             max_panels: int = 6,
                             tile_w: int = 384) -> bytes:
  """
    Combines up to 6 deduplicated keyframes of a segment into a single timestamp-labeled
    contact sheet JPEG for single-call Gemma-4 VLM OCR & visual prop extraction.
    """
  if not keyframes:
    im = Image.new("RGB", (tile_w, int(tile_w * 0.75)), (20, 20, 20))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return buf.getvalue()

  chosen = select_top_novelty_frames(keyframes, max_panels)

  tiles: list[tuple[Image.Image, float]] = []
  for kf in chosen:
    safe_p = resolve_safe_frame_path(kf.get("abs_path") or "")
    if safe_p is None:
      continue
    try:
      with Image.open(safe_p) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        nh = max(64, int(round(h * (tile_w / max(1, w)))))
        tiles.append((rgb.resize((tile_w, nh), Image.BILINEAR), _num_or(kf.get("t"), 0.0)))
    except (OSError, ValueError):
      continue

  if not tiles:
    im = Image.new("RGB", (tile_w, int(tile_w * 0.75)), (20, 20, 20))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return buf.getvalue()

  n = len(tiles)
  cols = 1 if n == 1 else (2 if n <= 4 else 3)
  rows = math.ceil(n / cols)
  tile_h = max(t[0].size[1] for t in tiles)
  sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (16, 16, 16))
  draw = ImageDraw.Draw(sheet)
  font = ImageFont.load_default()

  for idx, (tile, t_sec) in enumerate(tiles):
    r, c = divmod(idx, cols)
    x0, y0 = c * tile_w, r * tile_h
    sheet.paste(tile, (x0, y0))
    label = f" t={format_hhmmss(t_sec)} "
    draw.rectangle([x0 + 4, y0 + 4, x0 + 68, y0 + 20], fill=(0, 0, 0))
    draw.text((x0 + 6, y0 + 6), label, fill=(255, 255, 0), font=font)

  buf = io.BytesIO()
  sheet.save(buf, format="JPEG", quality=82, optimize=True)
  return buf.getvalue()
