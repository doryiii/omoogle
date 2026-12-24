#!/usr/bin/env python3
"""Video segment index and hybrid search engine (OmniEVIE-4B + SQLite FTS5)."""

from __future__ import annotations

import base64
import difflib
import json
import logging
import re
import sqlite3
import threading
import time
import unicodedata
from pathlib import Path
from typing import Optional

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from channel_config import CHANNEL_STOPWORDS
from omo_media import (
    VALID_YT_ID_RE,
    VideoMeta,
    format_hhmmss,
    normalize_http_endpoint,
    resolve_safe_frame_path,
)

log = logging.getLogger("omo_index")

NOISE_THETA = 0.38
NOISE_BETA = 2.5
DEFAULT_MIN_SIMILARITY = 0.50
EVIE_SCALE = 127.0
EVIE_DIM = 64
EVIE_MAX_K = 128

BASE_STOPWORDS = frozenset({
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "my",
    "no",
    "not",
    "of",
    "on",
    "or",
    "so",
    "that",
    "the",
    "their",
    "them",
    "there",
    "these",
    "this",
    "to",
    "up",
    "vs",
    "was",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "video",
    "videos",
    "short",
    "shorts",
    "stream",
    "part",
    "clip",
    "talking",
    "about",
})

UNICODE_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")
LATIN_FOLD_MAP = str.maketrans({
    "ø": "o",
    "Ø": "O",
    "ł": "l",
    "Ł": "L",
    "ß": "ss",
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
    "ð": "d",
    "Ð": "D",
})


def _strip_combining_marks(token: str) -> str:
  nfkd = unicodedata.normalize("NFKD", token)
  return "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")


def fold_diacritics(token: str) -> str:
  """Folds accented Latin words ('Blåhaj' -> 'blahaj', 'Pokémon' -> 'pokemon')."""
  return _strip_combining_marks(token.translate(LATIN_FOLD_MAP))


def build_stopwords(extra_words=CHANNEL_STOPWORDS) -> frozenset[str]:
  if isinstance(extra_words, (str, bytes)):
    raise TypeError("CHANNEL_STOPWORDS must be an iterable of strings, not str")
  folded_extra = {
      variant for w in extra_words if str(w).strip()
      for variant in (str(w).strip().lower(), fold_diacritics(str(w).strip()).lower())
  }
  return BASE_STOPWORDS | frozenset(folded_extra)


STOPWORDS = build_stopwords()


def extract_query_tokens(query_str: str, max_tokens: int = 24) -> list[str]:
  """
    Extracts safe Unicode word tokens (zero FTS5 syntax chars) plus ASCII-folded
    variants for accented words so 'Blåhaj' matches both 'Blåhaj' and 'Blahaj'.
    """
  out: list[str] = []
  seen: set[str] = set()
  for raw in UNICODE_WORD_RE.findall(query_str):
    for cand in (raw, fold_diacritics(raw)):
      c = cand.strip()
      if not c:
        continue
      cl = c.lower()
      if cl not in seen:
        seen.add(cl)
        out.append(c)
        if len(out) >= max_tokens:
          return out
  return out


def _sqlite_ro_uri(db_path: Path) -> str:
  return f"{db_path.resolve().as_uri()}?mode=ro"


def _db_file_signature(db_path: Path) -> tuple[int, int, int, int]:
  """Fast stat-based signature of DB + WAL file to detect external sync commits."""
  try:
    st = db_path.stat()
    db_sig = (st.st_mtime_ns, st.st_size)
  except OSError:
    db_sig = (0, 0)
  wal_path = Path(str(db_path) + "-wal")
  try:
    wst = wal_path.stat()
    wal_sig = (wst.st_mtime_ns, wst.st_size) if wst.st_size > 0 else (0, 0)
  except OSError:
    wal_sig = (0, 0)
  return (*db_sig, *wal_sig)


# ---------------------------------------------------------------------------
# SQLite Schema & FTS5 Setup
# ---------------------------------------------------------------------------


def ensure_omo_schema(conn: sqlite3.Connection) -> None:
  cur = conn.cursor()
  cur.execute("PRAGMA journal_mode=WAL")
  cur.execute("""
        CREATE TABLE IF NOT EXISTS videos (
            video_id TEXT PRIMARY KEY,
            upload_date TEXT,
            clean_title TEXT,
            raw_title TEXT,
            hashtags TEXT,
            kind TEXT,
            duration_s REAL,
            path TEXT,
            indexed_at INTEGER
        )
        """)
  vid_cols = {r[1] for r in cur.execute("PRAGMA table_info(videos)").fetchall()}
  for legacy_col in ("description", "tags"):
    if legacy_col in vid_cols:
      cur.execute(f"ALTER TABLE videos DROP COLUMN {legacy_col}")

  cur.execute("""
        CREATE TABLE IF NOT EXISTS segments (
            seg_id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            seg_idx INTEGER NOT NULL,
            start_s REAL NOT NULL,
            end_s REAL NOT NULL,
            chapter TEXT,
            transcript TEXT,
            words_json TEXT,
            keyframes_json TEXT,
            on_screen_text TEXT,
            visual_props TEXT,
            topic_summary TEXT,
            search_queries TEXT,
            UNIQUE(video_id, seg_idx)
        )
        """)
  cur.execute("CREATE INDEX IF NOT EXISTS idx_segments_vid ON segments(video_id)")

  cur.execute("""
        CREATE TABLE IF NOT EXISTS evie_records (
            seg_id INTEGER NOT NULL,
            field TEXT NOT NULL,
            modality TEXT NOT NULL,
            k INTEGER NOT NULL,
            codes_i8 BLOB NOT NULL,
            cluster_spans_json TEXT,
            group_times_json TEXT,
            PRIMARY KEY (seg_id, field)
        )
        """)
  evie_cols = {r[1] for r in cur.execute("PRAGMA table_info(evie_records)").fetchall()}
  if "avg_f16" in evie_cols:
    cur.execute("ALTER TABLE evie_records DROP COLUMN avg_f16")

  cur.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts_porter USING fts5(
            seg_id UNINDEXED,
            title,
            hashtags_chapter,
            transcript,
            ocr_props,
            summary_queries,
            tokenize='porter unicode61'
        )
        """)
  cur.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts_trigram USING fts5(
            seg_id UNINDEXED,
            title,
            hashtags_chapter,
            transcript,
            ocr_props,
            summary_queries,
            tokenize='trigram'
        )
        """)
  conn.commit()


def _format_fts_tuple(
    seg_id: int,
    title: str,
    hashtags: str,
    chapter: str,
    tr: str,
    ocr: str,
    props: str,
    summ: str,
    sq: str,
) -> tuple[int, str, str, str, str, str]:
  hc = " ".join(x for x in [hashtags or "", chapter or ""] if x).strip()
  op = "\n".join(x for x in [ocr or "", props or ""] if x).strip()
  sq_txt = "\n".join(x for x in [summ or "", sq or ""] if x).strip()
  return (int(seg_id), title or "", hc, tr or "", op, sq_txt)


def rebuild_omo_fts(conn: sqlite3.Connection) -> None:
  cur = conn.cursor()
  cur.execute("DELETE FROM segments_fts_porter")
  cur.execute("DELETE FROM segments_fts_trigram")
  rows = cur.execute("""
        SELECT s.seg_id, v.clean_title, v.hashtags, s.chapter, s.transcript,
               s.on_screen_text, s.visual_props, s.topic_summary, s.search_queries
        FROM segments s
        JOIN videos v ON v.video_id = s.video_id
        ORDER BY s.seg_id ASC
        """).fetchall()
  fts_rows = [_format_fts_tuple(*r) for r in rows]
  cur.executemany("INSERT INTO segments_fts_porter VALUES (?, ?, ?, ?, ?, ?)", fts_rows)
  cur.executemany("INSERT INTO segments_fts_trigram VALUES (?, ?, ?, ?, ?, ?)", fts_rows)
  conn.commit()


def upsert_video_and_segments(
    conn: sqlite3.Connection,
    meta: VideoMeta,
    segments: list[dict],
    vlm_analyses: list[dict],
) -> list[int]:
  """
    Atomically stores video metadata, segments, and FTS5 rows, invalidating old
    evie_records for updated segments and pruning orphaned trailing segments.
    """
  if len(segments) != len(vlm_analyses):
    raise ValueError(
        f"segments/vlm_analyses length mismatch ({len(segments)} vs {len(vlm_analyses)})")
  cur = conn.cursor()
  now_ts = int(time.time())
  hashtags_str = " ".join(meta.hashtags)

  old_sids = [
      int(r[0]) for r in cur.execute("SELECT seg_id FROM segments WHERE video_id = ?", (
          meta.video_id,)).fetchall()
  ]
  if old_sids:
    ph = ",".join("?" * len(old_sids))
    cur.execute(f"DELETE FROM evie_records WHERE seg_id IN ({ph})", old_sids)
    cur.execute(f"DELETE FROM segments_fts_porter WHERE seg_id IN ({ph})", old_sids)
    cur.execute(f"DELETE FROM segments_fts_trigram WHERE seg_id IN ({ph})", old_sids)
  cur.execute(
      "DELETE FROM segments WHERE video_id = ? AND seg_idx >= ?",
      (meta.video_id, len(segments)),
  )

  cur.execute(
      """
      INSERT OR REPLACE INTO videos
      (video_id, upload_date, clean_title, raw_title, hashtags, kind, duration_s, path, indexed_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
      """,
      (
          meta.video_id,
          meta.upload_date,
          meta.clean_title,
          meta.raw_title,
          hashtags_str,
          meta.kind,
          round(meta.duration_s, 2),
          str(meta.path),
          now_ts,
      ),
  )

  seg_ids: list[int] = []
  fts_rows: list[tuple[int, str, str, str, str, str]] = []
  for seg, vlm in zip(segments, vlm_analyses, strict=True):
    sq = vlm.get("search_queries") or []
    sq_str = "; ".join(sq) if isinstance(sq, list) else str(sq)
    kfs_compact = []
    for kf in (seg.get("keyframes") or []):
      safe_p = resolve_safe_frame_path(kf.get("abs_path") or "")
      if safe_p is not None:
        kfs_compact.append({
            "t": float(kf["t"]),
            "abs_path": str(safe_p),
            "novelty": int(kf.get("novelty", 0)),
        })

    ch_str = seg.get("chapter") or ""
    tr_str = seg.get("transcript") or ""
    ocr_str = vlm.get("on_screen_text") or ""
    props_str = vlm.get("visual_props") or ""
    summ_str = vlm.get("topic_summary") or ""

    cur.execute(
        """
            INSERT INTO segments
            (video_id, seg_idx, start_s, end_s, chapter, transcript, words_json, keyframes_json,
             on_screen_text, visual_props, topic_summary, search_queries)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id, seg_idx) DO UPDATE SET
                start_s=excluded.start_s,
                end_s=excluded.end_s,
                chapter=excluded.chapter,
                transcript=excluded.transcript,
                words_json=excluded.words_json,
                keyframes_json=excluded.keyframes_json,
                on_screen_text=excluded.on_screen_text,
                visual_props=excluded.visual_props,
                topic_summary=excluded.topic_summary,
                search_queries=excluded.search_queries
            """,
        (
            meta.video_id,
            int(seg["seg_idx"]),
            float(seg["start_s"]),
            float(seg["end_s"]),
            ch_str,
            tr_str,
            json.dumps(seg.get("words") or [], ensure_ascii=False),
            json.dumps(kfs_compact, ensure_ascii=False),
            ocr_str,
            props_str,
            summ_str,
            sq_str,
        ),
    )
    row = cur.execute(
        "SELECT seg_id FROM segments WHERE video_id = ? AND seg_idx = ?",
        (meta.video_id, int(seg["seg_idx"])),
    ).fetchone()
    sid = int(row[0])
    seg_ids.append(sid)
    fts_rows.append(
        _format_fts_tuple(
            sid,
            meta.clean_title,
            hashtags_str,
            ch_str,
            tr_str,
            ocr_str,
            props_str,
            summ_str,
            sq_str,
        ))
  if fts_rows:
    cur.executemany("INSERT INTO segments_fts_porter VALUES (?, ?, ?, ?, ?, ?)", fts_rows)
    cur.executemany("INSERT INTO segments_fts_trigram VALUES (?, ?, ?, ?, ?, ?)", fts_rows)
  conn.commit()
  return seg_ids


# ---------------------------------------------------------------------------
# Field Builders & OmniEVIE-4B HTTP Client
# ---------------------------------------------------------------------------


def build_segment_text_fields(seg_row: dict, vid_row: dict) -> dict[str, str]:
  title = (vid_row.get("clean_title") or "").strip()
  hashtags = (vid_row.get("hashtags") or "").strip()
  chapter = (seg_row.get("chapter") or "").strip()
  tr = (seg_row.get("transcript") or "").strip()
  ocr = (seg_row.get("on_screen_text") or "").strip()
  props = (seg_row.get("visual_props") or "").strip()
  summ = (seg_row.get("topic_summary") or "").strip()
  sq = (seg_row.get("search_queries") or "").strip()

  fields: dict[str, str] = {}

  spoken_lines = [f"Video: {title}"]
  if chapter:
    spoken_lines.append(f"Chapter: {chapter}")
  if hashtags:
    spoken_lines.append(f"Tags: {hashtags}")
  if tr:
    spoken_lines.append(f"Transcript: {tr}")
  if tr or hashtags or chapter or title:
    fields["spoken"] = "\n".join(spoken_lines)

  vlm_lines = []
  if ocr:
    vlm_lines.append(f"On-screen text: {ocr}")
  if props:
    vlm_lines.append(f"Visual objects & scene: {props}")
  if summ:
    vlm_lines.append(f"Summary: {summ}")
  if sq:
    vlm_lines.append(f"Search topics: {sq}")
  if vlm_lines:
    fields["vlm_context"] = f"Video: {title}\n" + "\n".join(vlm_lines)

  return fields


def _validate_packed_evie_item(item: dict) -> tuple[int, bytes]:
  k = int(item["k"])
  dim = int(item.get("dim", EVIE_DIM))
  codes_bytes = base64.b64decode(item["codes_b64"])
  if not (1 <= k <= EVIE_MAX_K) or dim != EVIE_DIM:
    raise ValueError(f"Invalid OmniEVIE shape k={k}, dim={dim}")
  if len(codes_bytes) != k * EVIE_DIM:
    raise ValueError(f"Invalid OmniEVIE payload length codes={len(codes_bytes)}")
  return k, codes_bytes


class OmniEVIEClient:
  """Thread-safe pooled HTTP client for the OmniEVIE-4B FastAPI server."""

  def __init__(self, base_url: str):
    self.base_url = normalize_http_endpoint(base_url, "--omnievie-url")
    self.sess = requests.Session()
    self.sess.trust_env = False
    adapter = HTTPAdapter(pool_connections=2, pool_maxsize=12)
    self.sess.mount("http://", adapter)
    self.sess.mount("https://", adapter)

  def close(self) -> None:
    self.sess.close()

  def encode_texts(self, texts: list[str]) -> list[dict]:
    if not texts:
      return []
    r = self.sess.post(f"{self.base_url}/encode_texts", json={"texts": texts}, timeout=(3.0, 120.0))
    r.raise_for_status()
    items = r.json()["items"]
    if len(items) != len(texts):
      raise ValueError(f"encode_texts count mismatch: sent {len(texts)}, got {len(items)}")
    return items

  def encode_video_clip(self, frames_bytes: list[bytes], frame_times: list[float]) -> dict:
    b64s = [base64.b64encode(b).decode("ascii") for b in frames_bytes]
    r = self.sess.post(
        f"{self.base_url}/encode_video_clip",
        json={
            "frames_b64": b64s,
            "frame_times": frame_times
        },
        timeout=(3.0, 180.0),
    )
    r.raise_for_status()
    return r.json()

  def encode_query(self, query_text: str) -> dict[str, dict]:
    r = self.sess.post(
        f"{self.base_url}/encode_query",
        json={
            "text": query_text,
            "targets": ["video", "text"]
        },
        timeout=(3.0, 12.0),
    )
    r.raise_for_status()
    raw = r.json()["queries"]
    parsed = {}
    for tgt in ("video", "text"):
      if tgt not in raw:
        raise ValueError(f"Missing target {tgt!r} in encode_query response")
      item = raw[tgt]
      L, D = int(item["length"]), int(item["dim"])
      if L <= 0 or D != EVIE_DIM:
        raise ValueError(f"Invalid query tensor shape L={L}, D={D}")
      vecs = np.frombuffer(base64.b64decode(item["vectors_f32_b64"]), dtype=np.float32)
      weights = np.frombuffer(base64.b64decode(item["weights_f32_b64"]), dtype=np.float32)
      cmask = np.frombuffer(base64.b64decode(item["content_mask_u8_b64"]),
                            dtype=np.uint8).astype(bool)
      if vecs.size != L * D or weights.size != L or cmask.size != L:
        raise ValueError("Mismatched query buffer lengths")
      vecs = vecs.reshape(L, D)
      if not (np.isfinite(vecs).all() and np.isfinite(weights).all()):
        raise ValueError("Non-finite values in query encoding")
      weights = np.maximum(0.0, weights)
      if float(np.sum(weights)) <= 1e-6:
        weights = np.ones(L, dtype=np.float32)
      parsed[tgt] = {"vectors": vecs, "weights": weights, "content_mask": cmask}
    return parsed


# ---------------------------------------------------------------------------
# Indexing Segments With OmniEVIE-4B (Zero Lock Held During Network Calls)
# ---------------------------------------------------------------------------


def embed_pending_segments(
    db_path: Path,
    omnievie_url: str,
    force: bool = False,
    video_id: Optional[str] = None,
) -> dict:
  client_evie = OmniEVIEClient(omnievie_url)
  conn = sqlite3.connect(str(db_path), timeout=30.0)
  conn.row_factory = sqlite3.Row
  try:
    ensure_omo_schema(conn)
    cur = conn.cursor()

    if video_id:
      vrows = cur.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchall()
      srows = cur.execute(
          "SELECT * FROM segments WHERE video_id = ? ORDER BY seg_id ASC",
          (video_id,),
      ).fetchall()
    else:
      vrows = cur.execute("SELECT * FROM videos").fetchall()
      srows = cur.execute("SELECT * FROM segments ORDER BY seg_id ASC").fetchall()

    vids = {r["video_id"]: dict(r) for r in vrows}
    segs = [dict(r) for r in srows]

    have_map: dict[int, set[str]] = {}
    if not force and segs:
      if video_id:
        sids = [int(s["seg_id"]) for s in segs]
        ph = ",".join("?" * len(sids))
        erows = cur.execute(
            f"SELECT seg_id, field FROM evie_records WHERE seg_id IN ({ph})",
            sids,
        ).fetchall()
      else:
        erows = cur.execute("SELECT seg_id, field FROM evie_records").fetchall()
      for sid, fld in erows:
        have_map.setdefault(int(sid), set()).add(fld)
    conn.commit()  # Ensure no open transaction before network calls

    t0 = time.time()
    embedded = 0
    failed = 0

    for idx, s in enumerate(segs, start=1):
      sid = int(s["seg_id"])
      vrow = vids.get(s["video_id"])
      if vrow is None:
        continue
      tfields = build_segment_text_fields(s, vrow)
      have = have_map.get(sid, set())
      has_kfs_json = bool(s["keyframes_json"] and s["keyframes_json"] != "[]")
      if not force and set(tfields.keys()).issubset(have) and ("visual_clip" in have or
                                                               not has_kfs_json):
        continue

      kfs_valid: list[tuple[Path, float]] = []
      try:
        raw_kfs = json.loads(s["keyframes_json"] or "[]")
      except (json.JSONDecodeError, TypeError):
        raw_kfs = []
      for kf in raw_kfs:
        if not isinstance(kf, dict):
          continue
        safe_p = resolve_safe_frame_path(kf.get("abs_path") or "")
        if safe_p is not None:
          kfs_valid.append((safe_p, float(kf.get("t", 0.0))))

      wanted = set(tfields.keys()) | ({"visual_clip"} if kfs_valid else set())
      if not force and wanted.issubset(have):
        continue

      # 1. Perform all blocking HTTP calls OUTSIDE any SQLite write transaction
      try:
        clip_payload = None
        if kfs_valid and (force or "visual_clip" not in have):
          f_bytes = [p.read_bytes() for p, _ in kfs_valid]
          f_times = [t for _, t in kfs_valid]
          clip_res = client_evie.encode_video_clip(f_bytes, f_times)
          k_v, codes_v = _validate_packed_evie_item(clip_res)
          clip_payload = (
              k_v,
              codes_v,
              json.dumps(clip_res["cluster_spans"]),
              json.dumps(clip_res["group_times"]),
          )

        missing_t = [f for f in tfields if force or f not in have]
        text_payloads: list[tuple[str, int, bytes]] = []
        if missing_t:
          enc_items = client_evie.encode_texts([tfields[f] for f in missing_t])
          for fname, item in zip(missing_t, enc_items):
            k_t, codes_t = _validate_packed_evie_item(item)
            text_payloads.append((fname, k_t, codes_t))
      except Exception as e:
        failed += 1
        log.warning("Failed to embed segment %d: %s", sid, e)
        continue

      # 2. Commit each segment immediately (<0.5 ms write lock in WAL mode)
      if force:
        cur.execute("DELETE FROM evie_records WHERE seg_id = ?", (sid,))
      if clip_payload is not None:
        cur.execute(
            """
                    INSERT OR REPLACE INTO evie_records
                    (seg_id, field, modality, k, codes_i8, cluster_spans_json, group_times_json)
                    VALUES (?, 'visual_clip', 'video', ?, ?, ?, ?)
                    """,
            (sid, *clip_payload),
        )
      for fname, k_t, codes_t in text_payloads:
        cur.execute(
            """
                    INSERT OR REPLACE INTO evie_records
                    (seg_id, field, modality, k, codes_i8, cluster_spans_json, group_times_json)
                    VALUES (?, ?, 'text', ?, ?, NULL, NULL)
                    """,
            (sid, fname, k_t, codes_t),
        )
      conn.commit()

      embedded += 1
      if embedded % 25 == 0:
        rate = embedded / max(0.1, time.time() - t0)
        log.info("Embedded %d segments (%d/%d, %.2f seg/s)", embedded, idx, len(segs), rate)

    if video_id is None:
      expected_fts = cur.execute(
          "SELECT count(*) FROM segments s JOIN videos v ON v.video_id = s.video_id").fetchone()[0]
      porter_cnt = cur.execute("SELECT count(*) FROM segments_fts_porter").fetchone()[0]
      trigram_cnt = cur.execute("SELECT count(*) FROM segments_fts_trigram").fetchone()[0]
      if porter_cnt != expected_fts or trigram_cnt != expected_fts:
        rebuild_omo_fts(conn)
    return {
        "model": "omnievie",
        "embedded": embedded,
        "failed": failed,
        "elapsed_s": round(time.time() - t0, 2)
    }
  finally:
    client_evie.close()
    conn.close()


def is_video_fully_indexed(conn: sqlite3.Connection, video_id: str) -> bool:
  """
  Verifies that `video_id` exists in `videos`, has >=1 segment, has FTS5 rows in both
  porter and trigram tables for every segment, and has every expected OmniEVIE field.
  """
  old_factory = conn.row_factory
  conn.row_factory = sqlite3.Row
  try:
    cur = conn.cursor()
    vrow_raw = cur.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
    if vrow_raw is None:
      return False
    vrow = dict(vrow_raw)
    srows = cur.execute(
        "SELECT * FROM segments WHERE video_id = ? ORDER BY seg_id ASC",
        (video_id,),
    ).fetchall()
    if not srows:
      return False

    sids = [int(r["seg_id"]) for r in srows]
    ph = ",".join("?" * len(sids))
    porter_sids = {
        int(r[0]) for r in cur.execute(
            f"SELECT seg_id FROM segments_fts_porter WHERE seg_id IN ({ph})",
            sids,
        ).fetchall()
    }
    trigram_sids = {
        int(r[0]) for r in cur.execute(
            f"SELECT seg_id FROM segments_fts_trigram WHERE seg_id IN ({ph})",
            sids,
        ).fetchall()
    }
    if len(porter_sids) != len(sids) or len(trigram_sids) != len(sids):
      return False

    have_map: dict[int, set[str]] = {}
    for r in cur.execute(
        f"SELECT seg_id, field FROM evie_records WHERE seg_id IN ({ph})",
        sids,
    ).fetchall():
      have_map.setdefault(int(r[0]), set()).add(str(r[1]))

    for sraw in srows:
      s = dict(sraw)
      sid = int(s["seg_id"])
      wanted = set(build_segment_text_fields(s, vrow).keys())
      try:
        raw_kfs = json.loads(s["keyframes_json"] or "[]")
      except (json.JSONDecodeError, TypeError):
        raw_kfs = []
      if any(
          isinstance(kf, dict) and resolve_safe_frame_path(kf.get("abs_path") or "") is not None
          for kf in raw_kfs):
        wanted.add("visual_clip")
      if not wanted or not wanted.issubset(have_map.get(sid, set())):
        return False
    return True
  finally:
    conn.row_factory = old_factory


# ---------------------------------------------------------------------------
# Timestamp Snapping (Spoken Word Window + OmniEVIE ST-HAC Cluster Localization)
# ---------------------------------------------------------------------------


def snap_spoken_timestamp(query_str: str,
                          seg_meta: dict,
                          lead_in_s: float = 2.0) -> Optional[float]:
  """Finds the earliest dense match of query words in seg_meta['words'] and rewinds lead_in_s."""
  words = seg_meta.get("words") or []
  if not words:
    return None

  q_toks = []
  seen_qt = set()
  for t in UNICODE_WORD_RE.findall(query_str):
    ft = fold_diacritics(t).lower()
    if ft not in STOPWORDS and len(ft) >= 2 and ft not in seen_qt:
      seen_qt.add(ft)
      q_toks.append(ft)
  if not q_toks:
    return None

  def _stem_lite(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
      if tok.endswith(suf) and len(tok) - len(suf) >= 4:
        return tok[:-len(suf)]
    return tok

  q_stems = {qt: _stem_lite(qt) for qt in q_toks}

  def _word_matches(word_str: str) -> dict[str, float]:
    raw_str = str(word_str)
    tokens = UNICODE_WORD_RE.findall(raw_str)
    if not tokens:
      return {}
    candidates = [fold_diacritics(t).lower() for t in tokens]
    if 1 < len(tokens) <= 3 and not any(ch.isspace() for ch in raw_str) and "/" not in raw_str:
      candidates.append(fold_diacritics("".join(tokens)).lower())

    hits: dict[str, float] = {}
    for w_clean in candidates:
      if len(w_clean) < 2:
        continue
      w_stem = _stem_lite(w_clean)
      for qt in q_toks:
        if qt == w_clean or q_stems[qt] == w_stem or (len(qt) == 3 and w_clean == qt + "s"):
          hits[qt] = 1.0
        elif len(qt) >= 4 and len(w_clean) >= 4 and hits.get(qt, 0.0) < 0.75:
          shorter, longer = (qt, w_clean) if len(qt) <= len(w_clean) else (w_clean, qt)
          if longer.startswith(shorter) and (len(shorter) / len(longer)) >= 0.75:
            hits[qt] = 0.75
    return hits

  best_score = 0.0
  best_time = None
  for i, w in enumerate(words):
    first_hits = _word_matches(w.get("word", ""))
    if not first_hits:
      continue
    t0 = float(w.get("start", 0.0))
    matched_q = dict(first_hits)
    j = i + 1
    while j < len(words) and float(words[j].get("start", 0.0)) - t0 <= 6.5:
      for qt, weight in _word_matches(words[j].get("word", "")).items():
        if weight > matched_q.get(qt, 0.0):
          matched_q[qt] = weight
      j += 1
    sc = float(sum(matched_q.values()))
    if sc > best_score:
      best_score = sc
      best_time = t0

  if best_time is not None and best_score >= 0.75:
    return max(float(seg_meta["start_s"]), round(best_time - lead_in_s, 1))
  return None


def localize_evie_clip_timestamp(
    q_video: dict,
    codes_i8: np.ndarray,
    cluster_spans: list,
    group_times: list,
    lead_in_s: float = 2.0,
    seg_start_s: Optional[float] = None,
    seg_end_s: Optional[float] = None,
) -> Optional[float]:
  """Zero-reencode ST-HAC temporal heat localization directly over stored int8 centroids."""
  if not cluster_spans or not group_times or codes_i8.shape[0] == 0:
    return None
  cmask = q_video["content_mask"]
  u = q_video["vectors"][cmask] if cmask.any() else q_video["vectors"]
  w = q_video["weights"][cmask] if cmask.any() else q_video["weights"]
  if u.shape[0] == 0:
    return None

  mu = codes_i8.astype(np.float32) / EVIE_SCALE
  sims = u @ mu.T
  if not np.isfinite(sims).all():
    return None
  arg = np.argmax(sims, axis=1)
  max_sim = sims[np.arange(sims.shape[0]), arg]
  contrib = w * np.maximum(0.0, max_sim - NOISE_THETA)

  num_groups = len(group_times)
  heat = np.zeros(num_groups, dtype=np.float32)
  for k_idx, c_val in zip(arg.tolist(), contrib.tolist()):
    if not (c_val > 0.0) or k_idx >= len(cluster_spans):
      continue
    span = cluster_spans[k_idx]
    if not isinstance(span, (list, tuple)) or len(span) < 2:
      continue
    g0 = max(0, min(num_groups - 1, int(span[0])))
    g1 = max(g0, min(num_groups - 1, int(span[1])))
    heat[g0:g1 + 1] += c_val / float(g1 - g0 + 1)

  peak_g = int(np.argmax(heat))
  if not (float(heat[peak_g]) > 0.0):
    return None
  gt = group_times[peak_g]
  if not isinstance(gt, (list, tuple)) or len(gt) < 2:
    return None
  g_start = float(gt[0])
  g_mid = 0.5 * (g_start + float(gt[1]))
  peak_t = min(g_mid, g_start + max(0.0, lead_in_s))
  snapped = max(0.0, round(peak_t - lead_in_s, 1))
  if seg_start_s is not None:
    snapped = max(max(0.0, float(seg_start_s) - lead_in_s), snapped)
  if seg_end_s is not None:
    snapped = min(float(seg_end_s), snapped)
  return snapped


# ---------------------------------------------------------------------------
# Fast In-Memory OmniEVIE-4B + Score-Gated FTS5 Hybrid Search Engine
# ---------------------------------------------------------------------------


class OmoHybridSearchEngine:

  def __init__(self, db_path: Path | str, omnievie_url: str):
    self.db_path = Path(db_path)
    self._lock = threading.RLock()
    self._reload_lock = threading.RLock()
    self.evie_client = OmniEVIEClient(omnievie_url)
    self._loaded_sig: tuple[int, int, int, int] = (0, 0, 0, 0)

    self.videos: dict[str, dict] = {}
    self.segments: dict[int, dict] = {}
    self.seg_ids = np.array([], dtype=np.int32)
    self.seg_id_to_pos: dict[int, int] = {}
    self.seg_kinds: list[str] = []

    self.evie_codes = np.zeros((0, EVIE_MAX_K, EVIE_DIM), dtype=np.int8)
    self.evie_valid = np.zeros((0, EVIE_MAX_K), dtype=bool)
    self.evie_seg_pos = np.array([], dtype=np.int32)
    self.evie_fields: list[str] = []
    self.evie_is_video = np.array([], dtype=bool)
    self.evie_loc_meta: list[Optional[tuple[np.ndarray, list, list]]] = []
    self.seg_pos_to_vis_rec: dict[int, int] = {}

    try:
      self.reload()
    except Exception:
      self.evie_client.close()
      raise

  def reload_if_changed(self) -> bool:
    with self._lock:
      loaded_sig = self._loaded_sig
    if _db_file_signature(self.db_path) == loaded_sig:
      return False

    with self._reload_lock:
      with self._lock:
        if _db_file_signature(self.db_path) == self._loaded_sig:
          return False
      self._reload_unlocked()
      return True

  def reload(self) -> None:
    with self._reload_lock:
      self._reload_unlocked()

  def _reload_unlocked(self) -> None:
    t0 = time.time()
    if not self.db_path.exists() or self.db_path.stat().st_size == 0:
      conn_init = sqlite3.connect(str(self.db_path), timeout=30.0)
      try:
        ensure_omo_schema(conn_init)
      finally:
        conn_init.close()

    conn = sqlite3.connect(_sqlite_ro_uri(self.db_path), uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
      cur = conn.cursor()
      cur.execute("BEGIN")
      sig_at_begin = _db_file_signature(self.db_path)
      videos = {}
      for r in cur.execute("SELECT * FROM videos").fetchall():
        vid = str(r["video_id"] or "")
        if VALID_YT_ID_RE.match(vid):
          videos[vid] = dict(r)
      seg_rows = cur.execute("SELECT * FROM segments ORDER BY seg_id ASC").fetchall()
      erows = cur.execute(
          "SELECT seg_id, field, modality, k, codes_i8, cluster_spans_json, group_times_json "
          "FROM evie_records ORDER BY seg_id ASC").fetchall()
      conn.rollback()
      sig_before_close = _db_file_signature(self.db_path)
    finally:
      conn.close()
    sig_after_close = _db_file_signature(self.db_path)
    loaded_sig = sig_after_close if sig_before_close == sig_at_begin else sig_at_begin

    segments: dict[int, dict] = {}
    seg_ids_list: list[int] = []
    seg_kinds: list[str] = []

    for r in seg_rows:
      d = dict(r)
      sid = int(d["seg_id"])
      vid = d["video_id"]
      if vid not in videos:
        continue
      try:
        words_parsed = json.loads(d.pop("words_json") or "[]")
        d["words"] = words_parsed if isinstance(words_parsed, list) else []
      except (json.JSONDecodeError, TypeError):
        d["words"] = []
      d.pop("keyframes_json", None)
      segments[sid] = d
      seg_ids_list.append(sid)
      seg_kinds.append(videos[vid]["kind"])

    seg_id_to_pos = {sid: idx for idx, sid in enumerate(seg_ids_list)}

    n_rec = len(erows)
    codes = np.zeros((n_rec, EVIE_MAX_K, EVIE_DIM), dtype=np.int8)
    valid = np.zeros((n_rec, EVIE_MAX_K), dtype=bool)
    s_pos = np.empty(n_rec, dtype=np.int32)
    fields: list[str] = []
    is_vid = np.zeros(n_rec, dtype=bool)
    loc_meta: list[Optional[tuple[np.ndarray, list, list]]] = []
    seg_pos_to_vis_rec: dict[int, int] = {}
    keep = 0

    for r in erows:
      sid = int(r["seg_id"])
      if sid not in seg_id_to_pos:
        continue
      k = int(r["k"])
      raw_codes = r["codes_i8"]
      if k <= 0 or k > EVIE_MAX_K or len(raw_codes) != k * EVIE_DIM:
        continue
      c_arr = np.frombuffer(raw_codes, dtype=np.int8).reshape(k, EVIE_DIM)
      sp = seg_id_to_pos[sid]
      codes[keep, :k, :] = c_arr
      valid[keep, :k] = True
      s_pos[keep] = sp
      fields.append(r["field"])
      is_v = r["modality"] == "video"
      is_vid[keep] = is_v
      if is_v and r["cluster_spans_json"] and r["group_times_json"]:
        try:
          cspans = json.loads(r["cluster_spans_json"])
          gtimes = json.loads(r["group_times_json"])
          loc_meta.append((c_arr.copy(), cspans, gtimes))
          seg_pos_to_vis_rec[sp] = keep
        except (json.JSONDecodeError, TypeError):
          loc_meta.append(None)
      else:
        loc_meta.append(None)
      keep += 1

    with self._lock:
      self.videos = videos
      self.segments = segments
      self.seg_ids = np.array(seg_ids_list, dtype=np.int32)
      self.seg_id_to_pos = seg_id_to_pos
      self.seg_kinds = seg_kinds
      self.evie_codes = codes[:keep]
      self.evie_valid = valid[:keep]
      self.evie_seg_pos = s_pos[:keep]
      self.evie_fields = fields
      self.evie_is_video = is_vid[:keep]
      self.evie_loc_meta = loc_meta
      self.seg_pos_to_vis_rec = seg_pos_to_vis_rec
      self._loaded_sig = loaded_sig

    log.info(
        "Loaded %d segments (%d vector records) in %.1f ms",
        len(seg_ids_list),
        keep,
        (time.time() - t0) * 1000,
    )

  def _fts_scores(
      self,
      query_str: str,
      segments_snap: dict[int, dict],
      videos_snap: dict[str, dict],
      allowed_seg_ids: Optional[set[int]] = None,
  ) -> tuple[dict[int, float], dict[int, float], list[str]]:
    raw_tokens = extract_query_tokens(query_str, max_tokens=24)
    sig_tokens = [t for t in raw_tokens if t.lower() not in STOPWORDS and len(t) >= 2]
    if not sig_tokens:
      sig_tokens = [t for t in raw_tokens if len(t) >= 2]

    # SQLite unicode61 already strips NFKD combining marks ('Blåhaj' == 'Blahaj'),
    # so deduplicate NFKD-equivalent tokens to prevent 2x BM25 double-counting while
    # keeping distinct LATIN_FOLD_MAP expansions ('Søren' + 'Soren', 'Straße' + 'Strasse').
    porter_tokens: list[str] = []
    seen_u61: set[str] = set()
    for t in sig_tokens:
      u61_key = _strip_combining_marks(t).lower()
      if u61_key not in seen_u61:
        seen_u61.add(u61_key)
        porter_tokens.append(t)

    cjk_runs = CJK_RUN_RE.findall(query_str)

    porter_scores: dict[int, float] = {}
    trigram_scores: dict[int, float] = {}
    unmatched_tokens: list[str] = []
    subset_filter = allowed_seg_ids is not None and len(allowed_seg_ids) < len(segments_snap)

    # Scale FTS fetch limit up when filtering to a small subset so long VODs don't starve it
    porter_limit = 500 if subset_filter else 180
    trigram_limit = 400 if subset_filter else 140

    def _fts_quote(tok: str) -> str:
      return '"' + tok.replace('"', '""') + '"'

    conn = sqlite3.connect(_sqlite_ro_uri(self.db_path), uri=True, timeout=15.0)
    cur = conn.cursor()
    try:
      cur.execute("BEGIN")
      if porter_tokens:
        or_expr = " OR ".join(_fts_quote(t) for t in porter_tokens)
        cur.execute(
            f"SELECT seg_id, -bm25(segments_fts_porter, 0.0, 4.2, 2.5, 2.6, 3.0, 2.4) "
            f"AS sc FROM segments_fts_porter WHERE segments_fts_porter MATCH ? "
            f"ORDER BY sc DESC LIMIT {porter_limit}",
            (or_expr,),
        )
        for sid, sc in cur.fetchall():
          sid = int(sid)
          if allowed_seg_ids is None or sid in allowed_seg_ids:
            porter_scores[sid] = float(sc)

        # Group original + folded forms so 'Blåhaj' isn't flagged OOV if 'blahaj' matched
        checked_roots: set[str] = set()
        for t in porter_tokens:
          root = fold_diacritics(t).lower()
          if len(root) >= 5 and root not in checked_roots:
            checked_roots.add(root)
            q_variants = {_fts_quote(t), _fts_quote(root)}
            probe_expr = " OR ".join(sorted(q_variants))
            if subset_filter and allowed_seg_ids is not None:
              rows = cur.execute(
                  "SELECT seg_id FROM segments_fts_porter WHERE segments_fts_porter MATCH ?",
                  (probe_expr,),
              ).fetchall()
              has_match = any(int(r[0]) in allowed_seg_ids for r in rows)
            else:
              has_match = (cur.execute(
                  "SELECT 1 FROM segments_fts_porter WHERE segments_fts_porter MATCH ? LIMIT 1",
                  (probe_expr,),
              ).fetchone() is not None)
            if not has_match:
              unmatched_tokens.append(root)

      unique_folded_roots = list(
          dict.fromkeys(fold_diacritics(t).lower() for t in sig_tokens if len(t) >= 4))
      tri_tokens = unmatched_tokens if unmatched_tokens else unique_folded_roots
      grams: list[str] = []
      if tri_tokens and (unmatched_tokens or len(unique_folded_roots) <= 4):
        for tl in tri_tokens:
          if len(tl) == 3:
            grams.append(_fts_quote(tl))
          elif len(tl) > 3:
            for i in range(len(tl) - 2):
              grams.append(_fts_quote(tl[i:i + 3]))
      for run in cjk_runs:
        if len(run) >= 3:
          for i in range(len(run) - 2):
            grams.append(_fts_quote(run[i:i + 3]))

      if grams:
        unique_grams = list(dict.fromkeys(grams))[:64]
        tri_expr = " OR ".join(unique_grams)
        cur.execute(
            f"SELECT seg_id, -bm25(segments_fts_trigram, 0.0, 3.5, 2.0, 2.2, 2.6, 2.0) "
            f"AS sc FROM segments_fts_trigram WHERE segments_fts_trigram MATCH ? "
            f"ORDER BY sc DESC LIMIT {trigram_limit}",
            (tri_expr,),
        )
        for sid, sc in cur.fetchall():
          sid = int(sid)
          if allowed_seg_ids is None or sid in allowed_seg_ids:
            trigram_scores[sid] = float(sc)

        # Fast in-memory OOV fuzzy typo recovery (zero unindexed SQL table scan)
        if unmatched_tokens and trigram_scores:
          top_sids = [sid for sid, _ in sorted(trigram_scores.items(), key=lambda x: -x[1])[:35]]
          for dsid in top_sids:
            s_doc = segments_snap.get(dsid)
            if not s_doc:
              continue
            v_doc = videos_snap.get(s_doc["video_id"], {})
            parts = [
                v_doc.get("clean_title", ""),
                v_doc.get("hashtags", ""),
                s_doc.get("chapter", ""),
                s_doc.get("transcript", ""),
                s_doc.get("on_screen_text", ""),
                s_doc.get("visual_props", ""),
                s_doc.get("topic_summary", ""),
                s_doc.get("search_queries", ""),
            ]
            words = {
                fold_diacritics(w).lower() for w in UNICODE_WORD_RE.findall(" ".join(
                    str(x or "") for x in parts)) if len(w) >= 4
            }
            bonus = 0.0
            for ut in unmatched_tokens:
              best_ratio = max(
                  (difflib.SequenceMatcher(None, ut, w).ratio()
                   for w in words
                   if abs(len(w) - len(ut)) <= 3),
                  default=0.0,
              )
              if best_ratio >= 0.80:
                bonus += best_ratio * 22.0
            if bonus > 0:
              trigram_scores[dsid] = trigram_scores.get(dsid, 0.0) + bonus
      conn.rollback()
    except sqlite3.OperationalError as e:
      log.warning("FTS5 warning: %s", e)
    finally:
      conn.close()

    return porter_scores, trigram_scores, unmatched_tokens

  @staticmethod
  def _score_evie_snapshot(
      num_segs: int,
      valid_seg_mask: np.ndarray,
      evie_codes: np.ndarray,
      evie_valid: np.ndarray,
      evie_seg_pos: np.ndarray,
      evie_fields: list[str],
      evie_is_video: np.ndarray,
      q_parsed: dict[str, dict],
  ) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Vectorized noise-floor MaxSim calibrated across the full corpus snapshot."""
    max1 = np.full(num_segs, -1e9, dtype=np.float32)
    max2 = np.full(num_segs, -1e9, dtype=np.float32)
    best_raw_cos = np.zeros(num_segs, dtype=np.float32)
    best_field: dict[int, str] = {}

    n_rec = len(evie_fields)
    if n_rec == 0:
      return max1, best_raw_cos, best_field

    rec_scores = np.full(n_rec, -1e9, dtype=np.float32)
    rec_raw_cos = np.zeros(n_rec, dtype=np.float32)

    for is_v_flag, q_key in ((True, "video"), (False, "text")):
      idxs = np.where(evie_is_video == is_v_flag)[0]
      if idxs.size == 0:
        continue
      u = q_parsed[q_key]["vectors"]
      w = q_parsed[q_key]["weights"]
      w_sum = max(1e-6, float(np.sum(w)))

      raw_group = np.empty(idxs.size, dtype=np.float32)
      cos_group = np.empty(idxs.size, dtype=np.float32)
      chunk = 512
      for st in range(0, idxs.size, chunk):
        sub = idxs[st:st + chunk]
        c_f32 = evie_codes[sub].astype(np.float32) / EVIE_SCALE
        val_mask = evie_valid[sub]
        sim = np.einsum("lh,ckh->clk", u, c_f32)
        sim = np.where(val_mask[:, None, :], sim, -1e9)
        best = np.max(sim, axis=2)
        best = np.where(best > -1e8, best, 0.0)
        cos_group[st:st + chunk] = np.clip((best @ w) / w_sum, 0.0, 1.0)
        boosted = best + NOISE_BETA * np.maximum(0.0, best - NOISE_THETA)
        raw_group[st:st + chunk] = (boosted @ w) / w_sum

      rec_scores[idxs] = raw_group
      rec_raw_cos[idxs] = cos_group

    v_idxs = np.where((evie_is_video) & (rec_scores > -1e8))[0]
    t_idxs = np.where((~evie_is_video) & (rec_scores > -1e8))[0]
    if v_idxs.size >= 4 and t_idxs.size >= 4:
      v_med = float(np.median(rec_scores[v_idxs]))
      t_med = float(np.median(rec_scores[t_idxs]))
      v_std = max(0.02, float(np.std(rec_scores[v_idxs])))
      t_std = max(0.02, float(np.std(rec_scores[t_idxs])))
      # Bound std ratio so narrow spoken-only variance never crushes strong visual outliers
      scale = max(0.80, min(1.25, t_std / v_std))
      rec_scores[v_idxs] = t_med + (rec_scores[v_idxs] - v_med) * scale

      vc_med = float(np.median(rec_raw_cos[v_idxs]))
      tc_med = float(np.median(rec_raw_cos[t_idxs]))
      vc_std = max(0.01, float(np.std(rec_raw_cos[v_idxs])))
      tc_std = max(0.01, float(np.std(rec_raw_cos[t_idxs])))
      c_scale = max(0.80, min(1.25, tc_std / vc_std))
      rec_raw_cos[v_idxs] = np.clip(
          tc_med + (rec_raw_cos[v_idxs] - vc_med) * c_scale,
          0.0,
          1.0,
      )

    allowed_mask = valid_seg_mask.tolist()
    for sc, rcos, s_pos, fld in zip(rec_scores.tolist(), rec_raw_cos.tolist(),
                                    evie_seg_pos.tolist(), evie_fields):
      if sc <= -1e8 or not allowed_mask[s_pos]:
        continue
      if sc > max1[s_pos]:
        max2[s_pos] = max1[s_pos]
        max1[s_pos] = sc
        best_raw_cos[s_pos] = rcos
        best_field[s_pos] = fld
      elif sc > max2[s_pos]:
        max2[s_pos] = sc

    combined = np.where(max2 > 0.0, max1 + 0.14 * max2, max1)
    return combined, best_raw_cos, best_field

  def search(
      self,
      query_str: str,
      n: int = 5,
      allowed_kinds: Optional[set[str]] = None,
      use_fts: bool = True,
      dedup_window_s: float = 45.0,
      max_per_video: int = 2,
      min_similarity: float = DEFAULT_MIN_SIMILARITY,
  ) -> list[dict]:
    if n <= 0:
      return []
    query_str = (query_str or "").strip()[:512]
    if not query_str:
      return []

    # Auto-pick up external sync_channel commits via cheap stat() check
    self.reload_if_changed()

    with self._lock:
      seg_ids = self.seg_ids
      seg_kinds = self.seg_kinds
      segments = self.segments
      videos = self.videos
      evie_codes = self.evie_codes
      evie_valid = self.evie_valid
      evie_seg_pos = self.evie_seg_pos
      evie_fields = self.evie_fields
      evie_is_video = self.evie_is_video
      evie_loc_meta = self.evie_loc_meta
      seg_pos_to_vis_rec = self.seg_pos_to_vis_rec

    if len(seg_ids) == 0:
      return []

    if allowed_kinds:
      valid_seg_mask = np.array([k in allowed_kinds for k in seg_kinds], dtype=bool)
    else:
      valid_seg_mask = np.ones(len(seg_ids), dtype=bool)

    valid_pos = np.where(valid_seg_mask)[0]
    if valid_pos.size == 0:
      return []

    sid_to_pos = {int(seg_ids[p]): int(p) for p in valid_pos}
    allowed_sids = set(sid_to_pos.keys())

    q_parsed = None
    best_field: dict[int, str] = {}
    sid_to_dense: dict[int, float] = {}
    sid_to_similarity: dict[int, float] = {}
    final_scores: dict[int, float] = {}
    rrf_k = 60.0

    if len(evie_fields) > 0:
      try:
        q_parsed = self.evie_client.encode_query(query_str)
      except Exception as e:
        if not use_fts:
          raise
        log.warning("OmniEVIE unavailable (%s); falling back to FTS5", e)

    if q_parsed is not None:
      seg_scores, seg_raw_cos, best_field = self._score_evie_snapshot(
          num_segs=len(seg_ids),
          valid_seg_mask=valid_seg_mask,
          evie_codes=evie_codes,
          evie_valid=evie_valid,
          evie_seg_pos=evie_seg_pos,
          evie_fields=evie_fields,
          evie_is_video=evie_is_video,
          q_parsed=q_parsed,
      )
      scored_pos = valid_pos[seg_scores[valid_pos] > -1e8]
      order = scored_pos[np.argsort(-seg_scores[scored_pos])]
      for rk, p in enumerate(order.tolist(), start=1):
        sid = int(seg_ids[p])
        dsc = float(seg_scores[p])
        sid_to_dense[sid] = dsc
        sid_to_similarity[sid] = float(seg_raw_cos[p])
        final_scores[sid] = (1.0 / (rrf_k + rk)) + 0.022 * dsc

    porter_sc: dict[int, float] = {}
    trigram_sc: dict[int, float] = {}
    if use_fts:
      porter_sc, trigram_sc, unmatched_tokens = self._fts_scores(
          query_str,
          segments_snap=segments,
          videos_snap=videos,
          allowed_seg_ids=allowed_sids,
      )
      lexical_only = not final_scores
      if porter_sc:
        p_sorted = sorted(porter_sc.items(), key=lambda x: -x[1])
        max_p = max(1e-6, p_sorted[0][1])
        fifth_p = p_sorted[min(4, len(p_sorted) - 1)][1] if len(p_sorted) > 1 else max_p
        dominance = max_p / max(0.1, fifth_p)
        p_gate = 1.0 if lexical_only else min(1.0, max(0.0, (max_p - 4.0) / 12.0))
        p_weight = 1.15 if (lexical_only or (max_p >= 15.0 and dominance >= 1.20)) else 0.55
        if p_gate > 0.02:
          for rk, (sid, sc) in enumerate(p_sorted[:100], start=1):
            if sc <= 0:
              continue
            if sid in final_scores or (sid in allowed_sids and sid not in sid_to_dense):
              rel = (sc / max_p)**1.5
              final_scores[sid] = final_scores.get(sid,
                                                   0.0) + (p_weight * p_gate * rel) / (rrf_k + rk)

      if trigram_sc:
        t_sorted = sorted(trigram_sc.items(), key=lambda x: -x[1])
        max_t = max(1e-6, t_sorted[0][1])
        t_gate = 1.0 if (lexical_only or unmatched_tokens) else min(1.0,
                                                                    max(0.0, (max_t - 9.0) / 20.0))
        t_weight = 1.10 if (lexical_only or unmatched_tokens) else 0.25
        if t_gate > 0.02:
          for rk, (sid, sc) in enumerate(t_sorted[:80], start=1):
            if sc <= 0:
              continue
            if sid in final_scores or (sid in allowed_sids and sid not in sid_to_dense):
              rel = (sc / max_t)**1.5
              final_scores[sid] = final_scores.get(sid,
                                                   0.0) + (t_weight * t_gate * rel) / (rrf_k + rk)

    if not final_scores:
      return []

    ranked_sids = sorted(final_scores.keys(), key=lambda s: (-final_scores[s], s))

    results: list[dict] = []
    picked_times_by_vid: dict[str, list[float]] = {}

    for sid in ranked_sids:
      if results and q_parsed is not None and min_similarity > 0.0:
        if sid in sid_to_dense:
          if sid_to_similarity.get(sid, 0.0) < min_similarity:
            continue
        elif porter_sc.get(sid, 0.0) < 10.0 and trigram_sc.get(sid, 0.0) < 18.0:
          continue
      seg = segments[sid]
      vid_id = seg["video_id"]
      if not VALID_YT_ID_RE.match(vid_id):
        continue
      vmeta = videos[vid_id]
      kind = vmeta["kind"]
      s_pos = sid_to_pos[sid]
      win_fld = best_field.get(s_pos, "fts" if sid not in sid_to_dense else "spoken")

      if kind == "short":
        best_t = 0.0
        url = f"https://youtu.be/{vid_id}"
      else:
        spoken_t = snap_spoken_timestamp(query_str, seg)
        vis_t = None
        if q_parsed is not None and (win_fld == "visual_clip" or spoken_t is None):
          vis_rec_idx = seg_pos_to_vis_rec.get(s_pos)
          if vis_rec_idx is not None and evie_loc_meta[vis_rec_idx] is not None:
            c_arr, cspans, gtimes = evie_loc_meta[vis_rec_idx]
            vis_t = localize_evie_clip_timestamp(
                q_parsed["video"],
                c_arr,
                cspans,
                gtimes,
                seg_start_s=float(seg["start_s"]),
                seg_end_s=float(seg["end_s"]),
            )

        if win_fld == "visual_clip":
          best_t = vis_t if vis_t is not None else (
              spoken_t if spoken_t is not None else float(seg["start_s"]))
        else:
          best_t = spoken_t if spoken_t is not None else (
              vis_t if vis_t is not None else float(seg["start_s"]))

        max_safe_t = max(0.0, float(vmeta["duration_s"]) - 12.0)
        best_t = max(0.0, min(best_t, max_safe_t))
        if best_t >= 2.0:
          url = f"https://youtu.be/{vid_id}?t={int(round(best_t))}"
        else:
          url = f"https://youtu.be/{vid_id}"

      prev_ts = picked_times_by_vid.get(vid_id, [])
      if kind == "short" and prev_ts:
        continue
      if len(prev_ts) >= max_per_video:
        continue
      if any(abs(best_t - pt) < dedup_window_s for pt in prev_ts):
        continue

      picked_times_by_vid.setdefault(vid_id, []).append(best_t)
      results.append({
          "seg_id": sid,
          "video_id": vid_id,
          "kind": kind,
          "title": vmeta["clean_title"],
          "upload_date": vmeta["upload_date"],
          "duration_s": vmeta["duration_s"],
          "seg_start_s": seg["start_s"],
          "seg_end_s": seg["end_s"],
          "timestamp_s": round(best_t, 1),
          "timestamp_str": format_hhmmss(best_t),
          "url": url,
          "matched_field": win_fld,
          "transcript_snippet": (seg["transcript"] or "")[:220],
          "visual_props": seg["visual_props"] or "",
          "on_screen_text": seg["on_screen_text"] or "",
          "topic_summary": seg["topic_summary"] or "",
          "similarity": round(sid_to_similarity[sid], 4) if sid in sid_to_similarity else None,
          "dense_score": round(sid_to_dense.get(sid, 0.0), 4),
          "hybrid_score": round(final_scores[sid], 6),
      })
      if len(results) >= n:
        break

    return results
