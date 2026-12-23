#!/usr/bin/env python3
"""
OmniEVIE-4B Video Segment Index & Hybrid Search Engine for @omoimei.

Combines:
  - Tencent/OmniEVIE-4B ST-HAC multi-vector late interaction (K<=128 x 64D int8 clusters)
  - Zero-reencode ST-HAC temporal cluster localization + Crispasr word-window timestamp snapping
  - Score-gated SQLite FTS5 (Porter + Trigram + Unicode/diacritic folding + OOV fuzzy typo recovery)
  - Automatic DB change detection + graceful lexical fallback if the GPU embedder is offline
"""

from __future__ import annotations

import base64
import difflib
import json
import os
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

from omo_media import VALID_YT_ID_RE, VideoMeta, format_hhmmss, resolve_safe_frame_path

OMNIEVIE_URL = os.environ.get("OMNIEVIE_URL", "http://192.168.1.213:8092")

NOISE_THETA = 0.38
NOISE_BETA = 2.5
EVIE_SCALE = 127.0
EVIE_DIM = 64
EVIE_MAX_K = 128

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i",
    "if", "in", "into", "is", "it", "its", "my", "no", "not", "of", "on", "or",
    "so", "that", "the", "their", "them", "there", "these", "this", "to", "up",
    "vs", "was", "we", "what", "when", "where", "which", "who", "why", "with",
    "omo", "omoimei", "video", "videos", "short", "shorts", "stream", "vtuber",
    "part", "clip", "talking", "about",
}

UNICODE_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")
LATIN_FOLD_MAP = str.maketrans({
    "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "ß": "ss",
    "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ð": "d", "Ð": "D",
})


def fold_diacritics(token: str) -> str:
    """Folds accented Latin words ('Blåhaj' -> 'blahaj', 'Pokémon' -> 'pokemon')."""
    mapped = token.translate(LATIN_FOLD_MAP)
    nfkd = unicodedata.normalize("NFKD", mapped)
    return "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")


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
        wal_sig = (wst.st_mtime_ns, wst.st_size)
    except OSError:
        wal_sig = (0, 0)
    return (*db_sig, *wal_sig)


# ---------------------------------------------------------------------------
# SQLite Schema & FTS5 Setup
# ---------------------------------------------------------------------------

def ensure_omo_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS videos (
            video_id TEXT PRIMARY KEY,
            upload_date TEXT,
            clean_title TEXT,
            raw_title TEXT,
            hashtags TEXT,
            kind TEXT,
            duration_s REAL,
            path TEXT,
            description TEXT,
            tags TEXT,
            indexed_at INTEGER
        )
        """
    )
    cur.execute(
        """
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
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_segments_vid ON segments(video_id)")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS evie_records (
            seg_id INTEGER NOT NULL,
            field TEXT NOT NULL,
            modality TEXT NOT NULL,
            k INTEGER NOT NULL,
            avg_f16 BLOB NOT NULL,
            codes_i8 BLOB NOT NULL,
            cluster_spans_json TEXT,
            group_times_json TEXT,
            PRIMARY KEY (seg_id, field)
        )
        """
    )

    cur.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts_porter USING fts5(
            seg_id UNINDEXED,
            title,
            hashtags_chapter,
            transcript,
            ocr_props,
            summary_queries,
            tokenize='porter unicode61'
        )
        """
    )
    cur.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts_trigram USING fts5(
            seg_id UNINDEXED,
            title,
            hashtags_chapter,
            transcript,
            ocr_props,
            summary_queries,
            tokenize='trigram'
        )
        """
    )
    conn.commit()


def rebuild_omo_fts(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute("DELETE FROM segments_fts_porter")
    cur.execute("DELETE FROM segments_fts_trigram")
    rows = cur.execute(
        """
        SELECT s.seg_id, v.clean_title, v.hashtags, s.chapter, s.transcript,
               s.on_screen_text, s.visual_props, s.topic_summary, s.search_queries
        FROM segments s
        JOIN videos v ON v.video_id = s.video_id
        ORDER BY s.seg_id ASC
        """
    ).fetchall()
    fts_rows = []
    for seg_id, title, hashtags, chapter, tr, ocr, props, summ, sq in rows:
        hc = " ".join(x for x in [hashtags or "", chapter or ""] if x).strip()
        op = "\n".join(x for x in [ocr or "", props or ""] if x).strip()
        sq_txt = "\n".join(x for x in [summ or "", sq or ""] if x).strip()
        fts_rows.append((int(seg_id), title or "", hc, tr or "", op, sq_txt))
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
    Atomically stores video metadata and segments, invalidating old evie_records
    for updated segments and pruning orphaned trailing segments if count shrank.
    """
    cur = conn.cursor()
    now_ts = int(time.time())

    # Clear stale vectors for this video and prune any orphaned trailing segments
    cur.execute(
        "DELETE FROM evie_records WHERE seg_id IN (SELECT seg_id FROM segments WHERE video_id = ?)",
        (meta.video_id,),
    )
    cur.execute(
        "DELETE FROM segments WHERE video_id = ? AND seg_idx >= ?",
        (meta.video_id, len(segments)),
    )

    cur.execute(
        """
        INSERT OR REPLACE INTO videos
        (video_id, upload_date, clean_title, raw_title, hashtags, kind, duration_s, path, description, tags, indexed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            meta.video_id,
            meta.upload_date,
            meta.clean_title,
            meta.raw_title,
            " ".join(meta.hashtags),
            meta.kind,
            round(meta.duration_s, 2),
            str(meta.path),
            meta.description,
            ", ".join(meta.tags),
            now_ts,
        ),
    )

    seg_ids: list[int] = []
    for seg, vlm in zip(segments, vlm_analyses):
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
                seg.get("chapter") or "",
                seg.get("transcript") or "",
                json.dumps(seg.get("words") or [], ensure_ascii=False),
                json.dumps(kfs_compact, ensure_ascii=False),
                vlm.get("on_screen_text") or "",
                vlm.get("visual_props") or "",
                vlm.get("topic_summary") or "",
                sq_str,
            ),
        )
        row = cur.execute(
            "SELECT seg_id FROM segments WHERE video_id = ? AND seg_idx = ?",
            (meta.video_id, int(seg["seg_idx"])),
        ).fetchone()
        seg_ids.append(int(row[0]))
    conn.commit()
    return seg_ids


def copy_metadata_db(src_db: Path, dst_db: Path) -> None:
    """Clones videos + segments + FTS tables into dst_db (clearing stored vectors)."""
    if dst_db.exists():
        dst_db.unlink()
    src = sqlite3.connect(str(src_db), timeout=30.0)
    dst = sqlite3.connect(str(dst_db), timeout=30.0)
    try:
        src.backup(dst)
        dst.execute("DELETE FROM evie_records")
        dst.commit()
    finally:
        src.close()
        dst.close()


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


def _validate_packed_evie_item(item: dict) -> tuple[int, bytes, bytes]:
    k = int(item["k"])
    dim = int(item.get("dim", EVIE_DIM))
    avg_bytes = base64.b64decode(item["avg_f16_b64"])
    codes_bytes = base64.b64decode(item["codes_b64"])
    if not (1 <= k <= EVIE_MAX_K) or dim != EVIE_DIM:
        raise ValueError(f"Invalid OmniEVIE shape k={k}, dim={dim}")
    if len(codes_bytes) != k * EVIE_DIM or len(avg_bytes) != EVIE_DIM * 2:
        raise ValueError(f"Invalid OmniEVIE payload lengths codes={len(codes_bytes)}, avg={len(avg_bytes)}")
    return k, avg_bytes, codes_bytes


class OmniEVIEClient:
    """Thread-safe pooled HTTP client for OmniEVIE-4B FastAPI server on DGX Spark (:8092)."""

    def __init__(self, base_url: str = OMNIEVIE_URL):
        self.base_url = base_url.rstrip("/")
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
            json={"frames_b64": b64s, "frame_times": frame_times},
            timeout=(3.0, 180.0),
        )
        r.raise_for_status()
        return r.json()

    def encode_query(self, query_text: str) -> dict[str, dict]:
        r = self.sess.post(
            f"{self.base_url}/encode_query",
            json={"text": query_text, "targets": ["video", "text"]},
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
            cmask = np.frombuffer(base64.b64decode(item["content_mask_u8_b64"]), dtype=np.uint8).astype(bool)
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

def embed_pending_segments(db_path: Path, force: bool = False) -> dict:
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    client_evie = OmniEVIEClient()
    try:
        ensure_omo_schema(conn)
        cur = conn.cursor()

        vids = {r["video_id"]: dict(r) for r in cur.execute("SELECT * FROM videos").fetchall()}
        segs = [dict(r) for r in cur.execute("SELECT * FROM segments ORDER BY seg_id ASC").fetchall()]

        have_map: dict[int, set[str]] = {}
        if not force:
            for sid, fld in cur.execute("SELECT seg_id, field FROM evie_records").fetchall():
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
            have = have_map.get(sid, set())
            if not force and wanted.issubset(have):
                continue

            # 1. Perform all blocking HTTP calls OUTSIDE any SQLite write transaction
            try:
                clip_payload = None
                if kfs_valid and (force or "visual_clip" not in have):
                    f_bytes = [p.read_bytes() for p, _ in kfs_valid]
                    f_times = [t for _, t in kfs_valid]
                    clip_res = client_evie.encode_video_clip(f_bytes, f_times)
                    k_v, avg_v, codes_v = _validate_packed_evie_item(clip_res)
                    clip_payload = (
                        k_v,
                        avg_v,
                        codes_v,
                        json.dumps(clip_res["cluster_spans"]),
                        json.dumps(clip_res["group_times"]),
                    )

                missing_t = [f for f in tfields if force or f not in have]
                text_payloads: list[tuple[str, int, bytes, bytes]] = []
                if missing_t:
                    enc_items = client_evie.encode_texts([tfields[f] for f in missing_t])
                    for fname, item in zip(missing_t, enc_items):
                        k_t, avg_t, codes_t = _validate_packed_evie_item(item)
                        text_payloads.append((fname, k_t, avg_t, codes_t))
            except Exception as e:
                failed += 1
                print(f"  [omnievie] WARNING: failed segment seg_id={sid}: {e}", flush=True)
                continue

            # 2. Commit each segment immediately (<0.5 ms write lock in WAL mode)
            if force:
                cur.execute("DELETE FROM evie_records WHERE seg_id = ?", (sid,))
            if clip_payload is not None:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO evie_records
                    (seg_id, field, modality, k, avg_f16, codes_i8, cluster_spans_json, group_times_json)
                    VALUES (?, 'visual_clip', 'video', ?, ?, ?, ?, ?)
                    """,
                    (sid, *clip_payload),
                )
            for fname, k_t, avg_t, codes_t in text_payloads:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO evie_records
                    (seg_id, field, modality, k, avg_f16, codes_i8, cluster_spans_json, group_times_json)
                    VALUES (?, ?, 'text', ?, ?, ?, NULL, NULL)
                    """,
                    (sid, fname, k_t, avg_t, codes_t),
                )
            conn.commit()

            embedded += 1
            if embedded % 25 == 0:
                rate = embedded / max(0.1, time.time() - t0)
                print(f"  [omnievie] {embedded} segments embedded ({idx}/{len(segs)}, {rate:.2f} seg/s)...", flush=True)

        rebuild_omo_fts(conn)
        return {"model": "omnievie", "embedded": embedded, "failed": failed, "elapsed_s": round(time.time() - t0, 2)}
    finally:
        client_evie.close()
        conn.close()


# ---------------------------------------------------------------------------
# Timestamp Snapping (Spoken Word Window + OmniEVIE ST-HAC Cluster Localization)
# ---------------------------------------------------------------------------

def snap_spoken_timestamp(query_str: str, seg_meta: dict, lead_in_s: float = 2.0) -> Optional[float]:
    """Finds the earliest dense match of query words inside seg_meta['words'] and rewinds lead_in_s."""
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
                return tok[: -len(suf)]
        return tok

    q_stems = {qt: _stem_lite(qt) for qt in q_toks}

    def _word_matches(word_str: str) -> set[str]:
        tokens = UNICODE_WORD_RE.findall(str(word_str))
        if not tokens:
            return set()
        w_clean = fold_diacritics("".join(tokens)).lower()
        if len(w_clean) < 2:
            return set()
        w_stem = _stem_lite(w_clean)
        hits = set()
        for qt in q_toks:
            if qt == w_clean or q_stems[qt] == w_stem:
                hits.add(qt)
            elif len(qt) == 3 and w_clean == qt + "s":
                hits.add(qt)
            elif len(qt) >= 4 and len(w_clean) >= 4:
                shorter, longer = (qt, w_clean) if len(qt) <= len(w_clean) else (w_clean, qt)
                if longer.startswith(shorter) and (len(shorter) >= 5 or len(shorter) / len(longer) >= 0.75):
                    hits.add(qt)
        return hits

    best_score = 0.0
    best_time = None
    for i, w in enumerate(words):
        first_hits = _word_matches(w.get("word", ""))
        if not first_hits:
            continue
        t0 = float(w.get("start", 0.0))
        matched_q = set(first_hits)
        j = i + 1
        while j < len(words) and float(words[j].get("start", 0.0)) - t0 <= 6.5:
            matched_q |= _word_matches(words[j].get("word", ""))
            j += 1
        sc = float(len(matched_q))
        if sc > best_score:
            best_score = sc
            best_time = t0

    if best_time is not None and best_score >= 1.0:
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
        heat[g0 : g1 + 1] += c_val

    peak_g = int(np.argmax(heat))
    if not (float(heat[peak_g]) > 0.0):
        return None
    gt = group_times[peak_g]
    if not isinstance(gt, (list, tuple)) or len(gt) < 2:
        return None
    peak_t = 0.5 * (float(gt[0]) + float(gt[1]))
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
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self.evie_client = OmniEVIEClient()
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

        self.reload()

    def reload_if_changed(self) -> bool:
        sig = _db_file_signature(self.db_path)
        with self._lock:
            if sig == self._loaded_sig:
                return False
        self.reload()
        return True

    def reload(self) -> None:
        t0 = time.time()
        if not self.db_path.exists() or self.db_path.stat().st_size == 0:
            conn_init = sqlite3.connect(str(self.db_path), timeout=30.0)
            try:
                ensure_omo_schema(conn_init)
            finally:
                conn_init.close()

        sig_before = _db_file_signature(self.db_path)
        conn = sqlite3.connect(_sqlite_ro_uri(self.db_path), uri=True, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            cur.execute("BEGIN")
            videos = {}
            for r in cur.execute("SELECT * FROM videos").fetchall():
                vid = str(r["video_id"] or "")
                if VALID_YT_ID_RE.match(vid):
                    videos[vid] = dict(r)
            seg_rows = cur.execute("SELECT * FROM segments ORDER BY seg_id ASC").fetchall()
            erows = cur.execute(
                "SELECT seg_id, field, modality, k, codes_i8, cluster_spans_json, group_times_json "
                "FROM evie_records ORDER BY seg_id ASC"
            ).fetchall()
            conn.rollback()
        finally:
            conn.close()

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
            self._loaded_sig = sig_before

        print(
            f"[OmoHybridSearch] Loaded {len(seg_ids_list)} segments ({keep} OmniEVIE ST-HAC records) in {(time.time()-t0)*1000:.1f} ms",
            flush=True,
        )

    def _fts_scores(
        self,
        query_str: str,
        segments_snap: dict[int, dict],
        videos_snap: dict[str, dict],
        allowed_seg_ids: Optional[set[int]] = None,
        exclude_vlm: bool = False,
    ) -> tuple[dict[int, float], dict[int, float], list[str]]:
        raw_tokens = extract_query_tokens(query_str, max_tokens=24)
        sig_tokens = [t for t in raw_tokens if t.lower() not in STOPWORDS and len(t) >= 2]
        if not sig_tokens:
            sig_tokens = [t for t in raw_tokens if len(t) >= 2]

        cjk_runs = CJK_RUN_RE.findall(query_str)

        porter_scores: dict[int, float] = {}
        trigram_scores: dict[int, float] = {}
        unmatched_tokens: list[str] = []
        vlm_w1 = 0.0 if exclude_vlm else 3.0
        vlm_w2 = 0.0 if exclude_vlm else 2.4
        tri_w1 = 0.0 if exclude_vlm else 2.6
        tri_w2 = 0.0 if exclude_vlm else 2.0

        # Scale FTS fetch limit up when filtering to a small subset (e.g. Shorts) so long VODs don't starve it
        porter_limit = 500 if (allowed_seg_ids is not None and len(allowed_seg_ids) < len(segments_snap)) else 180
        trigram_limit = 400 if (allowed_seg_ids is not None and len(allowed_seg_ids) < len(segments_snap)) else 140

        def _fts_quote(tok: str) -> str:
            return '"' + tok.replace('"', '""') + '"'

        conn = sqlite3.connect(_sqlite_ro_uri(self.db_path), uri=True, timeout=15.0)
        cur = conn.cursor()
        try:
            cur.execute("BEGIN")
            if sig_tokens:
                quoted = [_fts_quote(t) for t in sig_tokens]
                if exclude_vlm:
                    or_expr = "{title hashtags_chapter transcript} : (" + " OR ".join(quoted) + ")"
                else:
                    or_expr = " OR ".join(quoted)
                cur.execute(
                    f"SELECT seg_id, -bm25(segments_fts_porter, 0.0, 4.2, 2.5, 2.6, {vlm_w1}, {vlm_w2}) AS sc "
                    f"FROM segments_fts_porter WHERE segments_fts_porter MATCH ? ORDER BY sc DESC LIMIT {porter_limit}",
                    (or_expr,),
                )
                for sid, sc in cur.fetchall():
                    sid = int(sid)
                    if allowed_seg_ids is None or sid in allowed_seg_ids:
                        porter_scores[sid] = float(sc)

                # Group original + folded forms so 'Blåhaj' isn't flagged OOV if 'blahaj' matched
                checked_roots: set[str] = set()
                for t in sig_tokens:
                    root = fold_diacritics(t).lower()
                    if len(root) >= 5 and root not in checked_roots:
                        checked_roots.add(root)
                        q_variants = {_fts_quote(t), _fts_quote(root)}
                        probe_expr = " OR ".join(sorted(q_variants))
                        if exclude_vlm:
                            probe_expr = f"{{title hashtags_chapter transcript}} : ({probe_expr})"
                        cnt = cur.execute(
                            "SELECT count(*) FROM segments_fts_porter WHERE segments_fts_porter MATCH ?",
                            (probe_expr,),
                        ).fetchone()[0]
                        if cnt == 0:
                            unmatched_tokens.append(root)

            unique_folded_roots = list(dict.fromkeys(fold_diacritics(t).lower() for t in sig_tokens if len(t) >= 4))
            tri_tokens = unmatched_tokens if unmatched_tokens else unique_folded_roots
            grams: list[str] = []
            if tri_tokens and (unmatched_tokens or len(unique_folded_roots) <= 4):
                for tl in tri_tokens:
                    if len(tl) == 3:
                        grams.append(_fts_quote(tl))
                    elif len(tl) > 3:
                        for i in range(len(tl) - 2):
                            grams.append(_fts_quote(tl[i : i + 3]))
            for run in cjk_runs:
                if len(run) >= 3:
                    for i in range(len(run) - 2):
                        grams.append(_fts_quote(run[i : i + 3]))

            if grams:
                unique_grams = list(dict.fromkeys(grams))[:64]
                if exclude_vlm:
                    tri_expr = "{title hashtags_chapter transcript} : (" + " OR ".join(unique_grams) + ")"
                else:
                    tri_expr = " OR ".join(unique_grams)
                cur.execute(
                    f"SELECT seg_id, -bm25(segments_fts_trigram, 0.0, 3.5, 2.0, 2.2, {tri_w1}, {tri_w2}) AS sc "
                    f"FROM segments_fts_trigram WHERE segments_fts_trigram MATCH ? ORDER BY sc DESC LIMIT {trigram_limit}",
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
                        ]
                        if not exclude_vlm:
                            parts.extend([
                                s_doc.get("on_screen_text", ""),
                                s_doc.get("visual_props", ""),
                                s_doc.get("topic_summary", ""),
                                s_doc.get("search_queries", ""),
                            ])
                        words = {
                            fold_diacritics(w).lower()
                            for w in UNICODE_WORD_RE.findall(" ".join(str(x or "") for x in parts))
                            if len(w) >= 4
                        }
                        bonus = 0.0
                        for ut in unmatched_tokens:
                            best_ratio = max(
                                (difflib.SequenceMatcher(None, ut, w).ratio() for w in words if abs(len(w) - len(ut)) <= 3),
                                default=0.0,
                            )
                            if best_ratio >= 0.80:
                                bonus += best_ratio * 22.0
                        if bonus > 0:
                            trigram_scores[dsid] = trigram_scores.get(dsid, 0.0) + bonus
            conn.rollback()
        except sqlite3.OperationalError as e:
            print(f"[OmoHybridSearch] FTS5 warning: {e}", flush=True)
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
        modality_filter: Optional[str] = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
        """Vectorized noise-floor MaxSim across immutable snapshot buffers."""
        max1 = np.full(num_segs, -1e9, dtype=np.float32)
        max2 = np.full(num_segs, -1e9, dtype=np.float32)
        best_raw_cos = np.zeros(num_segs, dtype=np.float32)
        best_field: dict[int, str] = {}

        n_rec = len(evie_fields)
        if n_rec == 0:
            return max1, best_raw_cos, best_field

        rec_allowed = valid_seg_mask[evie_seg_pos].copy()
        if modality_filter == "no_vlm":
            vlm_mask = np.array([f != "vlm_context" for f in evie_fields], dtype=bool)
            rec_allowed &= vlm_mask

        rec_scores = np.full(n_rec, -1e9, dtype=np.float32)
        rec_raw_cos = np.zeros(n_rec, dtype=np.float32)

        for is_v_flag, q_key in ((True, "video"), (False, "text")):
            if modality_filter == "visual_only" and not is_v_flag:
                continue
            if modality_filter == "text_only" and is_v_flag:
                continue
            idxs = np.where((evie_is_video == is_v_flag) & rec_allowed)[0]
            if idxs.size == 0:
                continue
            u = q_parsed[q_key]["vectors"]
            w = q_parsed[q_key]["weights"]
            w_sum = max(1e-6, float(np.sum(w)))

            raw_group = np.empty(idxs.size, dtype=np.float32)
            cos_group = np.empty(idxs.size, dtype=np.float32)
            chunk = 512
            for st in range(0, idxs.size, chunk):
                sub = idxs[st : st + chunk]
                c_f32 = evie_codes[sub].astype(np.float32) / EVIE_SCALE
                val_mask = evie_valid[sub]
                sim = np.einsum("lh,ckh->clk", u, c_f32)
                sim = np.where(val_mask[:, None, :], sim, -1e9)
                best = np.max(sim, axis=2)
                best = np.where(best > -1e8, best, 0.0)
                cos_group[st : st + chunk] = (best @ w) / w_sum
                boosted = best + NOISE_BETA * np.maximum(0.0, best - NOISE_THETA)
                raw_group[st : st + chunk] = (boosted @ w) / w_sum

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

        for sc, rcos, s_pos, fld in zip(
            rec_scores.tolist(), rec_raw_cos.tolist(), evie_seg_pos.tolist(), evie_fields
        ):
            if sc <= -1e8:
                continue
            if sc > max1[s_pos]:
                max2[s_pos] = max1[s_pos]
                max1[s_pos] = sc
                best_raw_cos[s_pos] = rcos
                best_field[s_pos] = fld
            elif sc > max2[s_pos]:
                max2[s_pos] = sc

        combined = np.where(max2 > -1e8, max1 + 0.14 * max2, max1)
        return combined, best_raw_cos, best_field

    def search(
        self,
        query_str: str,
        n: int = 5,
        allowed_kinds: Optional[set[str]] = None,
        use_fts: bool = True,
        modality_filter: Optional[str] = None,
        dedup_window_s: float = 45.0,
        max_per_video: int = 2,
        precomputed_query=None,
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
                q_parsed = precomputed_query if precomputed_query is not None else self.evie_client.encode_query(query_str)
            except Exception as e:
                if not use_fts or modality_filter == "visual_only":
                    raise
                print(f"[OmoHybridSearch] OmniEVIE unavailable ({e}); degrading to FTS5 lexical search", flush=True)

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
                modality_filter=modality_filter,
            )
            scored_pos = valid_pos[seg_scores[valid_pos] > -1e8]
            order = scored_pos[np.argsort(-seg_scores[scored_pos])]
            for rk, p in enumerate(order.tolist(), start=1):
                sid = int(seg_ids[p])
                dsc = float(seg_scores[p])
                sid_to_dense[sid] = dsc
                sid_to_similarity[sid] = float(seg_raw_cos[p])
                final_scores[sid] = (1.0 / (rrf_k + rk)) + 0.022 * dsc

        if use_fts and modality_filter != "visual_only":
            porter_sc, trigram_sc, unmatched_tokens = self._fts_scores(
                query_str,
                segments_snap=segments,
                videos_snap=videos,
                allowed_seg_ids=allowed_sids,
                exclude_vlm=(modality_filter == "no_vlm"),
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
                        if sid in final_scores or (lexical_only and sid in allowed_sids):
                            rel = (sc / max_p) ** 1.5
                            final_scores[sid] = final_scores.get(sid, 0.0) + (p_weight * p_gate * rel) / (rrf_k + rk)

            if trigram_sc:
                t_sorted = sorted(trigram_sc.items(), key=lambda x: -x[1])
                max_t = max(1e-6, t_sorted[0][1])
                t_gate = 1.0 if (lexical_only or unmatched_tokens) else min(1.0, max(0.0, (max_t - 9.0) / 20.0))
                t_weight = 1.10 if (lexical_only or unmatched_tokens) else 0.25
                if t_gate > 0.02:
                    for rk, (sid, sc) in enumerate(t_sorted[:80], start=1):
                        if sc <= 0:
                            continue
                        if sid in final_scores or (lexical_only and sid in allowed_sids):
                            rel = (sc / max_t) ** 1.5
                            final_scores[sid] = final_scores.get(sid, 0.0) + (t_weight * t_gate * rel) / (rrf_k + rk)

        if not final_scores:
            return []

        ranked_sids = sorted(final_scores.keys(), key=lambda s: (-final_scores[s], s))

        results: list[dict] = []
        picked_times_by_vid: dict[str, list[float]] = {}

        for sid in ranked_sids:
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
                    best_t = vis_t if vis_t is not None else (spoken_t if spoken_t is not None else float(seg["start_s"]))
                else:
                    best_t = spoken_t if spoken_t is not None else (vis_t if vis_t is not None else float(seg["start_s"]))

                max_safe_t = max(0.0, float(vmeta["duration_s"]) - 12.0)
                best_t = max(0.0, min(best_t, max_safe_t))
                url = f"https://youtu.be/{vid_id}?t={int(round(best_t))}" if best_t >= 2.0 else f"https://youtu.be/{vid_id}"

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
                "similarity": round(sid_to_similarity.get(sid, 0.0), 4),
                "dense_score": round(sid_to_dense.get(sid, 0.0), 4),
                "hybrid_score": round(final_scores[sid], 6),
            })
            if len(results) >= n:
                break

        return results
