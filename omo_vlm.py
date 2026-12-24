#!/usr/bin/env python3
"""VLM segment analyzer for on-screen OCR, visual props, and transcript cleanup."""

from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

import requests
from requests.adapters import HTTPAdapter

from channel_config import (
    VLM_CHANNEL_DESCRIPTION,
    VLM_ON_SCREEN_TEXT_INSTRUCTION,
    VLM_SEARCH_QUERIES_INSTRUCTION,
    VLM_TOPIC_SUMMARY_INSTRUCTION,
    VLM_VISUAL_PROPS_INSTRUCTION,
)
from omo_media import (
    CACHE_ROOT,
    VideoMeta,
    atomic_write_text,
    build_contact_sheet_jpeg,
    format_hhmmss,
    normalize_http_endpoint,
)

log = logging.getLogger("omo_vlm")

EXPECTED_VLM_KEYS = frozenset({
    "on_screen_text",
    "visual_props",
    "topic_summary",
    "search_queries",
})

SEGMENT_VLM_SYSTEM_PROMPT = (
    f"You are indexing video segments from {VLM_CHANNEL_DESCRIPTION} for semantic search.\n"
    "You receive a timestamped keyframe contact sheet and the rough ASR audio transcript for "
    "one segment.\n"
    "Return ONLY a valid JSON object with these exact 4 keys:\n"
    "{\n"
    f'  "on_screen_text": {json.dumps(VLM_ON_SCREEN_TEXT_INSTRUCTION)},\n'
    f'  "visual_props": {json.dumps(VLM_VISUAL_PROPS_INSTRUCTION)},\n'
    f'  "topic_summary": {json.dumps(VLM_TOPIC_SUMMARY_INSTRUCTION)},\n'
    f'  "search_queries": [{json.dumps(VLM_SEARCH_QUERIES_INSTRUCTION)}]\n'
    "}")


def _extract_content_text(raw: Any) -> str:
  if isinstance(raw, list):
    parts = []
    for item in raw:
      if isinstance(item, dict):
        if item.get("text"):
          parts.append(str(item["text"]))
      elif item is not None:
        parts.append(str(item))
    return "\n".join(parts)
  return str(raw or "")


def _parse_json_obj(raw: Any) -> dict:
  """Extracts the best-matching VLM schema JSON dict, ignoring `<think>` blocks and stray dicts."""
  text = re.sub(r"<think>.*?</think>", "", _extract_content_text(raw), flags=re.DOTALL).strip()
  if text.startswith("```"):
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

  decoder = json.JSONDecoder()
  best_obj: Optional[dict] = None
  best_overlap = 0
  for m in re.finditer(r"\{", text):
    try:
      obj, _ = decoder.raw_decode(text[m.start():])
    except json.JSONDecodeError:
      continue
    if not isinstance(obj, dict):
      continue
    overlap = len(EXPECTED_VLM_KEYS.intersection(obj.keys()))
    if overlap > 0 and overlap >= best_overlap:
      best_obj = obj
      best_overlap = overlap

  if best_obj is not None:
    return best_obj
  raise ValueError("No valid VLM schema JSON object found in response")


def should_analyze_segment_with_vlm(meta: VideoMeta, seg: dict) -> bool:
  if meta.kind in ("short", "video"):
    return True
  word_count = len((seg.get("transcript") or "").split())
  novelty = int(seg.get("visual_novelty", 0))
  if seg["seg_idx"] == 0:
    return True
  if novelty >= 12 or word_count >= 18:
    return True
  return False


def analyze_segment_vlm(
    meta: VideoMeta,
    seg: dict,
    *,
    vlm_url: str,
    vlm_model: str,
    cache_root: Path = CACHE_ROOT / "vlm",
    force: bool = False,
    session: Optional[requests.Session] = None,
    retry_delay_s: float = 1.5,
) -> dict:
  api_url = normalize_http_endpoint(vlm_url, "--vlm-url", "/v1/chat/completions")
  model_name = (vlm_model or "").strip()
  if not model_name:
    raise ValueError("--vlm-model must not be empty")
  vid_cache = cache_root / meta.video_id
  vid_cache.mkdir(parents=True, exist_ok=True)
  seg_key = f"seg_{int(seg['seg_idx']):04d}_{int(round(seg['start_s']))}.json"
  cache_file = vid_cache / seg_key

  if not force and cache_file.exists():
    try:
      cached = json.loads(cache_file.read_text(encoding="utf-8"))
      if (isinstance(cached, dict) and "error" not in cached and
          (cached.get("skipped") is True or EXPECTED_VLM_KEYS.issubset(cached.keys()))):
        return cached
    except Exception:
      pass

  if not should_analyze_segment_with_vlm(meta, seg):
    empty_res = {
        "on_screen_text": "",
        "visual_props": "",
        "topic_summary": "",
        "search_queries": [],
        "skipped": True,
    }
    atomic_write_text(cache_file, json.dumps(empty_res))
    return empty_res

  last_err = None
  include_template_kwargs = True

  @contextlib.contextmanager
  def _http_session():
    if session is not None:
      yield session
      return
    with requests.Session() as local_sess:
      local_sess.trust_env = False
      yield local_sess

  sheet_bytes = build_contact_sheet_jpeg(seg.get("keyframes") or [], max_panels=6)
  b64 = base64.b64encode(sheet_bytes).decode("ascii")
  span_str = f"{format_hhmmss(seg['start_s'])} - {format_hhmmss(seg['end_s'])}"
  user_lines = [
      f"Video Title: {meta.clean_title}",
      f"Video Type: {meta.kind} ({span_str})",
  ]
  if meta.hashtags:
    user_lines.append(f"Hashtags: {' '.join('#' + h for h in meta.hashtags)}")
  if seg.get("chapter"):
    user_lines.append(f"Chapter: {seg['chapter']}")
  tr = (seg.get("transcript") or "").strip()
  user_lines.append(f"ASR Transcript: {tr if tr else '(no speech / music or gameplay only)'}")

  with _http_session() as http:
    for attempt in range(2):
      if attempt > 0 and retry_delay_s > 0.0:
        time.sleep(retry_delay_s)
      try:
        payload: dict[str, Any] = {
            "model":
                model_name,
            "temperature":
                0.15 if attempt == 0 else 0.3,
            "max_tokens":
                500 if attempt == 0 else 720,
            "messages": [
                {
                    "role": "system",
                    "content": SEGMENT_VLM_SYSTEM_PROMPT
                },
                {
                    "role":
                        "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": "\n".join(user_lines)
                        },
                    ],
                },
            ],
        }
        if include_template_kwargs:
          payload["chat_template_kwargs"] = {"enable_thinking": False}

        r = http.post(api_url, json=payload, timeout=(5.0, 90.0))
        if r.status_code == 400 and include_template_kwargs:
          include_template_kwargs = False
        r.raise_for_status()
        content = r.json()["choices"][0]["message"].get("content") or ""
        obj = _parse_json_obj(content)
        sq = obj.get("search_queries") or []
        if isinstance(sq, str):
          sq = [s.strip() for s in sq.split(";") if s.strip()]
        result = {
            "on_screen_text":
                str(obj.get("on_screen_text") or "").strip(),
            "visual_props":
                str(obj.get("visual_props") or "").strip(),
            "topic_summary":
                str(obj.get("topic_summary") or "").strip(),
            "search_queries": [str(x).strip() for x in sq if str(x).strip()] if isinstance(
                sq, list) else [],
            "skipped":
                False,
        }
        atomic_write_text(cache_file, json.dumps(result, ensure_ascii=False, indent=2))
        return result
      except Exception as e:
        last_err = e

  log.warning("VLM failed for %s seg %s: %s", meta.video_id, seg["seg_idx"], last_err)
  return {
      "on_screen_text": "",
      "visual_props": "",
      "topic_summary": "",
      "search_queries": [],
      "error": str(last_err),
  }


def analyze_video_segments_parallel(
    meta: VideoMeta,
    segments: list[dict],
    *,
    vlm_url: str,
    vlm_model: str,
    max_workers: int = 3,
    force: bool = False,
) -> list[dict]:
  results: list[dict] = [{}] * len(segments)
  with requests.Session() as sess:
    sess.trust_env = False
    adapter = HTTPAdapter(pool_connections=2, pool_maxsize=max(4, max_workers + 1))
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    try:
      fut_to_idx = {
          pool.submit(
              analyze_segment_vlm,
              meta,
              seg,
              vlm_url=vlm_url,
              vlm_model=vlm_model,
              force=force,
              session=sess,
          ):
              i for i, seg in enumerate(segments)
      }
      for fut in concurrent.futures.as_completed(fut_to_idx):
        idx = fut_to_idx[fut]
        results[idx] = fut.result()
    finally:
      pool.shutdown(wait=True, cancel_futures=True)
  return results
