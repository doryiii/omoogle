#!/usr/bin/env python3
"""
De-fluffed Gemma-4-31B segment analyzer (DGX Spark :8090).
Extracts on-screen OCR, distinctive visual props (banning VTuber avatar boilerplate),
ASR-corrected topic summary, and natural search queries from a segment contact sheet + ASR.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import re
from pathlib import Path
from typing import Optional

import requests
from requests.adapters import HTTPAdapter

from omo_media import CACHE_ROOT, VideoMeta, atomic_write_text, build_contact_sheet_jpeg, format_hhmmss

GEMMA4_API_URL = os.environ.get("GEMMA4_API_URL", "http://192.168.1.213:8090/v1/chat/completions")
GEMMA4_MODEL = os.environ.get("GEMMA4_MODEL", "gemma-4")

SEGMENT_VLM_SYSTEM_PROMPT = """You are indexing video segments from the tech & gaming VTuber YouTube channel "omoimei" for semantic search.
You receive a timestamped keyframe contact sheet and the rough ASR audio transcript for one segment.
Return ONLY a valid JSON object with these exact 4 keys:
{
  "on_screen_text": "Exact notable text visible on screen: captions, terminal commands, distro/OS UIs, laptop/phone model names, spec sheets, prices, memes, or game UI/dialogue/Pokemon names. Omit generic stream overlay chrome like '!discord' or chat usernames unless central.",
  "visual_props": "1-2 concise sentences naming ONLY distinctive searchable objects, hardware (e.g. ThinkPad TrackPoint, PCB, battery, Sony Xperia, MacBook), plushies/memes (e.g. Blahaj shark plush, pizza, Milo tin), software/websites, or specific game scenes. NEVER describe the VTuber anime avatar's hair/eyes/outfit or generic room backdrop.",
  "topic_summary": "1-2 crisp sentences summarizing what is being discussed or demonstrated, correcting any ASR phonetic typos of tech/brand/Pokemon terms (e.g. ThinkPad T480/T440p/X220/P52, Let's Note, Arch Linux, Libreboot, Blahaj, Gardevoir).",
  "search_queries": ["5 to 7 short, natural search phrases (2-5 words each) a viewer would type to find this exact clip or moment. Do NOT include 'omoimei' or 'vtuber'."]
}"""


def _parse_json_obj(raw: str) -> dict:
    # Strip any <think>...</think> blocks or markdown fences before scanning for a JSON dict
    text = re.sub(r"<think>.*?</think>", "", str(raw or ""), flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start() :])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("No valid JSON object found in VLM response")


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
    cache_root: Path = CACHE_ROOT / "vlm",
    api_url: str = GEMMA4_API_URL,
    force: bool = False,
    session: Optional[requests.Session] = None,
) -> dict:
    vid_cache = cache_root / meta.video_id
    vid_cache.mkdir(parents=True, exist_ok=True)
    seg_key = f"seg_{int(seg['seg_idx']):04d}_{int(round(seg['start_s']))}.json"
    cache_file = vid_cache / seg_key

    if not force and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and "error" not in cached:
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
    http = session or requests

    for attempt in range(2):
        try:
            sheet_bytes = build_contact_sheet_jpeg(seg.get("keyframes") or [], max_panels=6)
            b64 = base64.b64encode(sheet_bytes).decode("ascii")

            user_lines = [
                f"Video Title: {meta.clean_title}",
                f"Video Type: {meta.kind} ({format_hhmmss(seg['start_s'])} - {format_hhmmss(seg['end_s'])})",
            ]
            if meta.hashtags:
                user_lines.append(f"Hashtags: {' '.join('#' + h for h in meta.hashtags)}")
            if seg.get("chapter"):
                user_lines.append(f"Chapter: {seg['chapter']}")
            tr = (seg.get("transcript") or "").strip()
            user_lines.append(f"ASR Transcript: {tr if tr else '(no speech / music or gameplay only)'}")

            payload = {
                "model": GEMMA4_MODEL,
                "temperature": 0.15 if attempt == 0 else 0.3,
                "max_tokens": 500 if attempt == 0 else 720,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "system", "content": SEGMENT_VLM_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {"type": "text", "text": "\n".join(user_lines)},
                        ],
                    },
                ],
            }

            r = http.post(api_url, json=payload, timeout=(5.0, 90.0))
            r.raise_for_status()
            content = r.json()["choices"][0]["message"].get("content") or ""
            obj = _parse_json_obj(content)
            sq = obj.get("search_queries") or []
            if isinstance(sq, str):
                sq = [s.strip() for s in sq.split(";") if s.strip()]
            result = {
                "on_screen_text": str(obj.get("on_screen_text") or "").strip(),
                "visual_props": str(obj.get("visual_props") or "").strip(),
                "topic_summary": str(obj.get("topic_summary") or "").strip(),
                "search_queries": [str(x).strip() for x in sq if str(x).strip()] if isinstance(sq, list) else [],
                "skipped": False,
            }
            atomic_write_text(cache_file, json.dumps(result, ensure_ascii=False, indent=2))
            return result
        except Exception as e:
            last_err = e

    print(f"[omo-vlm] WARNING: VLM failed for {meta.video_id} seg {seg['seg_idx']}: {last_err}", flush=True)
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
    max_workers: int = 3,
    force: bool = False,
) -> list[dict]:
    results: list[dict] = [{}] * len(segments)
    with requests.Session() as sess:
        adapter = HTTPAdapter(pool_connections=2, pool_maxsize=max(4, max_workers + 1))
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_to_idx = {
                pool.submit(analyze_segment_vlm, meta, seg, force=force, session=sess): i
                for i, seg in enumerate(segments)
            }
            for fut in concurrent.futures.as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                results[idx] = fut.result()
    return results
