#!/usr/bin/env python3
"""Channel-specific configuration — edit this file to adapt the bot to another YouTube channel."""

from __future__ import annotations

import re
import urllib.parse
from collections.abc import Iterable

# YouTube channel identity
CHANNEL_NAME = "@omoimei"
CHANNEL_URL = "https://www.youtube.com/@omoimei"

# Discord slash command & runtime file defaults
SLASH_COMMAND_NAME = "omo"
SLASH_COMMAND_DESCRIPTION = f"Search {CHANNEL_NAME} videos"
DISCORD_TOKEN_ENV = "OMO_DISCORD_TOKEN"
DEFAULT_DB_FILENAME = "omo_search.db"
SYNC_LOCK_FILENAME = ".omo_sync.lock"

# Channel/creator terms ignored as lexical FTS5 stopwords (lowercase)
CHANNEL_STOPWORDS = frozenset({
    "omo",
    "omoimei",
    "vtuber",
})

# Fallback heuristics for classifying stream VODs uploaded directly to /videos
STREAM_DURATION_THRESHOLD_S = 2700.0
STREAM_KEYWORD_MIN_DURATION_S = 1800.0
STREAM_TITLE_KEYWORDS = (
    "!discord",
    "breakfast and tech with omo",
    "first time pokemon",
    "runthrough",
)

# Domain instructions & examples injected into the VLM segment-analysis prompt
VLM_CHANNEL_DESCRIPTION = 'the tech & gaming VTuber YouTube channel "omoimei"'

VLM_ON_SCREEN_TEXT_INSTRUCTION = (
    "Exact notable text visible on screen: captions, terminal commands, distro/OS UIs, "
    "laptop/phone model names, spec sheets, prices, memes, or game UI/dialogue/Pokemon names. "
    "Omit generic stream overlay chrome like '!discord' or chat usernames unless central.")

VLM_VISUAL_PROPS_INSTRUCTION = (
    "1-2 concise sentences naming ONLY distinctive searchable objects, hardware (e.g. ThinkPad "
    "TrackPoint, PCB, battery, Sony Xperia, MacBook), plushies/memes (e.g. Blahaj shark plush, "
    "pizza, Milo tin), software/websites, or specific game scenes. NEVER describe the VTuber "
    "anime avatar's hair/eyes/outfit or generic room backdrop.")

VLM_TOPIC_SUMMARY_INSTRUCTION = (
    "1-2 crisp sentences summarizing what is being discussed or demonstrated, correcting any "
    "ASR phonetic typos of tech/brand/Pokemon terms (e.g. ThinkPad T480/T440p/X220/P52, Let's "
    "Note, Arch Linux, Libreboot, Blahaj, Gardevoir).")

VLM_SEARCH_QUERIES_INSTRUCTION = (
    "5 to 7 short, natural search phrases (2-5 words each) a viewer would type to find this "
    "exact clip or moment. Do NOT include 'omoimei' or 'vtuber'.")

_CHANNEL_TAB_SUFFIXES = frozenset({
    "videos",
    "shorts",
    "streams",
    "featured",
    "playlists",
    "community",
    "releases",
    "podcasts",
})
_SLASH_NAME_RE = re.compile(r"^[a-z0-9_-]{1,32}\Z")


def normalize_channel_url(raw_url: str) -> str:
  """Strips query params and tab suffixes (/videos, /shorts, /streams) from a channel URL."""
  val = (raw_url or "").strip()
  parts = urllib.parse.urlsplit(val)
  if parts.scheme not in ("http", "https") or not parts.hostname:
    raise ValueError(f"CHANNEL_URL must be an http(s) URL (got {raw_url!r})")
  segs = [s for s in parts.path.split("/") if s]
  if len(segs) >= 2 and segs[-1].lower() in _CHANNEL_TAB_SUFFIXES:
    segs = segs[:-1]
  if not segs:
    raise ValueError(f"CHANNEL_URL must include a channel path (got {raw_url!r})")
  return f"{parts.scheme}://{parts.netloc}/{'/'.join(segs)}"


def validate_channel_config(
    *,
    channel_url: str = CHANNEL_URL,
    slash_name: str = SLASH_COMMAND_NAME,
    slash_description: str = SLASH_COMMAND_DESCRIPTION,
    stopwords: Iterable[str] = CHANNEL_STOPWORDS,
    stream_keywords: Iterable[str] = STREAM_TITLE_KEYWORDS,
) -> None:
  normalize_channel_url(channel_url)
  if not _SLASH_NAME_RE.match(slash_name or ""):
    raise ValueError(
        f"SLASH_COMMAND_NAME must be 1-32 lowercase [a-z0-9_-] chars (got {slash_name!r})")
  desc = (slash_description or "").strip()
  if not (1 <= len(desc) <= 100):
    raise ValueError(f"SLASH_COMMAND_DESCRIPTION must be 1-100 chars (got len={len(desc)})")
  for field_name, items in (
      ("CHANNEL_STOPWORDS", stopwords),
      ("STREAM_TITLE_KEYWORDS", stream_keywords),
  ):
    if isinstance(items, (str, bytes)) or not isinstance(items, Iterable):
      raise TypeError(
          f"{field_name} must be a set/tuple/list of strings, not {type(items).__name__}")
    for entry in items:
      if not isinstance(entry, str) or not entry.strip():
        raise ValueError(f"{field_name} entries must be non-empty strings (got {entry!r})")


validate_channel_config()
