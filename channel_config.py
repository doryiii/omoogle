#!/usr/bin/env python3
"""Channel-specific configuration — edit this file to adapt the bot to another YouTube channel."""

from __future__ import annotations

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
