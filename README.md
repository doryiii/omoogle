# `@omoimei` Semantic Video Search & `/omo` Discord Bot

Multimodal semantic search engine, continuous `yt-dlp` channel sync, and minimal-permission `/omo` Discord slash-command bot for [`@omoimei`](https://www.youtube.com/@omoimei) Shorts, Edited Videos, and Livestream VODs.

See **[`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md)** for the full 96-query multi-model & Shorts-only vs. Full-corpus evaluation report.

---

## Architecture Overview

1. **Media Ingestion ([`omo_media.py`](omo_media.py), [`ingest_videos.py`](ingest_videos.py)):**
   * **`crispasr` (`127.0.0.1:9080`)**: Transcribes audio in 600s chunks with `verbose_json` word-level timestamps (`0.01s` precision), cached in `.cache/asr/`.
   * **Single-Pass Keyframe Extraction + 64-bit `dHash` Deduplication**: Samples Shorts at `1.5 fps`, edited videos at `1.0 fps`, and multi-hour stream VODs via `-skip_frame nokey` (`~150x` realtime), keeping only visually novel cuts + heartbeat frames in `.cache/frames/`.
   * **Speech-Aligned Segmentation**: Keeps Shorts (`<=95s`) whole while slicing long videos and multi-hour VODs into ~36s clause-aligned windows (preserving cold-open intros and silent visual outros).
2. **De-Fluffed `Gemma-4-31B` Contact-Sheet Analysis ([`omo_vlm.py`](omo_vlm.py)):**
   * Sends one timestamp-badged 6-frame contact sheet + ASR snippet per novel segment to `dgx:8090` (`enable_thinking: false`), extracting structured JSON (`on_screen_text`, `visual_props` with zero VTuber avatar boilerplate, ASR-corrected `topic_summary`, and `search_queries`).
3. **Late-Interaction + Gated Hybrid Index ([`omo_index.py`](omo_index.py)):**
   * **`OmniEVIE-4B` (`dgx:8092`):** Encodes each segment's deduplicated keyframes natively as a `video` clip into `<=128 x 64D int8` ST-HAC clusters (preserving `cluster_spans` + `group_times` for zero-reencode timestamp localization) alongside ST-HAC `spoken` and `vlm_context` records, fused with score-gated SQLite `FTS5` (`porter` + `trigram` + Unicode diacritic folding + OOV fuzzy typo recovery).
   * **Timestamp Snapping**: Combines word-window spoken matching and ST-HAC visual heat peak localization (with a 2s lead-in and 12s outro guard) to return exact `https://youtu.be/ID?t=...` links.

---

## Quick Start

### 1. Ensure `OmniEVIE-4B` Server Is Running on `dgx`
Weights live in `dgx:~/models/omnievie-4b` and server code in `dgx:~/workspace/omnievie`:
```bash
ssh dgx 'curl -s http://127.0.0.1:8092/health || nohup ~/workspace/omnievie/start_omnievie.sh > ~/workspace/omnievie/server.log 2>&1 &'
```

### 2. Backfill / Daily Sync `@omoimei` Videos
[`sync_channel.py`](sync_channel.py) automatically seeds `vids/download_archive.txt` from all completed files on disk, checks `/shorts`, `/videos`, and `/streams` (skipping active/upcoming streams), writes `.info.json`, and incrementally indexes any new videos into `omo_search.db`:
```bash
# Index all already-downloaded completed videos on disk (safe while initial yt-dlp is still running)
python3 sync_channel.py --index-only

# Run one full incremental download + index cycle across /shorts, /videos, and /streams
python3 sync_channel.py

# Optional: backfill .info.json (author chapters, descriptions, tags) for existing videos
python3 sync_channel.py --backfill-info 50 --index-only
```

### 3. Test Search From CLI & Run `/omo` Discord Bot
[`omo_bot.py`](omo_bot.py) uses `discord.Intents.none()`, `AllowedMentions.none()`, and `permissions=0` (slash command `/omo` only, with `filter` choices `all` / `shorts` / `videos` / `streams`, returning 1 inline-embedded top hit + 3 `"See also:"` links — prints the exact zero-permission OAuth2 invite URL on startup) and runs a fixed **12-hour** background sync loop with automatic hot-reload:
```bash
# Preview formatted Discord /omo output from the terminal
python3 omo_bot.py --cli-query "cheap phones"
python3 omo_bot.py --cli-query "Linux Blåhaj"
python3 omo_bot.py --cli-query "thinkpad mod" --cli-filter videos

# Start the live Discord bot (reads OMO_DISCORD_TOKEN env var or --token-file)
OMO_DISCORD_TOKEN="your_bot_token_here" python3 omo_bot.py
# Or from a 0600 credential file (avoids env/cmdline exposure):
python3 omo_bot.py --token-file ~/.config/omo_bot_token
```
