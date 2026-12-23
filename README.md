# Omoogle omo search

Multimodal semantic [`@omoimei`](https://www.youtube.com/@omoimei) video search

## How it works

This is a Discord bot responding to `/omo` slash-command, querying youtube every 12h for new videos to index.

### Indexing pipeline

1. Audio is passed through `crispasr` for transcription in 600s chunks with word-level timestamps.
1. Videos are sampled into key frames (normal videos 1fps, shorts 1.5fps, and stream VODs via `-skip_frame nokey`) keeping only visually novel cuts + heartbeat frames with `ffmpeg`.
1. Videos are then sliced into ~36s clause-aligned windows (except shorts which are kept whole).
1. For every segment, a timestamped 6-frame collage along with the transcription is fed to a VLM (e.g. `Gemma 4 31B`) for analysis to extracting on-screen text and visual props, and to correct transcription inaccuracies.
1. Video segments samples, transcripts, and vlm-analyses are finally fed into `OmniEVIE-4B` which returns a video, transcript, and analysis vector centroid sets, fused with score-gated SQLite `FTS5` (for fuzzy typo recovery).

### Searching

The search query is fed into `OmniEVIE-4B` which gives a set of vectors, one per input word token (+ special prefixes used for video vs word querying). This is dot-product'd with all the vector centroids from the indexes above, MaxSim'd to get the highest cosine similarity. This is then corroborated by *0.14* of the second best record for the same segment (remember there are 3 records per video segment: the video visual, transcription, and vlm analysis) for the final score.

## How to use

### Required services

For both [`sync_channel.py`](sync_channel.py) and [`omo_bot.py`](omo_bot.py):

* `OmniEVIE-4B` retrieval server, from https://github.com/doryiii/OmniEVIE-server, passed in via `--omnievie-url`
* `crispasr` / OpenAI-compatible audio transcription URL supporting `verbose_json` word timestamps via `--crispasr-url`
* OpenAI-compatible, vision-capable LLM endpoint for analysis via `--vlm-url` and `--vlm-model`

Additionally, `yt-dlp` and `ffmpeg` should be installed.

### Backfill/manual syncing videos

```bash
python3 sync_channel.py \
  --omnievie-url http://localhost:8092 \
  --crispasr-url http://localhost:9080 \
  --vlm-url http://localhost:8090 \
  --vlm-model gemma-4
```

### Test from CLI

```bash
python3 omo_bot.py --omnievie-url http://localhost:8092 --cli-query "cheap phones"
python3 omo_bot.py --omnievie-url http://localhost:8092 --cli-query "blåhaj"
python3 omo_bot.py --omnievie-url http://localhost:8092 --cli-query "thinkpad mod" --cli-filter videos
```

### Running the bot

```bash
OMO_DISCORD_TOKEN=<bot token> python3 omo_bot.py \
  --omnievie-url http://localhost:8092 \
  --crispasr-url http://localhost:9080 \
  --vlm-url http://localhost:8090 --vlm-model gemma-4
```

