#!/usr/bin/env python3
"""
Unit & security regression tests for omoimei media parsing, segmentation,
timestamp localization, Unicode/diacritic FTS5 handling, frame path confinement,
and minimal-permission /omo Discord bot formatting.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import discord
import numpy as np
from PIL import Image

from channel_config import SLASH_COMMAND_NAME, normalize_channel_url, validate_channel_config
from omo_bot import (
    MAX_RESULTS_COUNT,
    OmoSearchBot,
    SAFE_YT_URL_RE,
    SCOPE_TO_KINDS,
    SYNC_INTERVAL_HOURS,
    _safe_code_span_text,
    _safe_inline_text,
    build_bot,
    format_discord_search_reply,
    format_query_log_line,
)
from omo_index import (
    OmoHybridSearchEngine,
    build_stopwords,
    ensure_omo_schema,
    extract_query_tokens,
    is_video_fully_indexed,
    localize_evie_clip_timestamp,
    rebuild_omo_fts,
    snap_spoken_timestamp,
    upsert_video_and_segments,
)
from omo_media import (
    FILENAME_RE,
    PTS_TIME_RE,
    ServiceConfig,
    VALID_YT_ID_RE,
    VideoMeta,
    _parse_showinfo_pts,
    build_video_segments,
    compute_dhash64,
    classify_video_kind,
    extract_deduped_keyframes,
    format_hhmmss,
    hamming64,
    normalize_title,
    probe_duration,
    resolve_safe_frame_path,
    transcribe_video,
    VIDS_ROOT,
)
from omo_vlm import (
    _parse_json_obj,
    analyze_segment_vlm,
    should_analyze_segment_with_vlm,
)
from sync_channel import (
    YTDLP_FILENAME_TEMPLATE,
    _remove_video_media_files,
    _run_cancellable_subprocess,
    download_new_channel_videos,
    index_unindexed_videos,
    seed_download_archive,
)


class TestOmoMediaAndBot(unittest.TestCase):

  def test_normalize_title_and_hashtags(self):
    raw = "How To Clean Your Thinkpad! (and make pizza？) #thinkpad #tech #vtuber"
    clean, tags = normalize_title(raw)
    self.assertEqual(clean, "How To Clean Your Thinkpad! (and make pizza?)")
    self.assertEqual(tags, ["thinkpad", "tech", "vtuber"])

  def test_pts_time_regex_handles_negative_and_scientific(self):
    stderr = "pts_time:-0.023 pos:10\npts_time:1.25e-04\npts_time:142.85"
    matches = [float(x) for x in PTS_TIME_RE.findall(stderr)]
    self.assertEqual(len(matches), 3)
    self.assertAlmostEqual(matches[0], -0.023)
    self.assertAlmostEqual(matches[1], 1.25e-4)
    self.assertAlmostEqual(matches[2], 142.85)

    # NOPTS on frame n=1 must not shift frame n=2 onto index 1
    showinfo_log = ("[Parsed_showinfo_1 @ 0x1] n:   0 pts:      0 pts_time:0\n"
                    "[Parsed_showinfo_1 @ 0x1] n:   1 pts:  NOPTS pts_time:NOPTS\n"
                    "[Parsed_showinfo_1 @ 0x1] n:   2 pts:   3600 pts_time:3.6\n")
    pts_map = _parse_showinfo_pts(showinfo_log)
    self.assertEqual(pts_map, {0: 0.0, 2: 3.6})

  def test_extract_deduped_keyframes_stream_fps_mode_vfr(self):
    with tempfile.TemporaryDirectory() as tmp:
      tpath = Path(tmp)
      vid_p = tpath / "stream [vtPOAjYtm0w].mp4"
      subprocess.run(
          [
              "ffmpeg",
              "-v",
              "error",
              "-f",
              "lavfi",
              "-i",
              "testsrc=duration=4.2:size=128x96:rate=10",
              "-g",
              "36",
              "-sc_threshold",
              "0",
              "-pix_fmt",
              "yuv420p",
              str(vid_p),
          ],
          check=True,
      )
      meta = VideoMeta(
          video_id="vtPOAjYtm0w",
          path=vid_p,
          upload_date="2026-08-08",
          raw_title="Stream Test",
          clean_title="Stream Test",
          hashtags=[],
          kind="stream",
          duration_s=4.2,
      )
      kfs = extract_deduped_keyframes(meta, frames_root=tpath / "frames")
      self.assertGreaterEqual(len(kfs), 1)
      # Fast -skip_frame nokey + -fps_mode vfr captures keyframe n=0 at t=0.0
      # (whereas the broken -vsync vfr fallback produced t=2.0 via (0 + 0.5) / 0.25)
      self.assertAlmostEqual(kfs[0]["t"], 0.0, places=1)

  def test_probe_duration_file_protocol_on_special_filenames(self):
    with tempfile.TemporaryDirectory() as tmp:
      sample = Path(tmp) / "-dash:colon #hashtag [vtPOAjYtm0w].wav"
      with wave.open(str(sample), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * 12000)  # 1.5s
      dur = probe_duration(sample)
      self.assertAlmostEqual(dur, 1.5, places=1)

  def test_resolve_safe_frame_path_blocks_traversal_and_non_jpeg(self):
    with tempfile.TemporaryDirectory() as tmp:
      froot = Path(tmp) / "frames"
      vdir = froot / "vtPOAjYtm0w"
      vdir.mkdir(parents=True)
      good_jpg = vdir / "kf_00000_000000.jpg"
      Image.new("RGB", (32, 32), (10, 20, 30)).save(good_jpg, format="JPEG")

      outside_jpg = Path(tmp) / "secret.jpg"
      outside_jpg.write_bytes(b"secret")
      bad_txt = vdir / "secret.txt"
      bad_txt.write_text("nope")
      sym_jpg = vdir / "link.jpg"
      sym_jpg.symlink_to(outside_jpg)

      self.assertEqual(resolve_safe_frame_path(good_jpg, frames_root=froot), good_jpg.resolve())
      self.assertIsNone(resolve_safe_frame_path(outside_jpg, frames_root=froot))
      self.assertIsNone(resolve_safe_frame_path(vdir / "../secret.jpg", frames_root=froot))
      self.assertIsNone(resolve_safe_frame_path(bad_txt, frames_root=froot))
      self.assertIsNone(resolve_safe_frame_path(sym_jpg, frames_root=froot))
      self.assertIsNone(resolve_safe_frame_path(vdir, frames_root=froot))

  def test_dhash_similarity_and_difference(self):
    arr1 = np.tile(np.linspace(0, 255, 128, dtype=np.uint8), (128, 1))
    arr2 = np.fliplr(arr1)
    h1 = compute_dhash64(Image.fromarray(arr1))
    h1_copy = compute_dhash64(Image.fromarray(arr1))
    h2 = compute_dhash64(Image.fromarray(arr2))
    self.assertEqual(hamming64(h1, h1_copy), 0)
    self.assertGreaterEqual(hamming64(h1, h2), 48)

  def test_build_video_segments_short_vs_long(self):
    short_meta = VideoMeta(
        video_id="vtPOAjYtm0w",
        path=Path("/tmp/fake.webm"),
        upload_date="2025-05-22",
        raw_title="Small Phone",
        clean_title="Small Phone",
        hashtags=["xperia"],
        kind="short",
        duration_s=38.5,
    )
    asr_short = {
        "text":
            "Look at the Sony Xperia XZ2 Compact.",
        "words": [
            {
                "word": "Sony",
                "start": 10.0,
                "end": 10.4
            },
            {
                "word": "Xperia",
                "start": 10.4,
                "end": 10.9
            },
        ],
    }
    segs_s = build_video_segments(short_meta, asr_short, [{
        "t": 5.0,
        "file": "a.jpg",
        "novelty": 64
    }])
    self.assertEqual(len(segs_s), 1)
    self.assertEqual(segs_s[0]["start_s"], 0.0)

    long_meta = VideoMeta(
        video_id="WRviGXwe65I",
        path=Path("/tmp/long.mkv"),
        upload_date="2026-08-08",
        raw_title="Clean Thinkpad",
        clean_title="Clean Thinkpad",
        hashtags=[],
        kind="video",
        duration_s=180.0,
    )
    words = [
        {
            "word": "First",
            "start": 32.0,
            "end": 32.5
        },
        {
            "word": "clean",
            "start": 32.6,
            "end": 33.0
        },
        {
            "word": "keyboard.",
            "start": 33.1,
            "end": 33.8
        },
        {
            "word": "Later",
            "start": 95.0,
            "end": 95.5
        },
        {
            "word": "install",
            "start": 95.6,
            "end": 96.0
        },
        {
            "word": "Linux.",
            "start": 96.1,
            "end": 96.8
        },
    ]
    kfs = [
        {
            "t": 5.0,
            "file": "k0.jpg",
            "novelty": 64
        },
        {
            "t": 33.0,
            "file": "k1.jpg",
            "novelty": 20
        },
        {
            "t": 96.0,
            "file": "k2.jpg",
            "novelty": 25
        },
    ]
    segs_l = build_video_segments(long_meta, {"text": "...", "words": words}, kfs)
    self.assertGreaterEqual(len(segs_l), 3)
    self.assertEqual(segs_l[0]["start_s"], 0.0)
    self.assertEqual(segs_l[0]["transcript"], "")

    # Silent stream with 0 speech words and 0 keyframes still emits >= 1 fallback segment
    silent_stream = VideoMeta(
        video_id="aiVM3Q8tgxE",
        path=Path("/tmp/silent.mkv"),
        upload_date="2025-12-10",
        raw_title="Silent Stream",
        clean_title="Silent Stream",
        hashtags=[],
        kind="stream",
        duration_s=180.0,
    )
    segs_silent = build_video_segments(silent_stream, {"text": "", "words": []}, [])
    self.assertGreaterEqual(len(segs_silent), 1)

  def test_snap_spoken_timestamp_diacritics_and_no_prefix_collisions(self):
    seg = {
        "start_s":
            100.0,
        "end_s":
            145.0,
        "words": [
            {
                "word": "One",
                "start": 102.0,
                "end": 102.3
            },
            {
                "word": "thing",
                "start": 102.4,
                "end": 102.8
            },  # must NOT match 'thinkpad' via 4-char 'thin'
            {
                "word": "think",
                "start": 102.9,
                "end": 103.0
            },  # must NOT hijack 1-word 'thinkpad' via 5-char 'think'
            {
                "word": "T480/T440p",
                "start": 115.0,
                "end": 115.8
            },  # slashed compound token must match 'T440p' individually
            {
                "word": "in",
                "start": 103.0,
                "end": 103.2
            },
            {
                "word": "words",
                "start": 103.3,
                "end": 103.7
            },  # must NOT match 'ds' substring
            {
                "word": "table",
                "start": 104.0,
                "end": 104.5
            },  # must NOT match 'Blåhaj' fragment 'bl'
            {
                "word": "My",
                "start": 128.0,
                "end": 128.2
            },
            {
                "word": "Blahaj",
                "start": 128.5,
                "end": 129.1
            },
            {
                "word": "loves",
                "start": 129.2,
                "end": 129.5
            },
            {
                "word": "ThinkPads.",
                "start": 129.6,
                "end": 130.1
            },
        ],
    }
    # Diacritic query 'Blåhaj thinkpad' folds cleanly and ignores 'thing' / 'table'
    ts = snap_spoken_timestamp("Blåhaj thinkpad", seg, lead_in_s=2.0)
    self.assertIsNotNone(ts)
    self.assertAlmostEqual(ts, 126.5, places=1)

    # 'ds' should not match 'words'
    self.assertIsNone(snap_spoken_timestamp("ds", seg, lead_in_s=2.0))

    # 1-word 'thinkpad' must ignore 'think' at 102.9s and snap to 'ThinkPads.' at 129.6s (-2s)
    self.assertAlmostEqual(snap_spoken_timestamp("thinkpad", seg, lead_in_s=2.0), 127.6, places=1)

    # Slashed token 'T480/T440p' at 115.0s must match 'T440p' (-2s = 113.0s)
    self.assertAlmostEqual(snap_spoken_timestamp("T440p", seg, lead_in_s=2.0), 113.0, places=1)

  def test_localize_evie_clip_timestamp_and_nan_safety(self):
    codes = np.zeros((3, 64), dtype=np.int8)
    codes[0, 0] = 127
    codes[1, 1] = 127
    codes[2, 2] = 127
    cluster_spans = [[0, 0], [1, 1], [2, 2]]
    group_times = [[10.0, 14.0], [20.0, 24.0], [30.0, 34.0]]

    q_vecs = np.zeros((2, 64), dtype=np.float32)
    q_vecs[0, 1] = 1.0
    q_vecs[1, 0] = 0.1
    q_video = {
        "vectors": q_vecs,
        "weights": np.array([2.0, 0.5], dtype=np.float32),
        "content_mask": np.array([True, False]),
    }
    loc_t = localize_evie_clip_timestamp(q_video,
                                         codes,
                                         cluster_spans,
                                         group_times,
                                         lead_in_s=2.0,
                                         seg_start_s=15.0,
                                         seg_end_s=35.0)
    self.assertAlmostEqual(loc_t, 20.0, places=1)

    # NaN in query vector returns None safely instead of poisoning argmax
    q_nan = {**q_video, "vectors": np.full((2, 64), np.nan, dtype=np.float32)}
    self.assertIsNone(localize_evie_clip_timestamp(q_nan, codes, cluster_spans, group_times))

    # Overlapping multi-group background spans must not drown out a pinpoint 1-group cluster,
    # and wide temporal groups must snap to group onset rather than mid-group
    overlap_spans = [[0, 1], [1, 2], [2, 2]]
    wide_groups = [[10.0, 30.0], [30.0, 50.0], [50.0, 74.0]]
    q_multi = np.zeros((3, 64), dtype=np.float32)
    q_multi[0, 0] = 0.75  # [0, 1] -> 0.185/group
    q_multi[1, 1] = 0.75  # [1, 2] -> 0.185/group
    q_multi[2, 2] = 0.70  # [2, 2] -> 0.320 on group 2 (0.505 > 0.370)
    loc_wide = localize_evie_clip_timestamp(
        {
            "vectors": q_multi,
            "weights": np.ones(3, dtype=np.float32),
            "content_mask": np.array([True, True, True]),
        },
        codes,
        overlap_spans,
        wide_groups,
        lead_in_s=2.0,
    )
    self.assertAlmostEqual(loc_wide, 50.0, places=1)

  def test_seed_download_archive_skips_part_files_and_handles_missing_newline(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      (root / "shorts").mkdir()
      (root / "vids").mkdir()
      arch = root / "download_archive.txt"
      # Pre-seed without trailing newline
      arch.write_text("youtube 11111111111", encoding="utf-8")
      sample_vid = root / "shorts" / "2025-05-22 - Test Short [vtPOAjYtm0w].webm"
      sample_info = sample_vid.with_suffix(".info.json")
      sample_vid.write_bytes(b"123")
      sample_info.write_text("{}", encoding="utf-8")
      (root / "vids" / "2026-08-08 - Incomplete [dLuJDxs-rIU].f299.mp4.part").write_bytes(b"123")
      added = seed_download_archive(root, arch)
      self.assertEqual(added, 1)
      lines = arch.read_text(encoding="utf-8").splitlines()
      self.assertEqual(lines, ["youtube 11111111111", "youtube vtPOAjYtm0w"])
      self.assertEqual(seed_download_archive(root, arch), 0)

      # _remove_video_media_files removes video + .info.json, never download_archive.txt
      self.assertTrue(_remove_video_media_files(sample_vid, vids_root=root))
      self.assertFalse(sample_vid.exists())
      self.assertFalse(sample_info.exists())
      self.assertFalse(_remove_video_media_files(arch, vids_root=root))
      self.assertTrue(arch.exists())

      # DB-backed archive seeding records indexed videos even after raw files are deleted
      tmp_db = root / "mini.db"
      conn = sqlite3.connect(str(tmp_db))
      ensure_omo_schema(conn)
      conn.execute("INSERT INTO videos (video_id) VALUES ('WRviGXwe65I')")
      conn.commit()
      conn.close()
      self.assertEqual(seed_download_archive(root, arch, db_path=tmp_db), 1)
      self.assertIn("youtube WRviGXwe65I", arch.read_text(encoding="utf-8").splitlines())

  def test_discord_markdown_masked_link_and_url_defang_security(self):
    self.assertEqual(SYNC_INTERVAL_HOURS, 12.0)
    self.assertEqual(MAX_RESULTS_COUNT, 4)
    self.assertEqual(set(SCOPE_TO_KINDS.keys()), {"all", "shorts", "videos", "streams"})

    # Clean parentheses in legitimate titles (no ugly '\(')
    clean_t = _safe_inline_text("How To Clean Your Thinkpad! (and make pizza?)")
    self.assertEqual(clean_t, "How To Clean Your Thinkpad! (and make pizza?)")

    # Nested, greedy-spanning, and backslash-prefixed links have EVERY '[' and ']' escaped
    # with an odd number of backslashes so Discord never parses an active masked link
    for attack in [
        "[Click](https://evil.example)",
        "[[Free Nitro](https://evil.example)]",
        "[a](b) [Click](https://evil.example)",
        r"\[Click\](https://evil.example)",
        r"[a] ` **BOLD** ||SPOILER|| \\[Click\\](https://evil.example) ` (b)",
    ]:
      safe = _safe_inline_text(attack)
      for i, ch in enumerate(safe):
        if ch in "[]":
          bs_count = 0
          k = i - 1
          while k >= 0 and safe[k] == "\\":
            bs_count += 1
            k -= 1
          self.assertEqual(bs_count % 2, 1, f"Unescaped {ch!r} in {safe!r}")
      self.assertIn("https://\u200bevil.example", safe)

    # Inline code span sanitizer keeps benign punctuation clean and blocks backtick breakout
    self.assertEqual(_safe_code_span_text("clean_thinkpad [x220]"), "clean_thinkpad [x220]")
    code_span_attack = _safe_code_span_text("don`t ` **BOLD** discord.com/invite/abc")
    self.assertNotIn("`", code_span_attack)
    self.assertIn("discord.com/invite/\u200babc", code_span_attack)

    hits = [
        {
            "kind": "video",
            "title": "How To Clean Your Thinkpad! (and make pizza?)",
            "upload_date": "2026-08-08",
            "timestamp_s": 42.0,
            "timestamp_str": format_hhmmss(42.0),
            "url": "https://youtu.be/WRviGXwe65I?t=42",
            "topic_summary": "Cleaning a ThinkPad T420/T430.",
            "similarity": 0.812,
        },
        {
            "kind": "stream",
            "title": "Lets talk about tech! [ Breakfast and Tech with omo! #2 ]",
            "upload_date": "2025-12-10",
            "timestamp_s": 615.0,
            "timestamp_str": format_hhmmss(615.0),
            "url": "https://youtu.be/aiVM3Q8tgxE?t=615",
            "topic_summary": "Morning stream.",
            "similarity": 0.745,
        },
        {
            # Below 0.50 cosine similarity cutoff -> omitted from 'See also'
            "kind": "short",
            "title": "Small Phone, Big Performance, Cheap Price!",
            "upload_date": "2025-05-22",
            "timestamp_s": 0.0,
            "timestamp_str": "00:00",
            "url": "https://youtu.be/vtPOAjYtm0w",
            "similarity": 0.464,
        },
        {
            # Malformed/injected URL must be rejected by SAFE_YT_URL_RE
            "kind": "short",
            "title": "Bad URL",
            "upload_date": "2026-12-01",
            "timestamp_s": 0.0,
            "timestamp_str": "00:00",
            "url": "https://youtu.be/bad>\nhttps://evil.example",
            "similarity": 0.701,
        },
    ]
    # Masked-link labels never contain raw ASCII '[' or ']' that could break [**label**](url)
    lbl = _safe_inline_text("[[Evil](https://evil.example)]", for_link_label=True)
    self.assertNotIn("[", lbl)
    self.assertNotIn("]", lbl)

    msg = format_discord_search_reply("clean thinkpad", hits)
    expected = (
        "Query: `clean thinkpad`\n"
        "[**How To Clean Your Thinkpad! (and make pizza?)**](https://youtu.be/WRviGXwe65I?t=42) "
        "`00:42` - 2026-08-08 video *(cosine 0.812)*\n"
        "\n"
        "-# See also\n"
        "-# [Lets talk about tech! ［ Breakfast and Tech with omo! #2 ］]"
        "(<https://youtu.be/aiVM3Q8tgxE?t=615>) "
        "`10:15` - 2025-12-10 stream *(cosine 0.745)*")
    self.assertEqual(msg, expected)
    self.assertNotIn("Small Phone", msg)
    self.assertNotIn("T420", msg)
    self.assertNotIn("evil.example", msg)

    # When only #1 passes the 0.50 cutoff, '-# See also' is omitted completely
    single_msg = format_discord_search_reply("taco", [hits[0], hits[2]])
    self.assertNotIn("See also", single_msg)

    # Even if #1 itself is below 0.50, #1 is ALWAYS shown (with no 'See also'),
    # and 00:00 timestamps at the start of a video/short are omitted cleanly
    low_top_msg = format_discord_search_reply("offtopic", [hits[2], hits[2]])
    self.assertIn(
        "[**Small Phone, Big Performance, Cheap Price!**](https://youtu.be/vtPOAjYtm0w) - "
        "2025-05-22 short *(cosine 0.464)*",
        low_top_msg,
    )
    self.assertNotIn("00:00", low_top_msg)
    self.assertNotIn("See also", low_top_msg)

    # Per-query log line has user, query, top1 URL + cosine, and strips newline/ANSI injection
    log_ln = format_query_log_line("dory\n\x1b[31mFAKE", 42, "taco\nspoof", "all", hits)
    self.assertEqual(
        log_ln,
        "dory FAKE (42) searched 'taco spoof' -> https://youtu.be/WRviGXwe65I?t=42 cosine=0.812",
    )

    # Queries with underscores/backticks render cleanly without breaking #1 masked link
    punct_msg = format_discord_search_reply("clean_thinkpad don`t discord.com/invite/xyz",
                                            [hits[0]])
    self.assertTrue(
        punct_msg.startswith("Query: `clean_thinkpad donˋt discord.com/invite/\u200bxyz`\n"))
    self.assertIn(
        "[**How To Clean Your Thinkpad! (and make pizza?)**](https://youtu.be/WRviGXwe65I?t=42)",
        punct_msg)

    no_hit_msg = format_discord_search_reply(
        "@everyone [[Nitro](https://evil.tld)] discord.gg/xyz discord.com/invite/abc mailto:a@b.co",
        [],
    )
    self.assertIn("@\u200beveryone", no_hit_msg)
    self.assertIn("https://\u200bevil.tld", no_hit_msg)
    self.assertIn("discord.gg/\u200bxyz", no_hit_msg)
    self.assertIn("discord.com/invite/\u200babc", no_hit_msg)
    self.assertIn("mailto:\u200ba@b.co", no_hit_msg)

    class DummyClient:

      def close(self):
        pass

    class DummyEngine:
      db_path = Path("/tmp/none.db")
      evie_client = DummyClient()

    bot = OmoSearchBot(engine=DummyEngine())
    self.assertEqual(bot.intents, discord.Intents.none())
    self.assertFalse(bot.allowed_mentions.everyone)
    self.assertFalse(bot.allowed_mentions.users)
    self.assertFalse(bot.allowed_mentions.roles)
    bot._search_executor.shutdown(wait=False)
    bot._sync_executor.shutdown(wait=False)

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
      cmd_db = Path(tf.name)
    try:
      full_bot = build_bot(
          cmd_db,
          ServiceConfig(
              omnievie_url="http://127.0.0.1:9",
              crispasr_url="http://127.0.0.1:9",
              vlm_url="http://127.0.0.1:9",
              vlm_model="m",
          ),
      )
      cmd = full_bot.tree.get_command(SLASH_COMMAND_NAME)
      self.assertIsNotNone(cmd)
      payload = cmd.to_dict(full_bot.tree)
      self.assertEqual(payload["integration_types"], [0, 1])
      self.assertEqual(payload["contexts"], [0, 1, 2])
      asyncio.run(full_bot.close())
    finally:
      for ext in ("", "-wal", "-shm"):
        Path(str(cmd_db) + ext).unlink(missing_ok=True)

  def test_zero_byte_db_upsert_pruning_diacritics_and_lexical_fallback(self):
    # Verify 0-byte existing file initializes cleanly, diacritic FTS works,
    # re-ingest prunes orphaned trailing segments, and offline :8092 falls back to FTS5
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
      tmp_db = Path(tf.name)
    try:
      self.assertEqual(tmp_db.stat().st_size, 0)
      eng = OmoHybridSearchEngine(tmp_db, omnievie_url="http://127.0.0.1:9")
      self.assertEqual(len(eng.seg_ids), 0)

      meta = VideoMeta(
          video_id="mcoUZdhohig",
          path=Path("/tmp/mco.webm"),
          upload_date="2026-07-18",
          raw_title="Types of Thinkpad Owners Explained",
          clean_title="Types of Thinkpad Owners Explained",
          hashtags=["thinkpad"],
          kind="video",
          duration_s=198.0,
      )
      conn = sqlite3.connect(str(tmp_db))
      ensure_omo_schema(conn)
      # First upsert with 2 segments
      segs2 = [
          {
              "seg_idx": 0,
              "start_s": 0.0,
              "end_s": 90.0,
              "transcript": "Corporate laptops",
              "words": [],
              "keyframes": []
          },
          {
              "seg_idx": 1,
              "start_s": 160.0,
              "end_s": 198.0,
              "transcript": "Arch Gentoo Void Linux",
              "words": [{
                  "word": "Blahaj",
                  "start": 194.0,
                  "end": 194.5
              }],
              "keyframes": []
          },
      ]
      vlms2 = [
          {
              "on_screen_text": "",
              "visual_props": "",
              "topic_summary": "Intro",
              "search_queries": []
          },
          {
              "on_screen_text": "",
              "visual_props": "Blahaj shark plushie behind Linux laptop",
              "topic_summary": "Linux Blahaj stereotype",
              "search_queries": ["linux blahaj"]
          },
      ]
      upsert_video_and_segments(conn, meta, segs2, vlms2)
      self.assertEqual(conn.execute("SELECT count(*) FROM segments").fetchone()[0], 2)

      # Re-upsert with 1 segment -> orphaned seg_idx=1 and its FTS row must be pruned
      segs1 = [segs2[1] | {"seg_idx": 0}]
      upsert_video_and_segments(conn, meta, segs1, [vlms2[1]])
      self.assertEqual(conn.execute("SELECT count(*) FROM segments").fetchone()[0], 1)
      self.assertEqual(conn.execute("SELECT count(*) FROM segments_fts_porter").fetchone()[0], 1)
      self.assertEqual(conn.execute("SELECT count(*) FROM segments_fts_trigram").fetchone()[0], 1)
      conn.close()

      # Lexical fallback + accented 'Blåhaj' query + max_safe_t clamp (198 - 12 = 186s)
      toks = extract_query_tokens("Linux Blåhaj Pokémon")
      self.assertIn("blahaj", [t.lower() for t in toks])
      self.assertIn("pokemon", [t.lower() for t in toks])

      hits = eng.search("Linux Blåhaj", n=3)
      self.assertEqual(len(hits), 1)
      self.assertEqual(hits[0]["video_id"], "mcoUZdhohig")
      # Word at 194.0 - 2.0 = 192.0, clamped cleanly to max_safe_t = 186.0
      self.assertAlmostEqual(hits[0]["timestamp_s"], 186.0, places=1)
      eng.evie_client.close()
    finally:
      for ext in ("", "-wal", "-shm"):
        p = Path(str(tmp_db) + ext)
        if p.exists():
          p.unlink()

  def test_fts_operator_safety_and_legacy_schema_migration(self):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
      tmp_db = Path(tf.name)
    try:
      # Seed legacy schema with description, tags, and avg_f16 NOT NULL to test seamless migration
      conn = sqlite3.connect(str(tmp_db))
      conn.execute(
          "CREATE TABLE videos (video_id TEXT PRIMARY KEY, upload_date TEXT, clean_title TEXT, "
          "raw_title TEXT, hashtags TEXT, kind TEXT, duration_s REAL, path TEXT, "
          "description TEXT, tags TEXT, indexed_at INTEGER)")
      conn.execute("CREATE TABLE evie_records (seg_id INTEGER NOT NULL, field TEXT NOT NULL, "
                   "modality TEXT NOT NULL, k INTEGER NOT NULL, avg_f16 BLOB NOT NULL, "
                   "codes_i8 BLOB NOT NULL, cluster_spans_json TEXT, group_times_json TEXT, "
                   "PRIMARY KEY (seg_id, field))")
      ensure_omo_schema(conn)
      vcols = {r[1] for r in conn.execute("PRAGMA table_info(videos)").fetchall()}
      ecols = {r[1] for r in conn.execute("PRAGMA table_info(evie_records)").fetchall()}
      self.assertNotIn("description", vcols)
      self.assertNotIn("tags", vcols)
      self.assertNotIn("avg_f16", ecols)

      meta = VideoMeta(
          video_id="vtPOAjYtm0w",
          path=Path("/tmp/v.webm"),
          upload_date="2025-05-22",
          raw_title="Panasonic Let's Note レッツノート",
          clean_title="Panasonic Let's Note レッツノート",
          hashtags=["thinkpad"],
          kind="short",
          duration_s=45.0,
      )
      upsert_video_and_segments(
          conn,
          meta,
          [{
              "seg_idx": 0,
              "start_s": 0.0,
              "end_s": 45.0,
              "transcript": "Blåhaj Pokémon",
              "words": [],
              "keyframes": []
          }],
          [{
              "on_screen_text": "",
              "visual_props": "",
              "topic_summary": "Laptop review",
              "search_queries": []
          }],
      )
      rebuild_omo_fts(conn)
      conn.close()

      engine = OmoHybridSearchEngine(tmp_db, omnievie_url="http://127.0.0.1:9")
      try:
        for bad_q in [
            '"unclosed quote OR NEAR(a b) * ^ :', "AND OR NOT () {}", "Blåhaj Pokémon レッツノート"
        ]:
          porter, trigram, _ = engine._fts_scores(bad_q, engine.segments, engine.videos)
          self.assertIsInstance(porter, dict)
          self.assertIsInstance(trigram, dict)
      finally:
        engine.evie_client.close()
    finally:
      for ext in ("", "-wal", "-shm"):
        p = Path(str(tmp_db) + ext)
        if p.exists():
          p.unlink()

  def test_service_config_flag_validation_and_endpoint_normalization(self):
    cfg = ServiceConfig(
        omnievie_url="http://localhost:8092/",
        crispasr_url="http://localhost:9080",
        vlm_url="http://localhost:8090/",
        vlm_model=" gemma-4 ",
    )
    self.assertEqual(cfg.omnievie_url, "http://localhost:8092")
    self.assertEqual(cfg.crispasr_url, "http://localhost:9080/v1/audio/transcriptions")
    self.assertEqual(cfg.vlm_url, "http://localhost:8090/v1/chat/completions")
    self.assertEqual(cfg.vlm_model, "gemma-4")

    # Explicit custom paths are preserved as-is
    cfg2 = ServiceConfig(
        omnievie_url="https://evie.example.com:8443",
        crispasr_url="https://asr.example.com/custom/transcribe",
        vlm_url="https://vlm.example.com/v1",
        vlm_model="Qwen3-VL",
    )
    self.assertEqual(cfg2.crispasr_url, "https://asr.example.com/custom/transcribe")
    self.assertEqual(cfg2.vlm_url, "https://vlm.example.com/v1/chat/completions")

    # Missing or invalid URLs/models/cookies fail fast
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as cf:
      cf.write("# Netscape HTTP Cookie File\n")
      cf.flush()
      cfg_c = ServiceConfig(
          omnievie_url="http://e:1",
          crispasr_url="http://a:1",
          vlm_url="http://b:2",
          vlm_model="m",
          cookies_file=cf.name,
      )
      self.assertEqual(cfg_c.cookies_file, str(Path(cf.name).resolve()))

    for bad_kwargs in (
        {
            "omnievie_url": "",
            "crispasr_url": "http://a:1",
            "vlm_url": "http://b:2",
            "vlm_model": "m",
        },
        {
            "omnievie_url": "localhost:8092",
            "crispasr_url": "http://a:1",
            "vlm_url": "http://b:2",
            "vlm_model": "m",
        },
        {
            "omnievie_url": "http://:8092",
            "crispasr_url": "http://a:1",
            "vlm_url": "http://b:2",
            "vlm_model": "m",
        },
        {
            "omnievie_url": "http://localhost:abc",
            "crispasr_url": "http://a:1",
            "vlm_url": "http://b:2",
            "vlm_model": "m",
        },
        {
            "omnievie_url": "http://e:1",
            "crispasr_url": "http://a:1",
            "vlm_url": "http://b:2",
            "vlm_model": "  ",
        },
        {
            "omnievie_url": "http://e:1",
            "crispasr_url": "http://a:1",
            "vlm_url": "http://b:2",
            "vlm_model": "m",
            "cookies_file": "/nonexistent/cookies.txt",
        },
    ):
      with self.assertRaises(ValueError):
        ServiceConfig(**bad_kwargs)

  def test_partial_vlm_failure_and_is_video_fully_indexed_guard_deletion(self):
    with tempfile.TemporaryDirectory() as tmp:
      tpath = Path(tmp)
      db_p = tpath / "guard.db"
      vid_file = tpath / "2026-08-08 - Guard Test [WRviGXwe65I].webm"
      vid_file.write_bytes(b"raw-video")
      meta = VideoMeta(
          video_id="WRviGXwe65I",
          path=vid_file,
          upload_date="2026-08-08",
          raw_title="Guard Test",
          clean_title="Guard Test",
          hashtags=[],
          kind="video",
          duration_s=120.0,
      )
      fake_segs = [
          {
              "seg_idx": 0,
              "start_s": 0.0,
              "end_s": 60.0,
              "transcript": "hello",
              "words": [],
              "keyframes": []
          },
          {
              "seg_idx": 1,
              "start_s": 60.0,
              "end_s": 120.0,
              "transcript": "world",
              "words": [],
              "keyframes": []
          },
      ]
      # 1 segment succeeded, 1 segment failed VLM -> must NOT upsert or delete raw video
      partial_vlms = [
          {
              "on_screen_text": "",
              "visual_props": "",
              "topic_summary": "ok",
              "search_queries": []
          },
          {
              "on_screen_text": "",
              "visual_props": "",
              "topic_summary": "",
              "search_queries": [],
              "error": "503"
          },
      ]
      services = ServiceConfig(
          omnievie_url="http://127.0.0.1:9",
          crispasr_url="http://127.0.0.1:9",
          vlm_url="http://127.0.0.1:9",
          vlm_model="m",
      )
      with (
          patch("sync_channel.discover_videos", return_value=[meta]),
          patch("sync_channel.ingest_one_media", return_value=(meta, fake_segs, partial_vlms)),
          patch("sync_channel.iter_completed_video_files", return_value=[]),
      ):
        stats = index_unindexed_videos(services=services, db_path=db_p)
      self.assertEqual(stats["new_videos"], 0)
      self.assertEqual(stats["failed_videos"], 1)
      self.assertTrue(vid_file.exists())

      # Verify is_video_fully_indexed checks all expected evie_records fields and FTS rows
      conn = sqlite3.connect(str(db_p))
      ensure_omo_schema(conn)
      full_vlms = [partial_vlms[0], partial_vlms[0]]
      sids = upsert_video_and_segments(conn, meta, fake_segs, full_vlms)
      self.assertFalse(is_video_fully_indexed(conn, meta.video_id))
      # Only 'spoken' present (missing 'vlm_context') -> still False!
      for sid in sids:
        conn.execute(
            "INSERT INTO evie_records (seg_id, field, modality, k, codes_i8) "
            "VALUES (?, 'spoken', 'text', 1, ?)",
            (sid, b"\x01" * 64),
        )
      conn.commit()
      self.assertFalse(is_video_fully_indexed(conn, meta.video_id))
      for sid in sids:
        conn.execute(
            "INSERT INTO evie_records (seg_id, field, modality, k, codes_i8) "
            "VALUES (?, 'vlm_context', 'text', 1, ?)",
            (sid, b"\x01" * 64),
        )
      conn.commit()
      self.assertTrue(is_video_fully_indexed(conn, meta.video_id))
      conn.close()

  def test_ytdlp_byte_bounded_filename_template_preserves_id_and_byte_limit(self):
    import yt_dlp

    with yt_dlp.YoutubeDL({
        "outtmpl": f"/very/long/workspace/path/vids/videos/{YTDLP_FILENAME_TEMPLATE}",
        "quiet": True
    }) as ydl:
      for title in ("v2.0 release... " + ("A" * 200), "あ" * 95):
        info = {
            "id": "vtPOAjYtm0w",
            "title": title,
            "upload_date": "20260808",
            "ext": "webm",
        }
        vid_fn = Path(ydl.prepare_filename(info))
        json_fn = Path(ydl.prepare_filename(info, "infojson"))
        # Must stay comfortably under 255 UTF-8 bytes even with .f251.webm.part suffix
        self.assertLessEqual(len((vid_fn.name + ".f251.webm.part").encode("utf-8")), 230)
        self.assertLessEqual(len(json_fn.name.encode("utf-8")), 230)
        m = FILENAME_RE.match(vid_fn.stem)
        self.assertIsNotNone(m, f"FILENAME_RE failed on {vid_fn.name!r}")
        self.assertEqual(m.group("id"), "vtPOAjYtm0w")
        self.assertEqual(vid_fn.with_suffix(".info.json").name, json_fn.name)

  def test_concurrent_reload_if_changed_coalesces_stampede(self):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
      tmp_db = Path(tf.name)
    try:
      eng = OmoHybridSearchEngine(tmp_db, omnievie_url="http://127.0.0.1:9")
      conn = sqlite3.connect(str(tmp_db))
      conn.execute("INSERT INTO videos (video_id, kind, duration_s) "
                   "VALUES ('vtPOAjYtm0w', 'short', 10.0)")
      conn.commit()
      conn.close()

      reload_calls = 0
      orig_reload = eng._reload_unlocked
      barrier = threading.Barrier(6)

      def _counted_reload():
        nonlocal reload_calls
        reload_calls += 1
        orig_reload()

      eng._reload_unlocked = _counted_reload

      def _worker():
        barrier.wait()
        return eng.reload_if_changed()

      with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_worker) for _ in range(6)]
        outcomes = [f.result() for f in futs]

      self.assertEqual(reload_calls, 1)
      self.assertEqual(outcomes.count(True), 1)
      self.assertIn("vtPOAjYtm0w", eng.videos)
      eng.evie_client.close()
    finally:
      for ext in ("", "-wal", "-shm"):
        Path(str(tmp_db) + ext).unlink(missing_ok=True)

  def test_vlm_json_parsing_retry_and_openai_compat(self):
    # Unclosed <think> with stray terminal JSON must be rejected rather than cached as empty VLM
    with self.assertRaises(ValueError):
      _parse_json_obj('<think>Terminal shows {"status": "ok"} while thinking...')

    # Leading stray dict is skipped in favor of the VLM schema dict; list content is unpacked
    parsed = _parse_json_obj([{
        "type":
            "text",
        "text": ('<think>ignore {"bad": 1}</think>Note {"foo": "bar"} '
                 '{"on_screen_text": "Arch", "visual_props": "ThinkPad", '
                 '"topic_summary": "Install", "search_queries": ["arch thinkpad"]}'),
    }])
    self.assertEqual(parsed["on_screen_text"], "Arch")
    self.assertEqual(parsed["search_queries"], ["arch thinkpad"])

    stream_meta = VideoMeta(
        video_id="aiVM3Q8tgxE",
        path=Path("/tmp/s.mkv"),
        upload_date="2025-12-10",
        raw_title="Stream",
        clean_title="Stream",
        hashtags=[],
        kind="stream",
        duration_s=3600.0,
    )
    self.assertTrue(
        should_analyze_segment_with_vlm(stream_meta, {
            "seg_idx": 0,
            "transcript": "",
            "visual_novelty": 0
        }))
    self.assertFalse(
        should_analyze_segment_with_vlm(stream_meta, {
            "seg_idx": 2,
            "transcript": "just two words",
            "visual_novelty": 4
        }))

    # Strict OpenAI endpoint returning HTTP 400 on chat_template_kwargs succeeds on retry
    calls: list[dict] = []

    class FakeResp:

      def __init__(self, status_code: int, body: dict):
        self.status_code = status_code
        self._body = body

      def raise_for_status(self):
        if self.status_code >= 400:
          import requests

          err = requests.HTTPError(f"HTTP {self.status_code}")
          err.response = self
          raise err

      def json(self):
        return self._body

    class FakeSess:

      def post(self, url, json=None, timeout=None):
        calls.append(dict(json))
        if "chat_template_kwargs" in json:
          return FakeResp(400, {})
        return FakeResp(
            200,
            {
                "choices": [{
                    "message": {
                        "content": ('{"on_screen_text": "T480", "visual_props": "Laptop", '
                                    '"topic_summary": "Mod", "search_queries": ["t480 mod"]}')
                    }
                }]
            },
        )

    with tempfile.TemporaryDirectory() as tmp:
      res = analyze_segment_vlm(
          stream_meta,
          {
              "seg_idx": 0,
              "start_s": 0.0,
              "end_s": 30.0,
              "transcript": "hi",
              "keyframes": []
          },
          vlm_url="http://127.0.0.1:8090",
          vlm_model="gemma-4",
          cache_root=Path(tmp),
          session=FakeSess(),
          retry_delay_s=0.0,
      )
      self.assertEqual(len(calls), 2)
      self.assertIn("chat_template_kwargs", calls[0])
      self.assertNotIn("chat_template_kwargs", calls[1])
      self.assertEqual(res["on_screen_text"], "T480")

  def test_fts_diacritic_no_double_count_unembedded_recall_and_full_corpus_calibration(self):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
      tmp_db = Path(tf.name)
    try:
      conn = sqlite3.connect(str(tmp_db))
      ensure_omo_schema(conn)
      # Insert 4 background videos + 1 target short (visual hit) + 1 unembedded exact-title short
      for idx, vid in enumerate(["aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc", "ddddddddddd"]):
        m = VideoMeta(
            video_id=vid,
            path=Path(f"/tmp/{vid}.webm"),
            upload_date="2026-01-01",
            raw_title=f"Background Video {idx} Søren",
            clean_title=f"Background Video {idx} Soren",
            hashtags=[],
            kind="video",
            duration_s=60.0,
        )
        sids = upsert_video_and_segments(
            conn,
            m,
            [{
                "seg_idx": 0,
                "start_s": 0.0,
                "end_s": 60.0,
                "transcript": "Blahaj background",
                "words": [],
                "keyframes": []
            }],
            [{
                "on_screen_text": "",
                "visual_props": "",
                "topic_summary": "bg",
                "search_queries": []
            }],
        )
        vec = np.zeros(64, dtype=np.int8)
        vec[0] = 45
        vec[1] = 80
        conn.execute(
            "INSERT INTO evie_records (seg_id, field, modality, k, codes_i8) "
            "VALUES (?, 'spoken', 'text', 1, ?)",
            (sids[0], vec.tobytes()),
        )
        vvec = np.zeros(64, dtype=np.int8)
        vvec[0] = 25
        conn.execute(
            "INSERT INTO evie_records (seg_id, field, modality, k, codes_i8) "
            "VALUES (?, 'visual_clip', 'video', 1, ?)",
            (sids[0], vvec.tobytes()),
        )

      short_vis = VideoMeta(
          video_id="1WRCpjCdih4",
          path=Path("/tmp/short.webm"),
          upload_date="2026-02-01",
          raw_title="Visual Blahaj Short",
          clean_title="Visual Blahaj Short",
          hashtags=[],
          kind="short",
          duration_s=30.0,
      )
      vis_sids = upsert_video_and_segments(
          conn,
          short_vis,
          [{
              "seg_idx": 0,
              "start_s": 0.0,
              "end_s": 30.0,
              "transcript": "check this out",
              "words": [],
              "keyframes": []
          }],
          [{
              "on_screen_text": "",
              "visual_props": "",
              "topic_summary": "clip",
              "search_queries": []
          }],
      )
      strong_v = np.zeros(64, dtype=np.int8)
      strong_v[0] = 115
      conn.execute(
          "INSERT INTO evie_records (seg_id, field, modality, k, codes_i8) "
          "VALUES (?, 'visual_clip', 'video', 1, ?)",
          (vis_sids[0], strong_v.tobytes()),
      )

      # Unembedded short (0 evie_records) with unique title keyword 'MacBookNeoUnique'
      short_unemb = VideoMeta(
          video_id="vtPOAjYtm0w",
          path=Path("/tmp/unemb.webm"),
          upload_date="2026-03-01",
          raw_title="MacBookNeoUnique Review",
          clean_title="MacBookNeoUnique Review",
          hashtags=[],
          kind="short",
          duration_s=30.0,
      )
      upsert_video_and_segments(
          conn,
          short_unemb,
          [{
              "seg_idx": 0,
              "start_s": 0.0,
              "end_s": 30.0,
              "transcript": "MacBookNeoUnique",
              "words": [],
              "keyframes": []
          }],
          [{
              "on_screen_text": "",
              "visual_props": "",
              "topic_summary": "",
              "search_queries": []
          }],
      )
      conn.commit()
      conn.close()

      eng = OmoHybridSearchEngine(tmp_db, omnievie_url="http://127.0.0.1:9")
      try:
        # 1. Accented 'Blåhaj' must not double-count BM25 vs 'Blahaj'; 'Søren' matches 'Soren'
        p_acc, _, _ = eng._fts_scores("Linux Blåhaj", eng.segments, eng.videos)
        p_pln, _, _ = eng._fts_scores("Linux Blahaj", eng.segments, eng.videos)
        self.assertEqual(set(p_acc.keys()), set(p_pln.keys()))
        for sid_k in p_acc:
          self.assertAlmostEqual(p_acc[sid_k], p_pln[sid_k], places=5)
        p_nordic, _, _ = eng._fts_scores("Søren", eng.segments, eng.videos)
        self.assertGreaterEqual(len(p_nordic), 4)

        # 2. Full-corpus calibration keeps visual short cosine identical under filter=shorts vs all
        q_vec = np.zeros((1, 64), dtype=np.float32)
        q_vec[0, 0] = 1.0
        fake_q = {
            "video": {
                "vectors": q_vec,
                "weights": np.ones(1, dtype=np.float32),
                "content_mask": np.array([True]),
            },
            "text": {
                "vectors": q_vec,
                "weights": np.ones(1, dtype=np.float32),
                "content_mask": np.array([True]),
            },
        }
        with patch.object(eng.evie_client, "encode_query", return_value=fake_q):
          hits_all = eng.search("shark", n=4, allowed_kinds=None)
          hits_shorts = eng.search("shark", n=4, allowed_kinds={"short"})
          self.assertEqual(hits_all[0]["video_id"], "1WRCpjCdih4")
          self.assertEqual(hits_shorts[0]["video_id"], "1WRCpjCdih4")
          self.assertAlmostEqual(hits_all[0]["similarity"], hits_shorts[0]["similarity"], places=4)

          # 3. Unembedded segment is still discoverable via FTS5 while dense search is active
          hits_unemb = eng.search("MacBookNeoUnique", n=4)
          self.assertIn("vtPOAjYtm0w", [h["video_id"] for h in hits_unemb])
      finally:
        eng.evie_client.close()
    finally:
      for ext in ("", "-wal", "-shm"):
        Path(str(tmp_db) + ext).unlink(missing_ok=True)

  def test_silent_intro_and_mid_gap_coverage_asr_bounds_and_custom_db_safety(self):
    # 1. 15.5s silent intro and 22.0s mid-video silent pause are covered without dead zones
    meta = VideoMeta(
        video_id="WRviGXwe65I",
        path=Path("/tmp/gap.mkv"),
        upload_date="2026-08-08",
        raw_title="Silent Gap Test",
        clean_title="Silent Gap Test",
        hashtags=[],
        kind="video",
        duration_s=120.0,
    )
    words = [
        {
            "word": "Hello",
            "start": 15.5,
            "end": 16.5
        },
        {
            "word": "again",
            "start": 38.8,
            "end": 39.5
        },
    ]
    kfs = [
        {
            "t": 5.0,
            "file": "k0.jpg",
            "novelty": 32
        },
        {
            "t": 27.0,
            "file": "k1.jpg",
            "novelty": 32
        },
    ]
    segs = build_video_segments(meta, {"text": "Hello again", "words": words}, kfs)
    self.assertEqual(segs[0]["start_s"], 0.0)
    self.assertTrue(any(s["start_s"] <= 27.0 <= s["end_s"] for s in segs))

    # 2. transcribe_video clamps out-of-range timestamps, handles top-level words, skips <0.35s tail
    with tempfile.TemporaryDirectory() as tmp:
      tpath = Path(tmp)
      wav_p = tpath / "sample.wav"
      with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x01\x00" * 16100)  # ~2.01s -> 0.01s tail skipped
      vmeta = VideoMeta(
          video_id="vtPOAjYtm0w",
          path=wav_p,
          upload_date="2026-01-01",
          raw_title="Audio",
          clean_title="Audio",
          hashtags=[],
          kind="short",
          duration_s=2.01,
      )
      post_calls = 0

      class FakeASRResp:

        def raise_for_status(self):
          pass

        def json(self):
          return {
              "text":
                  " clamped words ",
              "words": [
                  {
                      "word": "clamped",
                      "start": -0.4,
                      "end": -0.1
                  },
                  {
                      "word": "words",
                      "start": 1.2,
                      "end": 9.9
                  },
              ],
          }

      def _fake_post(*args, **kwargs):
        nonlocal post_calls
        post_calls += 1
        return FakeASRResp()

      with patch("requests.Session.post", side_effect=_fake_post):
        asr = transcribe_video(
            vmeta,
            crispasr_url="http://127.0.0.1:9080",
            cache_dir=tpath / "asr",
            chunk_sec=2.0,
        )
      self.assertEqual(post_calls, 1)
      self.assertEqual(len(asr["words"]), 2)
      self.assertEqual(asr["words"][0]["start"], 0.0)
      self.assertGreaterEqual(asr["words"][0]["end"], asr["words"][0]["start"])
      self.assertLessEqual(asr["words"][1]["end"], 2.0)

      # 3. Alternate --db path does NOT auto-delete raw video files by default
      vroot = tpath / "vids"
      (vroot / "shorts").mkdir(parents=True)
      raw_vid = vroot / "shorts" / "2026-01-01 - Keep Me [vtPOAjYtm0w].webm"
      raw_vid.write_bytes(b"keep-me")
      alt_db = tpath / "alt.db"
      services = ServiceConfig(
          omnievie_url="http://127.0.0.1:9",
          crispasr_url="http://127.0.0.1:9",
          vlm_url="http://127.0.0.1:9",
          vlm_model="m",
      )
      ok_seg = [{
          "seg_idx": 0,
          "start_s": 0.0,
          "end_s": 10.0,
          "transcript": "hi",
          "words": [],
          "keyframes": []
      }]
      ok_vlm = [{
          "on_screen_text": "",
          "visual_props": "",
          "topic_summary": "hi",
          "search_queries": []
      }]
      raw_meta = VideoMeta(
          video_id="vtPOAjYtm0w",
          path=raw_vid,
          upload_date="2026-01-01",
          raw_title="Keep Me",
          clean_title="Keep Me",
          hashtags=[],
          kind="short",
          duration_s=10.0,
      )
      with (
          patch("sync_channel.discover_videos", return_value=[raw_meta]),
          patch("sync_channel.ingest_one_media", return_value=(raw_meta, ok_seg, ok_vlm)),
          patch("sync_channel.embed_pending_segments", return_value={
              "embedded": 1,
              "failed": 0
          }),
          patch("sync_channel.is_video_fully_indexed", return_value=True),
      ):
        stats = index_unindexed_videos(services=services, db_path=alt_db, vids_root=vroot)
      self.assertEqual(stats["new_videos"], 1)
      self.assertEqual(stats["deleted_videos"], 0)
      self.assertTrue(raw_vid.exists())

  def test_readonly_and_symlink_rotated_cookies_copied_temporarily_for_ytdlp(self):
    with tempfile.TemporaryDirectory() as tmp:
      tpath = Path(tmp)
      c1 = tpath / "c1.txt"
      c2 = tpath / "c2.txt"
      c1.write_text("# cookie v1\n", encoding="utf-8")
      c2.write_text("# cookie v2\n", encoding="utf-8")
      os.chmod(c1, 0o400)
      os.chmod(c2, 0o400)
      link = tpath / "current_cookies.txt"
      link.symlink_to(c1)

      cfg = ServiceConfig(
          omnievie_url="http://127.0.0.1:9",
          crispasr_url="http://127.0.0.1:9",
          vlm_url="http://127.0.0.1:9",
          vlm_model="m",
          cookies_file=str(link),
      )
      seen_payloads: list[str] = []
      seen_temp_paths: list[Path] = []

      def _fake_run(cmd, **kwargs):
        self.assertIn("--no-progress", cmd)
        c_idx = cmd.index("--cookies")
        temp_cp = Path(cmd[c_idx + 1])
        self.assertNotEqual(temp_cp.resolve(), c1.resolve())
        seen_temp_paths.append(temp_cp)
        seen_payloads.append(temp_cp.read_text(encoding="utf-8"))
        # Simulate yt-dlp overwriting the cookie file on exit
        temp_cp.write_text("# mutated by ytdlp\n", encoding="utf-8")

        class Proc:
          returncode = 0

        return Proc()

      try:
        with patch("sync_channel._run_cancellable_subprocess",
                   side_effect=lambda cmd, **kw: _fake_run(cmd, **kw).returncode):
          download_new_channel_videos(
              vids_root=tpath / "vids",
              archive_file=tpath / "vids" / "download_archive.txt",
              db_path=None,
              cookies_file=cfg.cookies_file,
          )
          # Rotate symlink to c2 without recreating ServiceConfig
          link.unlink()
          link.symlink_to(c2)
          download_new_channel_videos(
              vids_root=tpath / "vids",
              archive_file=tpath / "vids" / "download_archive.txt",
              db_path=None,
              cookies_file=cfg.cookies_file,
          )
        self.assertEqual(seen_payloads[0], "# cookie v1\n")
        self.assertEqual(seen_payloads[-1], "# cookie v2\n")
        self.assertEqual(c1.read_text(encoding="utf-8"), "# cookie v1\n")
        self.assertEqual(c2.read_text(encoding="utf-8"), "# cookie v2\n")
        self.assertTrue(all(not p.exists() for p in seen_temp_paths))
      finally:
        os.chmod(c1, 0o600)
        os.chmod(c2, 0o600)
        self.assertTrue((tpath / "vids" / "streams").is_dir())

  def test_channel_config_validation_url_normalization_and_stopword_folding(self):
    self.assertEqual(
        normalize_channel_url("https://www.youtube.com/@Creator/videos?si=abc123"),
        "https://www.youtube.com/@Creator",
    )
    self.assertEqual(
        normalize_channel_url("https://www.youtube.com/channel/UC12345/streams/"),
        "https://www.youtube.com/channel/UC12345",
    )
    with self.assertRaises(ValueError):
      validate_channel_config(slash_name="Bad Name!")
    with self.assertRaises(ValueError):
      validate_channel_config(slash_description="x" * 101)
    with self.assertRaises(TypeError):
      validate_channel_config(stream_keywords="livestream")

    sw = build_stopwords(["Chloé"])
    self.assertIn("chloé", sw)
    self.assertIn("chloe", sw)

    with patch("omo_media.STREAM_TITLE_KEYWORDS", ("Let's Play",)):
      self.assertEqual(
          classify_video_kind(Path("/tmp/videos/v.mp4"), 2000.0, "let's play pokemon", {}),
          "stream",
      )

  def test_regex_z_anchors_lexical_score_badge_and_cancellable_subprocess(self):
    # \Z rejects trailing newline injection that Python's $ allows
    self.assertIsNone(SAFE_YT_URL_RE.match("https://youtu.be/WRviGXwe65I\n"))
    self.assertIsNone(VALID_YT_ID_RE.match("WRviGXwe65I\n"))

    # FTS-only fallback hits display *(lexical)* instead of fake *(cosine 0.019)*
    lex_hits = [
        {
            "kind": "short",
            "title": "Lexical Fallback Hit",
            "upload_date": "2026-03-01",
            "timestamp_s": 0.0,
            "timestamp_str": "00:00",
            "url": "https://youtu.be/vtPOAjYtm0w",
            "matched_field": "fts",
            "similarity": None,
            "dense_score": 0.0,
            "hybrid_score": 0.0189,
        },
    ]
    lex_reply = format_discord_search_reply("thinkpad", lex_hits)
    self.assertIn("*(lexical)*", lex_reply)
    self.assertNotIn("*(cosine", lex_reply)
    self.assertIn("lexical=0.019", format_query_log_line("dory", 1, "thinkpad", "all", lex_hits))

    # Cancellable subprocess kills a blocking child process group immediately on cancel_event
    cancel_ev = threading.Event()
    t0 = time.monotonic()
    threading.Timer(0.15, cancel_ev.set).start()
    rc = _run_cancellable_subprocess(["sleep", "30"], timeout_s=30.0, cancel_event=cancel_ev)
    self.assertEqual(rc, -2)
    self.assertLess(time.monotonic() - t0, 3.0)

    # OmoSearchBot.close() cleanly shuts down executors and sets _shutdown_event
    class DummyClient:

      def close(self):
        pass

    class DummyEngine:
      db_path = Path("/tmp/none.db")
      evie_client = DummyClient()

    bot = OmoSearchBot(engine=DummyEngine())
    asyncio.run(bot.close())
    self.assertTrue(bot._shutdown_event.is_set())


if __name__ == "__main__":
  unittest.main()
