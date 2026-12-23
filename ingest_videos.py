#!/usr/bin/env python3
"""
Batch ingestion script: processes discovered omoimei videos through
Crispasr word-timestamped ASR, single-pass keyframe deduplication,
speech-aligned segmentation, and Gemma-4-31B contact-sheet VLM analysis,
storing metadata + FTS5 into a SQLite database.

Can ingest either the curated multi-regime benchmark slice (--slice benchmark)
or all completed videos on disk (--slice all / --slice shorts).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import sqlite3
import time
from pathlib import Path

from omo_index import ensure_omo_schema, rebuild_omo_fts, upsert_video_and_segments
from omo_media import (
    WORKSPACE_DIR,
    VideoMeta,
    build_video_segments,
    discover_videos,
    extract_deduped_keyframes,
    transcribe_video,
)
from omo_vlm import analyze_video_segments_parallel

# Edited videos + Stream VODs for the multi-regime benchmark
BENCHMARK_LONG_IDS = [
    # Edited tech / ThinkPad / Linux / gaming / cooking videos
    "WRviGXwe65I",  # How To Clean Your Thinkpad! (and make pizza?) [6m]
    "sd_gmDoO4tk",  # The Most Popular Thinkpad Mod. But Im Drunk [19.5m]
    "nwfCF5k3HXE",  # The Best Budget Laptop Setups For School And Work [7.8m]
    "mcoUZdhohig",  # Types of Thinkpad Owners Explained [3.3m]
    "ojSUmwuGX10",  # Arch Linux Sucks, You Should Try It! [2.3m]
    "UZTlMM9gydM",  # 3 Years of Personal Linux Advice In Under 3 Minutes [2.8m]
    "Kf0QcpQDdHk",  # Running a Modded Minecraft Server on a PENTIUM? [15.7m]
    "0IxFdAACCIg",  # Omoimei When Other Pokemon vs When He Gets Gardevoir [2.4m]
    "XnzGjStHznM",  # Omoimei Fumbles Trying To Make Milo [2.3m]
    "RBKJdhTJl9M",  # VTuber Crashes Car While Talking About Macs [1.4m]
    # Stream VODs & multi-part runthroughs
    "vJXqBqzKIPo",  # DS Lite is better than DSi (part 0) | First Time Pokemon Platinum Runthrough! [14.7m]
    "Vt4XMu7DaYY",  # Gardenia Is Genuinely Tormenting (Pokemon Platinum) [24.8m]
    "inp_1MUYsJE",  # ITS TIME TO COOK JESSIE! | !discord [120.2m stream VOD]
]


def select_benchmark_videos(all_vids: list[VideoMeta], target_shorts: int = 72) -> list[VideoMeta]:
    by_id = {v.video_id: v for v in all_vids}
    shorts = [v for v in all_vids if v.kind == "short"]

    # Always include diverse topic shorts (phones, linux, thinkpads, macs, gpus, cooking, karaoke)
    priority_keywords = (
        "phone", "xperia", "samsung", "xiaomi", "android", "iphone", "lg",
        "linux", "arch", "mint", "distro",
        "mod", "t440p", "p52", "britney", "trackpoint", "red button", "clean", "panasonic", "japanese laptop",
        "milo", "karaoke", "ddr2", "1080ti", "am4", "hackintosh",
    )
    picked_shorts: list[VideoMeta] = []
    picked_ids: set[str] = set()

    for v in shorts:
        hay = (v.raw_title + " " + " ".join(v.hashtags)).lower()
        if any(k in hay for k in priority_keywords):
            picked_shorts.append(v)
            picked_ids.add(v.video_id)

    # Fill/trim evenly across upload dates to hit target_shorts
    if len(picked_shorts) > target_shorts:
        # Keep evenly spaced across the priority list
        import numpy as np
        idxs = sorted(set(int(i) for i in np.linspace(0, len(picked_shorts) - 1, target_shorts, dtype=int)))
        picked_shorts = [picked_shorts[i] for i in idxs]
    elif len(picked_shorts) < target_shorts:
        remaining = [v for v in shorts if v.video_id not in picked_ids]
        step = max(1, len(remaining) // max(1, target_shorts - len(picked_shorts)))
        for v in remaining[::step]:
            if len(picked_shorts) >= target_shorts:
                break
            picked_shorts.append(v)

    long_vids = [by_id[vid] for vid in BENCHMARK_LONG_IDS if vid in by_id]
    # Reclassify Vt4XMu7DaYY / vJXqBqzKIPo as stream if Pokemon Platinum stream runthrough
    for lv in long_vids:
        if lv.video_id in ("inp_1MUYsJE", "Vt4XMu7DaYY", "vJXqBqzKIPo"):
            lv.kind = "stream"
    return picked_shorts + long_vids


import threading

_asr_lock = threading.Lock()


def ingest_one_media(meta: VideoMeta, force: bool = False) -> tuple[VideoMeta, list[dict], list[dict]]:
    # Run ASR (serialized neatly for Vulkan crispasr) and ffmpeg keyframe extraction concurrently
    def _do_asr():
        with _asr_lock:
            return transcribe_video(meta, force=force)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_asr = pool.submit(_do_asr)
        f_kfs = pool.submit(extract_deduped_keyframes, meta, force=force)
        asr = f_asr.result()
        kfs = f_kfs.result()
    segs = build_video_segments(meta, asr, kfs)
    vlm_workers = 1 if len(segs) == 1 else 3
    vlms = analyze_video_segments_parallel(meta, segs, max_workers=vlm_workers, force=force)
    return meta, segs, vlms


def main():
    parser = argparse.ArgumentParser(description="Ingest omoimei videos into SQLite metadata + FTS5 DB.")
    parser.add_argument("--db", default=str(WORKSPACE_DIR / "omo_base_meta.db"))
    parser.add_argument("--slice", choices=["benchmark", "shorts", "all"], default="benchmark")
    parser.add_argument("--target-shorts", type=int, default=72)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    all_vids = discover_videos()
    if args.slice == "benchmark":
        targets = select_benchmark_videos(all_vids, target_shorts=args.target_shorts)
    elif args.slice == "shorts":
        targets = [v for v in all_vids if v.kind == "short"]
    else:
        targets = all_vids

    conn = sqlite3.connect(args.db, timeout=30.0)
    t0 = time.time()
    total_segs = 0
    try:
        ensure_omo_schema(conn)
        already_indexed = {
            r[0] for r in conn.execute("SELECT video_id FROM videos").fetchall()
        }

        todo = [v for v in targets if args.force or v.video_id not in already_indexed]
        print(
            f"Slice='{args.slice}': {len(targets)} target videos "
            f"(shorts={sum(v.kind=='short' for v in targets)}, "
            f"videos={sum(v.kind=='video' for v in targets)}, "
            f"streams={sum(v.kind=='stream' for v in targets)}), "
            f"todo={len(todo)}",
            flush=True,
        )

        todo_shorts = [v for v in todo if v.kind == "short"]
        todo_long = [v for v in todo if v.kind != "short"]
        done_cnt = 0

        if todo_shorts:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                futs = {pool.submit(ingest_one_media, m, args.force): m for m in todo_shorts}
                for fut in concurrent.futures.as_completed(futs):
                    m_target = futs[fut]
                    try:
                        meta, segs, vlms = fut.result()
                        sids = upsert_video_and_segments(conn, meta, segs, vlms)
                        total_segs += len(sids)
                        done_cnt += 1
                        if done_cnt % 12 == 0 or done_cnt == len(todo_shorts):
                            print(
                                f"  [{done_cnt}/{len(todo)}] shorts ingested ({done_cnt/max(0.1, time.time()-t0):.2f} vids/s) | latest: {meta.clean_title[:50]}",
                                flush=True,
                            )
                    except Exception as e:
                        print(f"  ERROR ingesting short {m_target.video_id}: {e}", flush=True)

        for meta in todo_long:
            vt0 = time.time()
            try:
                _, segs, vlms = ingest_one_media(meta, force=args.force)
                sids = upsert_video_and_segments(conn, meta, segs, vlms)
                total_segs += len(sids)
                done_cnt += 1
                print(
                    f"  [{done_cnt}/{len(todo)}] {meta.kind:6s} {meta.video_id} ({meta.duration_s:6.1f}s -> {len(sids):3d} segs in {time.time()-vt0:5.1f}s) | {meta.clean_title[:55]}",
                    flush=True,
                )
            except Exception as e:
                print(f"  ERROR ingesting {meta.video_id}: {e}", flush=True)

        rebuild_omo_fts(conn)
        v_cnt = conn.execute("SELECT count(*) FROM videos").fetchone()[0]
        s_cnt = conn.execute("SELECT count(*) FROM segments").fetchone()[0]
        print(f"Ingestion complete in {time.time()-t0:.1f}s: {v_cnt} videos, {s_cnt} segments in {args.db}", flush=True)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
