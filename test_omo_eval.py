#!/usr/bin/env python3
"""
OmniEVIE-4B Multi-Regime Evaluation Harness for @omoimei Video Search.

Evaluates OmniEVIE-4B across:
  Modes  : 'hybrid' (ST-HAC + Gated FTS5), 'dense' (ST-HAC only), 'no_vlm', 'visual_only', 'text_only'
  Scopes :
    1. 'shorts_only'  (Only Shorts indexed)
    2. 'full_corpus'  (Shorts + Edited Videos + Stream VODs indexed, including mid-video timestamp accuracy)

Historical multi-model bake-off metrics (comparing OmniEVIE-4B vs Qwen3-VL-Embedding-8B
and EmbeddingGemma 2) are preserved in BENCHMARK_RESULTS.md and benchmark_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from omo_index import (
    OmoHybridSearchEngine,
    copy_metadata_db,
    embed_pending_segments,
)
from omo_media import WORKSPACE_DIR

DEFAULT_BASE_DB = WORKSPACE_DIR / "omo_base_meta.db"
DEFAULT_EVAL_DB = WORKSPACE_DIR / "omo_eval_omnievie.db"
DEFAULT_EVAL_JSON = WORKSPACE_DIR / "omo_eval_set.json"


def precompute_queries(engine: OmoHybridSearchEngine, queries: list[str]) -> tuple[dict, float]:
    cache = {}
    t0 = time.time()
    unique_q = sorted(set(queries))
    for q in unique_q:
        cache[q] = engine.evie_client.encode_query(q)
    avg_ms = ((time.time() - t0) * 1000.0) / max(1, len(unique_q))
    return cache, avg_ms


def evaluate_query_set(
    engine: OmoHybridSearchEngine,
    eval_items: list[dict],
    q_cache: dict,
    allowed_kinds: set[str] | None,
    use_fts: bool = True,
    modality_filter: str | None = None,
    ts_tol_before: float = 25.0,
    ts_tol_after: float = 20.0,
) -> dict:
    records = []
    ts_records = []

    for item in eval_items:
        q_str = item["query"]
        acceptable = set(item["target_ids"]) | set(item.get("also_accept_ids") or [])
        ts_range = item.get("target_time_range")
        ts_vid = item["target_ids"][0] if item.get("target_ids") else None

        hits = engine.search(
            q_str,
            n=20,
            allowed_kinds=allowed_kinds,
            use_fts=use_fts,
            modality_filter=modality_filter,
            max_per_video=3,
            precomputed_query=q_cache.get(q_str),
        )

        rank = 0
        for idx, h in enumerate(hits, start=1):
            if h["video_id"] in acceptable:
                rank = idx
                break

        rec = {
            "query": q_str,
            "category": item.get("category", "general"),
            "target_regime": item.get("target_regime", "short"),
            "rank": rank,
            "top1": hits[0] if hits else None,
        }
        records.append(rec)

        if ts_range and ts_vid and (allowed_kinds is None or "video" in allowed_kinds or "stream" in allowed_kinds):
            lo_s, hi_s = float(ts_range[0]) - ts_tol_before, float(ts_range[1]) + ts_tol_after
            ts_rank = 0
            for idx, h in enumerate(hits, start=1):
                if h["video_id"] == ts_vid:
                    t_pred = float(h["timestamp_s"])
                    if lo_s <= t_pred <= hi_s:
                        ts_rank = idx
                        break
            rec["ts_rank"] = ts_rank
            ts_records.append(rec)

    def _agg(recs: list[dict], key: str = "rank") -> dict:
        n = len(recs)
        if n == 0:
            return {"n": 0, "hit@1": 0.0, "hit@5": 0.0, "mrr": 0.0}
        h1 = sum(1 for r in recs if r[key] == 1) / n
        h5 = sum(1 for r in recs if 1 <= r[key] <= 5) / n
        mrr = sum((1.0 / r[key]) if r[key] > 0 else 0.0 for r in recs) / n
        return {"n": n, "hit@1": h1, "hit@5": h5, "mrr": mrr}

    by_cat = defaultdict(list)
    by_regime = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
        by_regime[r["target_regime"]].append(r)

    return {
        "overall": _agg(records),
        "timestamp_loc": _agg(ts_records, key="ts_rank"),
        "by_category": {k: _agg(v) for k, v in sorted(by_cat.items())},
        "by_regime": {k: _agg(v) for k, v in sorted(by_regime.items())},
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Run @omoimei OmniEVIE-4B retrieval benchmark.")
    parser.add_argument("--db", default=str(DEFAULT_EVAL_DB))
    parser.add_argument("--base-db", default=str(DEFAULT_BASE_DB))
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_JSON))
    parser.add_argument("--build-db", action="store_true", help="Clone base-db (if needed) and embed pending segments")
    parser.add_argument("--force-embed", action="store_true")
    parser.add_argument("--show-misses", type=int, default=8)
    args = parser.parse_args()

    db_p = Path(args.db)
    base_db = Path(args.base_db)
    if args.build_db:
        if args.force_embed or not db_p.exists():
            copy_metadata_db(base_db, db_p)
        print("Embedding segments with OmniEVIE-4B:", embed_pending_segments(db_p, force=args.force_embed), flush=True)

    eval_data = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))
    queries_list = eval_data["queries"]
    short_target_queries = [q for q in queries_list if q.get("target_regime") == "short"]

    engine = OmoHybridSearchEngine(db_p)
    q_cache, avg_q_ms = precompute_queries(engine, [q["query"] for q in queries_list])
    print(f"\n==================== OmniEVIE-4B (avg query encode: {avg_q_ms:.1f} ms) ====================")

    configs = [
        ("shorts_index__shorts_queries__hybrid", short_target_queries, {"short"}, True, None),
        ("shorts_index__shorts_queries__no_vlm", short_target_queries, {"short"}, True, "no_vlm"),
        ("shorts_index__shorts_queries__dense", short_target_queries, {"short"}, False, None),
        ("shorts_index__shorts_queries__visual", short_target_queries, {"short"}, False, "visual_only"),
        ("shorts_index__all_queries__hybrid", queries_list, {"short"}, True, None),
        ("full_index__shorts_queries__hybrid", short_target_queries, None, True, None),
        ("full_index__all_queries__visual", queries_list, None, False, "visual_only"),
        ("full_index__all_queries__no_vlm_dense", queries_list, None, False, "no_vlm"),
        ("full_index__all_queries__no_vlm_hyb", queries_list, None, True, "no_vlm"),
        ("full_index__all_queries__text", queries_list, None, False, "text_only"),
        ("full_index__all_queries__dense", queries_list, None, False, None),
        ("full_index__all_queries__hybrid", queries_list, None, True, None),
    ]

    for run_name, q_subset, kinds, use_fts, mod_filt in configs:
        ev = evaluate_query_set(
            engine,
            q_subset,
            q_cache,
            allowed_kinds=kinds,
            use_fts=use_fts,
            modality_filter=mod_filt,
        )
        ov = ev["overall"]
        ts = ev["timestamp_loc"]
        ts_str = f" | TS@1={ts['hit@1']*100:5.1f}% TS@5={ts['hit@5']*100:5.1f}% (n={ts['n']})" if ts["n"] > 0 else ""
        print(
            f"  {run_name:38s} -> Hit@1={ov['hit@1']*100:5.1f}% | Hit@5={ov['hit@5']*100:5.1f}% | MRR={ov['mrr']:.4f} (n={ov['n']}){ts_str}"
        )


if __name__ == "__main__":
    main()
