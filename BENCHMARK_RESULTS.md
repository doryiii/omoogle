# `@omoimei` Video Semantic Search — Benchmark & Architecture Report

Comprehensive evaluation of **Shorts-Only vs. Full-Channel (`Shorts + Edited Videos + Multi-Hour Stream VODs`)** semantic retrieval, mid-video timestamp localization, and VLM field ablations across **`EmbeddingGemma 2`**, **`Qwen3-VL-Embedding-8B`**, and **`Tencent/OmniEVIE-4B`** (December 2026).

---

## 1. Corpus & Zero-VLM-Leakage Evaluation Methodology

* **Evaluated Multi-Regime Corpus ([`omo_base_meta.db`](omo_base_meta.db)):** **85 real `@omoimei` videos (`452` speech- & scene-aligned segments, ~4.1 hours of footage)**:
  1. **`72` YouTube Shorts (`<76s` each, `72` segments):** Heavy natural hard-negative overlap (`30+` competing `#thinkpad` Shorts, `15+` `#android`/`#iphone` budget phone Shorts, `15+` `#linux` distro Shorts, plus MacBooks, GPUs, Hackintosh, karaoke, and cooking).
  2. **`10` Edited Long-Form Videos (`1.4m – 19.5m`, `108` segments):** *The Most Popular Thinkpad Mod. But Im Drunk* (`sd_gmDoO4tk`), *How To Clean Your Thinkpad! (and make pizza?)* (`WRviGXwe65I`), *Types of Thinkpad Owners Explained* (`mcoUZdhohig`), *Best Budget Laptop Setups* (`nwfCF5k3HXE`), *Running a Modded Minecraft Server on a PENTIUM?* (`Kf0QcpQDdHk`), *Arch Linux Sucks* (`ojSUmwuGX10`), *3 Years of Linux Advice* (`UZTlMM9gydM`), *Gardevoir Evolution* (`0IxFdAACCIg`), *Milo Cooking* (`XnzGjStHznM`), and *Crashes Car Talking About Macs* (`RBKJdhTJl9M`).
  3. **`3` Livestream VODs (`15m – 120.2m`, `272` segments):** *ITS TIME TO COOK JESSIE!* (`inp_1MUYsJE`, full 2-hour cooking & chatting stream) and two *Pokemon Platinum* runthrough streams (`Vt4XMu7DaYY`, `vJXqBqzKIPo`).
* **Benchmark Query Set ([`omo_eval_set.json`](omo_eval_set.json)):** **96 human search queries** (`44` targeting Shorts, `36` targeting Edited Videos, `16` targeting Stream VODs; `49` queries carry ground-truth `target_time_range` intervals in seconds).
  * **Zero VLM Leakage:** All 96 queries were authored exclusively from `crispasr` transcripts, filenames, and direct visual inspection of raw video frames — never reading `Gemma-4` VLM descriptions.
  * **5 Query Categories:**
    * `broad_topic` (`4`): Including the 4 motivating queries (`"cheap phones"`, `"thinkpad mod"`, `"pokemon"`, plus `"hosting modded minecraft server on a pentium laptop"`).
    * `visual_prop` (`10`): Purely or primarily visual gags/scenes (`"linux blahaj"`, `"making pizza with potato chips and tabasco"`, `"red honda civic hatchback at intersection"`, `"flashing thinkpad ec bios blue screen"`, `"frying golden hash browns in pan with fork"`).
    * `model_ocr` (`25`): Hardware/software identifiers & ASR homophone traps (`"gentoo void linux..."`, `"nmb chicony alps keyboard fru"`, `"sony xperia xz2 compact"`, `"windows 10 iot enterprise ltsc 2032"`).
    * `spoken_quote` (`37`): Mid-video quotes & deep stream tangents (`"subaru wrx sti vs mitsubishi lancer evo"` at `57m`, `"pigs are like 400 pound dogs"` at `68m`, `"rtx 4090 costs more than a toyota corolla"`).
    * `hard_paraphrase_typo` (`20`): Zero-literal-overlap paraphrases, community slang, and typos (`"ikea shark plushie linux laptop"`, `"gpu more expensive than a used sedan"`, `"red rubber keyboard nipple cursor"`, `"farm hogs are basically giant canines"`, `"thinpkad t430 classic keybaord mod"`).

---

## 2. Question 1: How Well Does Indexing *Just Shorts* Work vs. `Shorts + Videos + Streams`?

| Index Scope & Query Subset | `EmbeddingGemma 2` (Hit@1 / Hit@5 / MRR) | `Qwen3-VL-8B` (Hit@1 / Hit@5 / MRR) | `OmniEVIE-4B` (Hit@1 / Hit@5 / MRR) |
| :--- | :---: | :---: | :---: |
| **Shorts-Only Index → Shorts Queries (`n=44`, No VLM)** | 93.2% / 100.0% / 0.9564 | 95.5% / 100.0% / 0.9735 | **97.7% / 100.0% / 0.9886** |
| **Shorts-Only Index → Shorts Queries (`n=44`, Full Hybrid)** | 97.7% / 100.0% / 0.9818 | **100.0% / 100.0% / 1.0000** | **100.0% / 100.0% / 1.0000** |
| **Full Corpus (`452` segs) → Shorts Queries (`n=44`, Full Hybrid)** | **100.0% / 100.0% / 1.0000** | **100.0% / 100.0% / 1.0000** | **100.0% / 100.0% / 1.0000** |
| **Shorts-Only Index → All Channel Queries (`n=96`)** | 52.1% / 55.2% / 0.5285 | **54.2% / 55.2% / 0.5451** | 53.1% / 55.2% / 0.5399 |
| **Full Corpus (`452` segs) → All Channel Queries (`n=96`)** | 99.0% / **100.0%** / 0.9948 | **100.0% / 100.0% / 1.0000** | **100.0% / 100.0% / 1.0000** |

### Key Takeaways on Shorts-Only vs. Full-Channel Indexing:
1. **Shorts-only retrieval is razor-sharp for topics covered in Shorts:** Even with 30+ competing ThinkPad Shorts and 15+ budget-phone Shorts, `OmniEVIE-4B` and `Qwen3-VL-8B` hit **`100.0% Hit@1`** (`97.7%` for `OmniEVIE-4B` even *without* `Gemma-4` VLM!).
2. **Adding Long-Form Videos + 2-Hour Stream VODs causes zero distraction on Shorts queries:** All 3 models maintain **`100.0% Hit@1 / 100.0% Hit@5`** on the 44 Shorts queries after adding 380 long-form and stream segments.
3. **Why Shorts-Only caps out at `55.2% Hit@5` across realistic channel queries:**
   * Shorts-only *does* answer ~25% of edited-video queries when `@omoimei` posted a companion teaser Short (e.g. `"thinkpad mod"` hits Short `35uUJaaiF9U`, `"milo"` hits Short `KirICfbtH3I`, `"minecraft server"` hits Short `leuci2joG9U`).
   * However, **`100%` of stream moments (`0/16`) and `75%` of edited-video moments (`27/36`) have no Short equivalent** — including `"linux blahaj"`, `"pokemon"` / `"gardevoir"`, `"making pizza with potato chips"`, `"x330 16x10 screen mod"`, `"mystical agriculture crash"`, and `"subaru wrx sti vs evo"`.

---

## 3. Question 2: Model & Modality Bake-Off (`Full Corpus`, `n=96` Queries, `n=49` Mid-Video Timestamps)

`TS@1` / `TS@5` measure whether the top-1 / top-5 returned `?t=...` timestamp lands directly inside the ground-truth `[t_start - 25s, t_end + 20s]` window of the target video or 2-hour stream.

| Retrieval Mode (Full 452-Segment Corpus) | `EmbeddingGemma 2` (Hit@1 / Hit@5 / TS@1 / TS@5) | `Qwen3-VL-8B` (Hit@1 / Hit@5 / TS@1 / TS@5) | `OmniEVIE-4B` (Hit@1 / Hit@5 / TS@1 / TS@5) |
| :--- | :---: | :---: | :---: |
| **`Visual-Only`** *(Frames only, zero ASR, zero VLM)* | 47.9% / 62.5% / 26.5% / 44.9% | **66.7%** / 85.4% / 30.6% / 57.1% | 64.6% / **89.6% / 32.7% / 59.2%** |
| **`No-VLM Dense`** *(Frames + Raw `crispasr` only, no FTS5)* | 90.6% / 94.8% / 65.3% / 83.7% | **95.8%** / 99.0% / 77.6% / **95.9%** | **95.8% / 100.0% / 79.6% / 95.9%** |
| **`No-VLM Hybrid`** *(Frames + Raw `crispasr` + Gated FTS5)* | 94.8% / 99.0% / 79.6% / 93.9% | 95.8% / 99.0% / 79.6% / 95.9% | **97.9% / 100.0% / 85.7% / 98.0%** |
| **`Text-Only`** *(`crispasr` + `Gemma-4` VLM JSON, no frame vecs)* | 94.8% / 100.0% / 79.6% / 98.0% | 97.9% / 100.0% / 85.7% / 100.0% | **99.0% / 100.0% / 87.8% / 100.0%** |
| **`Full MultiVec Dense`** *(Frames + `crispasr` + `Gemma-4` VLM, no FTS5)* | 93.8% / 99.0% / 75.5% / 95.9% | **99.0% / 100.0% / 87.8% / 100.0%** | 96.9% / **100.0%** / 83.7% / **100.0%** |
| **`Full Production Hybrid`** *(MultiVec + `Gemma-4` VLM + Gated FTS5)* | 99.0% / **100.0%** / 79.6% / **100.0%** | **100.0% / 100.0%** / 83.7% / **100.0%** | **100.0% / 100.0% / 85.7% / 100.0%** |

### Category Breakdown Without VLM (`No-VLM Hybrid`: Frames + Raw `crispasr` + FTS5)
| Query Category (`N`) | `EmbeddingGemma 2` (Hit@1 / Hit@5) | `Qwen3-VL-8B` (Hit@1 / Hit@5) | `OmniEVIE-4B` (Hit@1 / Hit@5) |
| :--- | :---: | :---: | :---: |
| `hard_paraphrase_typo` (`20`) | 85.0% / 100.0% | 95.0% / 100.0% | **100.0% / 100.0%** |
| `visual_prop` (`10`) | **90.0%** / 90.0% | 80.0% / 90.0% | **90.0% / 100.0%** |
| `model_ocr` (`25`) | **96.0% / 100.0%** | **96.0% / 100.0%** | **96.0% / 100.0%** |
| `spoken_quote` (`37`) | **100.0% / 100.0%** | **100.0% / 100.0%** | **100.0% / 100.0%** |
| `broad_topic` (`4`) | **100.0% / 100.0%** | **100.0% / 100.0%** | **100.0% / 100.0%** |

### Diagnostic Case Study: Why `"linux blahaj"` & `"gentoo void linux"` Needed Multimodal Fusion
In *Types of Thinkpad Owners Explained* (`mcoUZdhohig`, `02:46–03:18`, *"The :3 Owner"*):
* **ASR Homophone Failure:** `crispasr` transcribed spoken `"Gentoo"` as `"Gen 2"` (`[186.1] Gen 2`) and spoken `"Blåhaj"` as `"blow-high"` (`[194.1] a blow-high or two`), so pure ASR text search had **zero** lexical signal for `"blahaj"` or `"gentoo"`.
* **Tail Visual Gag:** The Blåhaj shark plushie flashed on screen at `t=196.0s` — `1.1s` *after* the final spoken word ended (`194.9s`). Extending final segment boundaries to `duration_s` + preserving high-novelty dHash cuts allowed **both** `OmniEVIE-4B` ST-HAC video clusters and `Gemma-4-31B` contact-sheet analysis to anchor `"linux blahaj"` and `"ikea shark plushie linux laptop"` at `#1` (`youtu.be/mcoUZdhohig?t=180`).

---

## 4. Latency, Storage Footprint & Throughput (DGX Spark GB10 + Local `crispasr`)

| Model Backend | Endpoint | Vector Payload (452 segs) | Full SQLite DB | Index Load | Query Latency | Embed Throughput (452 segs) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`OmniEVIE-4B`** *(Production Default)* | `dgx:8092` | **9.94 MiB** *(1,351 ST-HAC `int8` records)* | 18.77 MiB | **72–99 ms** | **~90 ms** *(with `flash-attn` + `fla` + `causal-conv1d`)* | **6m 06s** (`1.23 seg/s` pre-kernel-opt; ~`298 ms`/8-frame clip post-opt) |
| **`Qwen3-VL-Embedding-8B`** (`Q6_K`) | `dgx:8093` | 19.23 MiB *(2,461 `4096D` FP16 vecs)* | 27.74 MiB | ~175–270 ms | ~46 ms | 9m 26s (`0.80 seg/s`, 4 frames/seg) |
| **`EmbeddingGemma 2`** (`BF16`, 440M) | `dgx:8091` | **3.60 MiB** *(2,461 `768D` FP16 vecs)* | 12.33 MiB | **59 ms** | **6.9 ms** | **4m 56s** (`1.53 seg/s`, 4 frames/seg) |

---

## 5. Reproducing Evaluations

```bash
# Run full 96-query evaluation across all 3 model DBs
python3 test_omo_eval.py --show-misses 10

# Run unit & integration test suite
python3 test_omo_bot_unit.py -v

# Preview exact Discord /omo reply from CLI
python3 omo_bot.py --cli-query "linux blahaj"
python3 omo_bot.py --cli-query "subaru wrx sti vs evo"
```
