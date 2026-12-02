# Fragmentation & Vocabulary Allocation Hypothesis Tests

Branch: `exp/tokenizer-fragmentation-hypotheses`
Training split (held fixed across all controlled runs): `data/processed/train.jsonl` (563,476 rows, SHA-256 `bda48c83…`).
Final test splits (`test.jsonl`, `extra-test.jsonl`) were **never touched**.

## Validation sets used

1. **`frozen`** (`data/processed/validation.jsonl`, 14,779 rows, 240,495 words) — in-domain frozen split with separate `bangla`, `banglish`, `english`, and `code-mixed` buckets.
2. **`extra`** (`data/processed/expanded-v2/extra-validation.jsonl`, 50,253 rows, 2,049,206 words) — independent second validation split (Wikipedia EN/BN, Pralekha, Wikivoyage BN, Wikibooks BN).
3. **`reviews`** (10,000 unseen-source BanglishRev e-commerce reviews, 127,947 words, sampled identically to `benchmarks/compare_popular.py`, seed `20261110`) — completely unseen-source out-of-domain validation set (`bengali`, `latin`, `mixed`).

All token-per-word figures below are **sequence tokens per word including spaces** (`sequence_tokens_per_word_including_spaces`), unless noted otherwise.

---

## 0. Baseline Diagnostics & Vocab Audit

| Model | `frozen` TOTAL | `extra` TOTAL (`bn` / `en`) | `reviews` TOTAL (`bn` / `lat` / `mix`) | Unfused space rate |
|---|---:|---:|---:|---:|
| `bn-bpe-58k` (bundled, v0.5.0) | 1.3767 | 1.6672 (1.4442 / 1.7751) | 1.3708 (1.3619 / 1.3719 / 1.4032) | +0.0001 to +0.0043 |
| `base32k_f58k` (controlled baseline on `train.jsonl`) | 1.3729 | 1.6613 (1.4371 / 1.7698) | 1.3794 (1.3809 / 1.3725 / 1.4184) | +0.0001 to +0.0043 |

Key baseline findings:
- **Unfused spaces are near zero** (`+0.0003` on `frozen`, `+0.0005` on `extra`, `+0.0014` on `reviews`): over 99.6% of spaces are fused at `32k + 25.9k`.
- **Second validation set (`extra`) exposes English domain gap:** `frozen` English (Tatoeba short sentences) is `1.1210` tok/word, whereas `extra` English (Wikipedia paragraphs) is **`1.7751` tok/word**.
- **Punctuation-glued vocab slots:** `4,230 / 31,740` (**13.33%**) of `bn-bpe-58k` base pieces glue punctuation onto letters (`'e.'`, `'েন।'`, `'ছে।'`, `'হয়।'`, `'ing.'`).

---

## 1. Hypothesis A: Base vs. Space-Fusion Budget Sweep (Fixed 57,925 Total)

Controlled on `data/processed/train.jsonl` with default 40/25/25/10 mixture, fused via `bntok fuse -budget 57925`:

### `frozen` validation (240,495 words)

| Config | TOTAL | `bangla` | `banglish` | `code-mixed` | `english` | `unfused_sp` |
|---|---:|---:|---:|---:|---:|---:|
| 24k base + 33.9k fuse | 1.4376 | 1.4950 | 1.4146 | 1.4701 | 1.1571 | +0.0002 |
| 32k base + 25.9k fuse (baseline) | 1.3729 | 1.4226 | 1.3556 | 1.3974 | 1.1210 | +0.0003 |
| **34k base + 23.9k fuse** | **1.3643** | 1.4126 | **1.3480** | 1.4009 | **1.1171** | +0.0040 |
| **36k base + 21.9k fuse** | **1.3635** | 1.4066 | 1.3494 | 1.4182 | 1.1384 | +0.0147 |
| 38k base + 19.9k fuse | 1.3691 | **1.4059** | 1.3603 | 1.4404 | 1.1641 | +0.0295 |
| 40k base + 17.9k fuse | 1.3779 | 1.4089 | 1.3759 | 1.4587 | 1.1840 | +0.0473 |
| 46k base + 11.9k fuse | 1.4239 | 1.4519 | 1.4277 | 1.5057 | 1.2287 | +0.1158 |
| 48k base + 9.9k fuse | 1.4473 | 1.4763 | 1.4504 | 1.5225 | 1.2484 | +0.1455 |
| 52k base + 5.9k fuse | 1.5191 | 1.5521 | 1.5202 | 1.5927 | 1.3023 | +0.2303 |
| 55k base + 2.9k fuse | 1.6250 | 1.6624 | 1.6256 | 1.6802 | 1.3841 | +0.3444 |
| 57.9k base + 0 fuse | 2.2116 | 2.2744 | 2.1852 | 2.2313 | 1.9109 | +0.9385 |

### `extra` validation (2,049,206 words) and `reviews` (127,947 words)

| Config | `extra` TOTAL | `extra` `bangla` | `extra` `english` | `extra` `unfused_sp` | `reviews` TOTAL | `reviews` `bengali` | `reviews` `latin` | `reviews` `mixed` | `reviews` `unfused_sp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24k + 33.9k fuse | 1.7513 | 1.5158 | 1.8652 | +0.0003 | 1.4594 | 1.4790 | 1.4382 | 1.5122 | +0.0013 |
| 32k + 25.9k fuse (baseline) | 1.6613 | 1.4371 | 1.7698 | +0.0005 | **1.3794** | 1.3809 | **1.3725** | **1.4184** | +0.0014 |
| **34k + 23.9k fuse** | **1.6529** | 1.4238 | **1.7638** | +0.0121 | 1.3800 | **1.3774** | 1.3754 | 1.4217 | +0.0127 |
| 36k + 21.9k fuse | 1.6694 | 1.4137 | 1.7930 | +0.0459 | 1.3984 | 1.3934 | 1.3952 | 1.4422 | +0.0401 |
| 38k + 19.9k fuse | 1.7072 | 1.4076 | 1.8522 | +0.0976 | 1.4183 | 1.4077 | 1.4189 | 1.4613 | +0.0688 |
| 40k + 17.9k fuse | 1.7345 | **1.4071** | 1.8928 | +0.1389 | 1.4472 | 1.4424 | 1.4432 | 1.4940 | +0.1093 |
| 57.9k + 0 fuse | 2.4870 | 2.2944 | 2.5801 | +0.9755 | 2.2059 | 2.2140 | 2.1896 | 2.2771 | +0.9218 |

**Takeaway:**
- **Partially refuted (sharp cliff above 34k):** Trading fusion slots for base subwords only helps slightly in the narrow `32k → 34k` window (`-0.6%` on `frozen` and `-0.5%` on `extra`, flat on `reviews`). Above `34k`, the fusion budget drops below the number of word-initial base pieces, so `unfused_sp` jumps rapidly (`+0.04` to `+0.34` tok/word) and erases all base-subword gains.
- **Architectural revelation:** Pure unfused `57.9k` BPE has word-internal fertility (`TOTAL - unfused_sp`) of **`1.2731`** on `frozen` and **`1.2841`** on `reviews`—nearly **`-0.10` tok/word** better than `32k + 25.9k` fusion. The post-hoc space-duplication architecture is paying ~25k IDs for duplicate copies of word-initial tokens.

---

## 2. Hypothesis B: Mixture Rebalancing (32k Base -> 57,925 Fused)

| Mixture (`bn/en/bl/cm`) | `frozen` TOTAL | `bn` | `bl` | `cm` | `en` | `extra` TOTAL (`bn` / `en`) | `reviews` TOTAL (`bn` / `lat` / `mix`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `40/25/25/10` (default) | 1.3729 | 1.4226 | 1.3556 | 1.3974 | 1.1210 | 1.6613 (1.4371 / 1.7698) | 1.3794 (1.3809 / 1.3725 / 1.4184) |
| `50/20/20/10` (`bn+10`) | **1.3686** | **1.3989** | 1.3800 | 1.4078 | 1.1361 | 1.6630 (**1.4103** / 1.7853) | 1.3872 (**1.3651** / 1.3988 / **1.4093**) |
| `35/20/35/10` (`bl+10`) | 1.3749 | 1.4400 | **1.3271** | **1.3880** | 1.1345 | 1.6776 (1.4568 / 1.7845) | 1.3840 (1.4007 / 1.3650 / 1.4345) |
| `35/35/20/10` (`en+10`) | 1.3818 | 1.4334 | 1.3698 | 1.4043 | **1.1000** | **1.6517** (1.4490 / **1.7498**) | **1.3767** (1.3868 / **1.3630** / 1.4219) |
| `35/20/25/20` (`cm+10`) | 1.3888 | 1.4487 | 1.3526 | 1.3984 | 1.1415 | 1.6952 (1.4675 / 1.8054) | 1.3914 (1.4027 / 1.3770 / 1.4359) |
| `25/25/25/25` (balanced) | 1.4146 | 1.4980 | 1.3484 | 1.3974 | 1.1278 | 1.7092 (1.5230 / 1.7992) | 1.4045 (1.4403 / 1.3718 / 1.4610) |

**Takeaway:**
- Pure zero-sum trade-off: +10% weight cuts that bucket by `~1.5–2.1%` at the expense of the other buckets.
- Upweighting `code-mixed` (`cm+10` or `balanced`) hurts all three validation sets because the `code-mixed` training bucket has only 4,709 sentences.
- The existing default `40/25/25/10` is already near the Pareto frontier across all three validation sets.

---

## 3. Hypothesis C: Shortest-Path DP Oracle & Equal-Data Unigram

Measured with `go run ./benchmarks/hypotheses/diagnose`:

| Validation Set | Model | Actual TPW | Oracle TPW | Merge-Order Gap | Base Util | Fuse Util |
|---|---|---:|---:|---:|---:|---:|
| `frozen` | `bn-bpe-58k` (bundled) | 1.3767 | 1.3632 | +0.0135 (0.98%) | 38.8% | 74.1% |
| `frozen` | BPE 32k + 25.9k fuse | **1.3729** | 1.3595 | +0.0134 (0.98%) | 38.7% | 74.9% |
| `frozen` | Unigram 32k + 25.9k sim-fuse | 1.4280 | 1.4191 | +0.0089 (0.62%) | 43.8% | 69.5% |
| `extra` | `bn-bpe-58k` (bundled) | 1.6672 | 1.6339 | +0.0333 (2.00%) | 55.6% | 69.8% |
| `extra` | BPE 32k + 25.9k fuse | **1.6613** | 1.6286 | +0.0328 (1.97%) | 55.7% | 70.7% |
| `extra` | Unigram 32k + 25.9k sim-fuse | 1.6920 | 1.6668 | +0.0251 (1.49%) | 64.5% | 70.2% |
| `reviews` | `bn-bpe-58k` (bundled) | 1.3708 | 1.3597 | +0.0111 (0.81%) | 17.7% | 32.7% |
| `reviews` | BPE 32k + 25.9k fuse | **1.3794** | 1.3680 | +0.0114 (0.83%) | 17.5% | 32.4% |
| `reviews` | Unigram 32k + 25.9k sim-fuse | 1.4413 | 1.4322 | +0.0091 (0.63%) | 18.9% | 34.2% |

**Takeaway:**
- **Merge order is NOT the bottleneck:** Greedy BPE is within **0.8%–1.0%** of the exact shortest-path DP oracle on `frozen` and `reviews` (`1.97%` on `extra`, driven by out-of-domain English Wikipedia).
- **Equal-data BPE beats equal-data Unigram by 3.9%–4.3%** on every bucket of `frozen` and `reviews` (and `1.8%` on `extra`), and also produced cleaner Bangla/Banglish splits on spot-checked inflected words (`অনুভূতি | গুলো` vs `অনুভূ | তি | গুলো`, `bhalo | bashi` vs `bhalo | bash | i`, `delivery | টা` vs `deli | very | টা`).
- **Base vs. Fuse utilization confirms duplication tax:** On `frozen`, **74.9%** of fused IDs are used while only **38.7%** of base IDs are used (because fused word-start IDs shadow their base twins everywhere except sentence start and mid-word).

---

## 4. Architectural Fixes (`Version: 3`) — Controlled Ablation at Fixed 57,925 Vocab

All four v3 models were trained on the **exact same `data/processed/train.jsonl`** with default `40/25/25/10` mixture, `max-piece-runes=13` (1 leading space + 12 runes = same max word length as v2), `64,000` cached chunks, and verified **100% lossless round-trip** across all 75,032 records in all three validation sets:

- **Fix 1 (`v3_leadspace`)**: Native uniform leading-space 58k BPE (`-pretok leadspace`), zero post-hoc space duplication.
- **Fix 1+2 (`v3_pretok`)**: Fix 1 + fast hand-written Unicode script/digit/punctuation pre-tokenizer (`-pretok unicode-v1`).
- **Fix 1+3 (`v3_superbpe`)**: Fix 1 + two-stage SuperBPE (`-stage1-vocab 46000` → `57925`, `-stage2-max-piece-runes 24`).
- **Fix 1+2+3 (`v3_all3`)**: All 3 combined (`-pretok unicode-v1 -stage1-vocab 46000 -stage2-word-only`).

### `frozen` validation (14,779 rows, 240,495 words)

| Model | TOTAL | vs v2 base | Δ Excess (>1.0) | `bangla` | `banglish` | `code-mixed` | `english` | MB/s (1T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bn-bpe-58k` (bundled v2, extra data) | 1.3767 | +0.3% | +1.0% | 1.4287 | 1.3565 | 1.3950 | 1.1211 | 193.4 |
| `v2 baseline` (`32k + 25.9k` fuse) | 1.3729 | 0.0% | 0.0% | 1.4226 | 1.3556 | 1.3974 | 1.1210 | 212.1 |
| **Fix 1: `v3_leadspace`** | **1.3155** | **-4.2%** | **-15.4%** | 1.3581 | 1.3054 | 1.3697 | 1.0799 | 130.8 |
| Fix 1+2: `v3_pretok` | 1.4274 | +4.0% | +14.6% | 1.4658 | 1.4008 | 1.5279 | 1.2723 | 134.1 |
| **Fix 1+3: `v3_superbpe`** | **1.2353** | **-10.0%** | **-36.9%** | **1.2925** | **1.2548** | **1.2882** | **0.8051** | 120.8 |
| **Fix 1+2+3: `v3_all3`** | **1.3338** | **-2.8%** | **-10.5%** | 1.3922 | 1.3271 | 1.4286 | 0.9850 | 116.1 |

### `extra` validation (50,253 rows, 2,049,206 words)

| Model | TOTAL | vs v2 base | Δ Excess (>1.0) | `bangla` | `english` | MB/s (1T) |
|---|---:|---:|---:|---:|---:|---:|
| `bn-bpe-58k` (bundled v2, extra data) | 1.6672 | +0.4% | +0.9% | 1.4442 | 1.7751 | 128.4 |
| `v2 baseline` (`32k + 25.9k` fuse) | 1.6613 | 0.0% | 0.0% | 1.4371 | 1.7698 | 130.8 |
| **Fix 1: `v3_leadspace`** | **1.5724** | **-5.4%** | **-13.4%** | 1.3670 | 1.6718 | 99.8 |
| **Fix 1+2: `v3_pretok`** | **1.6148** | **-2.8%** | **-7.0%** | 1.4438 | 1.6975 | 103.8 |
| **Fix 1+3: `v3_superbpe`** | **1.5325** | **-7.8%** | **-19.5%** | **1.3201** | **1.6353** | 81.3 |
| **Fix 1+2+3: `v3_all3`** | **1.5761** | **-5.1%** | **-12.9%** | 1.3892 | 1.6665 | 83.0 |

### `reviews` unseen BanglishRev validation (10,000 rows, 127,947 words)

| Model | TOTAL | vs v2 base | Δ Excess (>1.0) | `bengali` | `latin` | `mixed` | MB/s (1T) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bn-bpe-58k` (bundled v2, extra data) | 1.3708 | -0.6% | -2.3% | 1.3619 | 1.3719 | 1.4032 | 178.9 |
| `v2 baseline` (`32k + 25.9k` fuse) | 1.3794 | 0.0% | 0.0% | 1.3809 | 1.3725 | 1.4184 | 176.2 |
| **Fix 1: `v3_leadspace`** | **1.3264** | **-3.8%** | **-14.0%** | 1.3283 | 1.3192 | 1.3651 | 119.2 |
| Fix 1+2: `v3_pretok` | 1.4187 | +2.8% | +10.4% | 1.4063 | 1.4230 | 1.4455 | 123.2 |
| **Fix 1+3: `v3_superbpe`** | **1.2695** | **-8.0%** | **-29.0%** | **1.2906** | **1.2457** | **1.3318** | 105.7 |
| **Fix 1+2+3: `v3_all3`** | **1.3431** | **-2.6%** | **-9.6%** | 1.3448 | 1.3340 | 1.3956 | 109.3 |

### Vocabulary Quality Audit

| Model | Total Vocab | Base Pieces | Punctuation-Glued Pieces | Multi-Word Superwords |
|---|---:|---:|---:|---:|
| `v2 baseline` | 57,925 | 31,740 | 4,201 (13.24%) | 0 |
| `v3_leadspace` | 57,925 | 57,665 | 9,419 (16.33%) | 0 |
| `v3_pretok` | 57,925 | 57,665 | **7 (0.01%)** | 0 |
| `v3_superbpe` | 57,925 | 57,665 | 9,866 (17.11%) | 11,698 |
| `v3_all3` | 57,925 | 57,665 | **9 (0.02%)** | 11,760 (5,006 Bangla/mixed + 6,754 Latin) |

---

## 5. `v3_all3` Stage-1 / Stage-2 Split Sweep (Fixed 57,925 Vocab)

Controlled sweep of `-stage1-vocab` (`36k`, `40k`, `44k`, `46k`, `50k`, `57.9k`) with `-pretok unicode-v1 -stage2-max-piece-runes 24 -stage2-word-only`:

| Config | `frozen` TOTAL (`bn` / `bl` / `en`) | `extra` TOTAL (`bn` / `en`) | `reviews` TOTAL (`bn` / `lat` / `mix`) |
|---|---:|---:|---:|
| `v2 baseline` (`32k + 25.9k` fuse) | 1.3729 (1.423 / 1.356 / 1.121) | 1.6613 (1.437 / 1.770) | 1.3794 (1.381 / 1.373 / 1.418) |
| `v3_all3` Stage1=36k (21.9k S2) | 1.3394 (1.402 / 1.332 / 0.968) | 1.6041 (1.402 / 1.702) | 1.3514 (1.348 / 1.346 / 1.402) |
| `v3_all3` Stage1=40k (17.9k S2) | 1.3388 (1.401 / 1.331 / 0.970) | 1.5984 (1.401 / 1.694) | 1.3520 (1.355 / 1.342 / 1.407) |
| `v3_all3` Stage1=44k (13.9k S2) | **1.3335** (1.393 / **1.326** / 0.978) | 1.5847 (1.391 / 1.679) | 1.3449 (1.345 / 1.337 / 1.396) |
| `v3_all3` Stage1=46k (11.9k S2) | 1.3338 (1.392 / 1.327 / 0.985) | 1.5761 (1.389 / 1.667) | **1.3431** (1.345 / **1.334** / 1.396) |
| **`v3_all3` Stage1=50k (7.9k S2)** | 1.3351 (**1.391** / 1.329 / 1.002) | **1.5658** (**1.385** / **1.653**) | 1.3437 (**1.344** / 1.336 / **1.393**) |
| `v3_pretok` Stage1=57.9k (0 S2) | 1.4274 (1.466 / 1.401 / 1.272) | 1.6148 (1.444 / 1.698) | 1.4187 (1.406 / 1.423 / 1.446) |

**Recommended `v3_all3` setting:** **`-pretok unicode-v1 -stage1-vocab 50000 -vocab 57925 -max-piece-runes 13 -stage2-max-piece-runes 24 -stage2-word-only`** (~86% Stage-1 clean subwords + ~14% Stage-2 word-only multi-word superwords). It hits the best Bangla and mixed-script fertility across all three sets and achieves **`-5.8%`** on the 2.05M-word `extra` validation set with `<0.02%` punctuation-glued pieces.

Zero-allocation `wordCache.findBytes` + `appendBPESpaced` lifted single-threaded `v3_all3` throughput on `reviews` from `109.3 → 115.6 MB/s` (`frozen`: `116.1 → 119.4 MB/s`) with byte-for-byte identical token IDs.
