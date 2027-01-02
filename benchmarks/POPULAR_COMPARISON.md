# Bangla tokenizer comparison: banglatok vs tiktoken, BanglaBERT, SentencePiece and BNLP

The current results below were measured on **31 December 2026** on Apple M5 (`arm64`, macOS 27.2.1, Python 3.12.13) with [results/multi-axis-evaluation.json](results/multi-axis-evaluation.json) (`main` `9b86a73`, 15 tokenizers across 7,944 held-out texts) and [results/operations-comparison.json](results/operations-comparison.json) (`main` `b383bb6`, batch encoding, decoding, token counting, early-stop truncation, and retained `x86_64` + NVIDIA L4 GPU pipeline numbers). Six targeted runtime and training optimizations on `main` (`b383bb6` vs `aaab768`) follow right after.

The earlier **2 December 2026 (`v0.6.0`)** baseline on the 10,000-review BanglishRev sample (`79.6 MB/s` single-thread) and the 14,779-record frozen validation split is preserved in the [historical section below](#historical-v060-baseline-2-december-2026).

## Summary of current results (31 December 2026)

- **Compression:** On the 7,944 held-out texts (`1,425,488` UTF-8 bytes across 7 buckets), `bn-bpe-58k` emits **`1.319` tokens/word** at **`100.0%` lossless round-trip** (`0` `<unk>`). That is **4.3%** fewer tokens than same-size SentencePiece BPE (`1.377`), **4.5%** fewer than SentencePiece Unigram (`1.381`), **34.8%** fewer than GPT-4o `o200k_base` (`2.024`), **31.6%** fewer than XLM-R / multilingual-E5 / BGE-M3 (`1.927`), **22.5%** fewer than BanglaBERT (`1.703`, `49.1%` round-trip), and **71.5%** fewer than Qwen3 (`4.621`).
- **Speed:** `bn-bpe-58k` encodes at **`166.4 MB/s`** single-thread, **`178.6 MB/s`** batch-64 (1T), and **`137.2 MB/s`** on long documents (1T) — **3.2x–3.5x** faster than the fastest external tokenizer tested (`SentencePiece Unigram 27,760` at `52.1 / 51.5 MB/s`), **5.1x–11.8x** faster than `tiktoken o200k_base` (`32.4 / 15.2 MB/s`), and **15.8x–25.6x** faster than Hugging Face `tokenizers` backends (`6.5–10.6 MB/s`).
- **Lossless parity:** Both bundled models reproduce `100.0%` of normalized inputs and match their Hugging Face exports on **`7,960/7,960`** checked inputs (`0` mismatches).
- **Where external tokenizers win:** Only lossy `sagorsarker` Bangla-BERT uses fewer tokens/word on `banglish` (`1.208` vs `1.327`, `0.07%` round-trip) and `latin-reviews` (`1.230` vs `1.327`, `0.0%` round-trip). `SentencePiece BPE 27,760` uses less load RAM (`4.7 MiB` vs `16.5 MiB` for `bn-bpe-58k`; `bn-bpe-58k` still uses **3.2x–22.8x** less load RAM than mBERT, MuRIL, `o200k_base`, Qwen3, and XLM-R). On subword BM25 retrieval (unpunctuated MRR@10), external tokenizers edge ahead in 4 of 7 buckets (`+0.004` to `+0.021`), `bn-bpe-58k` leads in 2, and 1 ties.

## Multi-axis evaluation (7,944 held-out texts, Apple M5, 1T, 31 December 2026)

From [results/multi-axis-evaluation.json](results/multi-axis-evaluation.json) (`main` `9b86a73`, package `0.7.0`, `repeats=5`, `batch_size=64`, seed `20261207`, SHA-256 prefix `353fb3cc`). Corpus combines 4,726 frozen test records with 3,218 fresh BanglishRev reviews across 7 buckets (`bangla`: 1,500, `bangla-reviews`: 1,500, `banglish`: 1,500, `code-mixed`: 226, `english`: 1,500, `latin-reviews`: 1,500, `mixed-script`: 218) plus 12 long documents (`181,731` bytes).

| Tokenizer | Vocab | Tokens/word (↓) | Round-trip | Texts w/ UNK | Single MB/s | Batch-64 MB/s | Long MB/s | Load Δ (MiB) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.319** | **100.0%** | **0** | 166.4 | **178.6** | 137.2 | 16.5 | 47.4 |
| **banglatok `bn-bpe-28k`** | 27,760 | 1.477 | **100.0%** | **0** | **172.0** | 176.5 | **147.2** | 13.9 | 44.7 |
| SentencePiece BPE 57,925 *(base corpus)* | 57,925 | 1.377 | 100.0% | 0 | 20.5 | 20.5 | 16.5 | 12.7 | 44.8 |
| SentencePiece Unigram 57,925 *(base corpus)* | 57,925 | 1.381 | 100.0% | 0 | 48.5 | 48.2 | 51.3 | 20.6 | 52.8 |
| SentencePiece Unigram 27,760 *(base corpus)* | 27,760 | 1.510 | 100.0% | 0 | 52.1 | 51.5 | 57.8 | 8.8 | 40.9 |
| SentencePiece BPE 27,760 *(base corpus)* | 27,760 | 1.521 | 100.0% | 0 | 19.4 | 19.3 | 16.1 | **4.7** | **36.9** |
| MuRIL (Google) | 197,258 | 1.553 | 47.9% | 614 | 10.0 | 10.0 | 11.1 | 58.2 | 89.8 |
| Bangla-BERT (sagorsarker) | 101,975 | 1.659 | 0.6% | 5,866 | 7.8 | 7.9 | 9.0 | 34.2 | 68.3 |
| BanglaBERT (csebuetnlp) | 32,000 | 1.703 | 49.1% | 856 | 10.5 | 10.6 | 11.8 | 13.3 | 47.2 |
| BNLP `bn_spm` (SentencePiece) | 50,000 | 1.762 | 84.8% | 784 | 45.2 | 44.9 | 48.9 | 22.0 | 54.0 |
| XLM-R / mE5 / BGE-M3 | 250,002 | 1.927 | 93.5% | 50 | 7.9 | 8.0 | 8.0 | 377.1 | 412.1 |
| tiktoken `o200k_base` (GPT-4o) | 200,019 | 2.024 | 100.0% | 0 | 32.4 | 15.2 | 31.9 | 75.7 | 112.0 |
| mBERT cased | 119,547 | 2.388 | 47.5% | 1,089 | 8.9 | 8.9 | 9.9 | 52.2 | 86.4 |
| Qwen3 | 151,669 | 4.621 | 100.0% | 0 | 6.5 | 6.7 | 6.8 | 123.8 | 159.7 |
| tiktoken `cl100k_base` (GPT-4) | 100,277 | 5.211 | 100.0% | 0 | 20.7 | 12.1 | 20.8 | 39.4 | 73.4 |

### Per-bucket tokens per word (7,944 held-out texts, lower is better)

| Tokenizer | Bangla | Banglish | English | Code-mixed | BN reviews | Latin reviews | Mixed script |
|---|---:|---:|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | **1.355** | 1.327 | **0.999** | **1.437** | **1.333** | 1.327 | **1.411** |
| **banglatok `bn-bpe-28k`** | 1.534 | 1.484 | 1.096 | 1.603 | 1.483 | 1.481 | 1.570 |
| BNLP `bn_spm` (SentencePiece) | 1.361 | 2.692 | 1.831 | 2.159 | 1.390 | 2.150 | 1.563 |
| SentencePiece Unigram 57,925 | 1.377 | 1.342 | 1.347 | 1.486 | 1.390 | 1.392 | 1.463 |
| SentencePiece BPE 57,925 | 1.369 | 1.345 | 1.353 | 1.486 | 1.386 | 1.391 | 1.449 |
| SentencePiece Unigram 27,760 | 1.488 | 1.457 | 1.421 | 1.627 | 1.564 | 1.538 | 1.635 |
| SentencePiece BPE 27,760 | 1.500 | 1.478 | 1.440 | 1.648 | 1.561 | 1.555 | 1.627 |
| tiktoken `o200k_base` | 2.422 | 1.831 | 1.188 | 2.072 | 2.255 | 1.410 | 2.059 |
| tiktoken `cl100k_base` | 7.923 | 2.028 | 1.242 | 4.419 | 7.289 | 1.504 | 6.074 |
| BanglaBERT (csebuetnlp) | 1.436 | 2.330 | 1.751 | 2.005 | 1.339 | 2.096 | 1.537 |
| Bangla-BERT (sagorsarker) | 2.021 | **1.208** | 1.287 | 1.564 | 1.859 | **1.230** | 1.686 |
| MuRIL (Google) | 1.480 | 1.929 | 1.312 | 1.862 | 1.499 | 1.489 | 1.489 |
| mBERT cased | 2.871 | 2.016 | 1.378 | 2.512 | 2.800 | 1.595 | 2.501 |
| XLM-R / mE5 / BGE-M3 | 2.201 | 1.853 | 1.378 | 2.007 | 2.020 | 1.508 | 1.920 |
| Qwen3 | 6.921 | 2.040 | 1.243 | 3.984 | 6.279 | 1.493 | 5.309 |

## Operations and GPU input pipeline (`arm64` vs `x86_64` + `NVIDIA L4`)

[results/operations-comparison.json](results/operations-comparison.json) has the raw measurements. [plot_operations.py](plot_operations.py) draws the summary chart. The Apple M5 column was re-measured on 31 December 2026 on `main` (`b383bb6`, package version `0.7.0`) using `measure_operations.measure()` on the original `24267460` BanglishRev sample so it stays directly comparable to prior runs and the Linux host. (Commit `528f1a1` switched `compare_popular.load_reviews()` from regex scanning to `json.JSONDecoder.raw_decode()`, which drops the truncated trailing item in the 64 MiB prefix and yields a different digest `f951d9ad`.) The Linux and GPU measurements are from 5 December 2026, before `v0.6.3`. The script that took them is not in the repository, so the GPU rows cannot be reproduced from a checkout. Because the two hosts ran different versions, the columns do not isolate the hardware difference.

The Apple M5 suite ran three times, and the published file is the run with the median `bn-bpe-58k` single-call speed. That speed ranged from 134.0 to 144.8 MB/s in the 24 December 2026 15-tokenizer suite and from 161.4 to 161.8 MB/s here (on `main` `b383bb6`; `aaab768` measured 161.7 MB/s on the same day, so the single-call jump from 133.6 MB/s on 24 December reflects changes already present before the six targeted PRs below, notably PR #39).

The benchmark uses the same 10,000 BanglishRev reviews for both bundled models. The reviews have 1,297,966 UTF-8 bytes. The SHA-256 digest of the ordered inputs starts with `24267460`. `bn-bpe-58k` emits 171,483 tokens and `bn-bpe-28k` emits 191,752 tokens. The benchmark takes the median of 10 timed passes after three warmups on each host:

- Apple M5 with 10 `arm64` cores, macOS 27 and Python 3.12.13.
- Linux `x86_64` container with 12 virtual CPUs, `Linux-6.6.159+`, Python 3.13.16, an NVIDIA L4, PyTorch `2.14.1+cu130` and CUDA `13.0`.

The host CPU runs the tokenizer. The `long_docs` test joins consecutive blocks of 100 reviews into 100 documents with 1,307,866 UTF-8 bytes (~13.1 KB per document). It compares full encoding with `encode_batch(..., num_threads=1)` against `tok(long_docs, max_length=64, padding=True, num_threads=1)`. The bounded call stops after encoding 62 content tokens plus `<s>`/`</s>` per document, about 3.6% of the input. Because early-stop truncation skips the remaining ~96.4% of each document, the `long_docs` rows report wall time, `docs/s`, and wall-time speedup rather than dividing full-document bytes by truncated time. For the GPU rows, the benchmark calls `tok(..., max_length=512, padding=True, return_tensors="np")`. It transfers `input_ids` and `attention_mask` with `torch.from_numpy(...).to("cuda")` and finishes with `torch.cuda.synchronize()`. Note that `return_tensors="np"` `tok/s` counts `<s>`/`</s>` special tokens (unlike the `encode` rows), and the operations suite reuses cached, pre-normalized strings.

### `bn-bpe-58k`

| Operation | Apple M5 (`arm64`, 10T) | Linux `x86_64` (12 vCPU) + `NVIDIA L4` |
|---|---:|---:|
| `encode(text)` (1T) | 161.6 MB/s (21.4M tok/s) | 28.3 MB/s (3.7M tok/s) |
| `encode_batch` 64 (1T) | 177.7 MB/s (23.5M tok/s) | 36.8 MB/s (4.9M tok/s) |
| `encode_batch` 1,024 (all threads) | 437.0 MB/s (57.7M tok/s) | 83.4 MB/s (11.0M tok/s) |
| `decode(ids)` (1T) | 242.1 MB/s (32.0M tok/s) | 48.1 MB/s (6.4M tok/s) |
| `decode_batch` 64 (1T) | 399.1 MB/s (52.7M tok/s) | 106.5 MB/s (14.1M tok/s) |
| `decode_batch` 1,024 (all threads) | 477.1 MB/s (63.0M tok/s) | 130.6 MB/s (17.3M tok/s) |
| `count_tokens(text)` (1T) | 199.0 MB/s (26.3M tok/s) | 40.8 MB/s (5.4M tok/s) |
| `count_tokens_batch` 1,024 (all threads) | 840.4 MB/s (111.0M tok/s) | 221.2 MB/s (29.2M tok/s) |
| `long_docs` full `encode_batch` (100 docs, 1T) | 6.02 ms (16.6k docs/s, 217.2 MB/s) | 40.00 ms (2.5k docs/s, 32.7 MB/s) |
| `long_docs` `max_length=64` early stop (100 docs, 1T) | 0.21 ms (470.1k docs/s, 28.3x faster) | 1.53 ms (65.2k docs/s, 26.1x faster) |
| `tok(..., return_tensors="np")` batch 64 (1T) | 172.5 MB/s (25.5M tok/s) | 30.2 MB/s (4.5M tok/s) |
| `tok(..., return_tensors="np")` batch 1,024 (all threads) | 474.6 MB/s (70.0M tok/s) | 54.8 MB/s (8.1M tok/s) |
| Host-to-device transfer only, batch 1,024 (`.to("cuda")` + sync) | Not applicable | 150.1 MB/s (22.1M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 64 (1T) | Not applicable | 22.6 MB/s (3.3M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 1,024 (12T) | Not applicable | 54.4 MB/s (8.0M tok/s) |

### `bn-bpe-28k`

| Operation | Apple M5 (`arm64`, 10T) | Linux `x86_64` (12 vCPU) + `NVIDIA L4` |
|---|---:|---:|
| `encode(text)` (1T) | 157.4 MB/s (23.2M tok/s) | 28.9 MB/s (4.3M tok/s) |
| `encode_batch` 64 (1T) | 173.7 MB/s (25.7M tok/s) | 38.2 MB/s (5.7M tok/s) |
| `encode_batch` 1,024 (all threads) | 427.0 MB/s (63.1M tok/s) | 90.0 MB/s (13.3M tok/s) |
| `decode(ids)` (1T) | 233.4 MB/s (34.5M tok/s) | 48.0 MB/s (7.1M tok/s) |
| `decode_batch` 64 (1T) | 373.6 MB/s (55.2M tok/s) | 103.0 MB/s (15.2M tok/s) |
| `decode_batch` 1,024 (all threads) | 459.8 MB/s (67.9M tok/s) | 130.7 MB/s (19.3M tok/s) |
| `count_tokens(text)` (1T) | 196.3 MB/s (29.0M tok/s) | 40.8 MB/s (6.0M tok/s) |
| `count_tokens_batch` 1,024 (all threads) | 832.2 MB/s (122.9M tok/s) | 230.1 MB/s (34.0M tok/s) |
| `long_docs` full `encode_batch` (100 docs, 1T) | 6.21 ms (16.1k docs/s, 210.7 MB/s) | 39.92 ms (2.5k docs/s, 32.8 MB/s) |
| `long_docs` `max_length=64` early stop (100 docs, 1T) | 0.19 ms (518.2k docs/s, 32.2x faster) | 1.47 ms (68.0k docs/s, 27.2x faster) |
| `tok(..., return_tensors="np")` batch 64 (1T) | 166.4 MB/s (27.1M tok/s) | 34.4 MB/s (5.6M tok/s) |
| `tok(..., return_tensors="np")` batch 1,024 (all threads) | 478.0 MB/s (78.0M tok/s) | 82.5 MB/s (13.5M tok/s) |
| Host-to-device transfer only, batch 1,024 (`.to("cuda")` + sync) | Not applicable | 138.8 MB/s (22.6M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 64 (1T) | Not applicable | 22.2 MB/s (3.6M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 1,024 (12T) | Not applicable | 60.4 MB/s (9.9M tok/s) |

On the Apple M5, `return_tensors="np"` avoids building a Python list for each sequence. It runs about 9% to 12% faster than `encode_batch` for batches of 1,024. With `bn-bpe-58k`, the rates are 474.6 and 437.0 MB/s, respectively. On the 12-vCPU Colab host with an NVIDIA L4, `bn-bpe-58k` runs at 54.4 MB/s with transfer and 54.8 MB/s without transfer for batches of 1,024. `bn-bpe-28k` runs at 60.4 MB/s with transfer and 82.5 MB/s without transfer. Host-to-device transfer alone runs at 138.8 to 150.1 MB/s.

## Targeted improvements on `main` (`b383bb6`, 31 December 2026)

All six targeted performance PRs (#44, #46, #48, #49, #50, #53) were re-measured together on a single merged Apple M5 build (`b383bb6`, CPython 3.12.13, Go 1.27.5) against `aaab768`, using 5 alternating repeats per scenario (median with min–max range). The #46 C4-bn row and #49 1 MB base64 row were subsequently re-measured with fresh string copies (empty UTF-8 cache) and cold fresh 1 MB strings (32 MiB cache flush), respectively. Token IDs matched across all checked inputs, and all Stage-2 training scenarios matched model hashes identically.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-runtime-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-runtime.svg">
    <img alt="Log-scale bar chart of six verified banglatok internal speedups vs v0.7.0 on Apple M5" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-runtime.svg" width="100%">
  </picture>
</p>

| PR | Workload & condition | `aaab768` median (min–max) | `b383bb6` median (min–max) | Speedup |
|---|---|---:|---:|---:|
| #44 | `encode_batch` (9 rows, 1,635 B total, busy Python JSON thread) p50 | 7,535.7 µs (7,529.8–7,537.2) | 6.5 µs (6.3–6.6) | 1,167x |
| #44 | `encode_batch` (9 rows, 1,635 B total, busy Python JSON thread) p99 | 7,580.8 µs (7,568.9–7,587.9) | 31.5 µs (28.8–32.8) | 241x |
| #44 | `tok(9 rows, 1,635 B, padding=True, max_length=128, return_tensors="np")` p50 | 7,557.9 µs (7,537.4–7,565.8) | 14.1 µs (13.7–14.3) | 537x |
| #44 | `tok(9 rows, 1,635 B, padding=True, max_length=128, return_tensors="np")` p99 | 15,122.6 µs (15,113.0–15,132.9) | 45.3 µs (42.5–71.7) | 334x |
| #46 | `tok(1 MB U+09DF text, max_length=128)` | 13.66 ms (13.63–13.82) | 0.233 ms (0.231–0.241) | 58.6x |
| #46 | `tok(1 MB text, NBSP between every word, max_length=128)` | 13.72 ms (13.65–13.77) | 1.51 ms (1.49–1.58) | 9.1x |
| #46 | `tok(400 C4-bn docs, max_length=128, num_threads=1, fresh strings)` | 36.69 ms (36.43–37.03) | 4.45 ms (4.40–4.58) | 8.2x |
| #48 | Streaming decode, 2,000 tokens (naive / window vs `decode_stream()`) | 27.93 ms / 1.36 ms | 0.091 ms (0.089–0.096) | 308x / 15.0x |
| #48 | Streaming decode, 8,000 tokens (naive / window vs `decode_stream()`) | 438.63 ms / 5.31 ms | 0.338 ms (0.330–0.358) | 1,300x / 15.7x |
| #49 | `tok(1 MB base64, no spaces, max_length=128, cold fresh strings)` | 13.66 ms (13.65–13.78) | 0.043 ms (0.036–0.047) | 316x |
| #49 | `tok(1 MB minified JSON, no spaces, max_length=128)` | 6.38 ms (6.20–6.61) | 0.022 ms (0.020–0.024) | 289x |
| #49 | `tok(1 MB CJK, no spaces, max_length=128)` | 12.66 ms (12.45–13.67) | 0.223 ms (0.214–0.242) | 56.8x |
| #50 | Short `encode` beside parallel `count_tokens_batch` (`GOMAXPROCS=4`) p99 | 4,953.9 µs (4,668.9–4,996.5) | 102.0 µs (97.8–103.6) | 48.6x |
| #50 | Short `encode` beside parallel `count_tokens_batch` (`GOMAXPROCS=4`) max | 5,348.3 µs (5,176.3–5,450.4) | 131.7 µs (120.0–140.6) | 40.6x |
| #53 | Stage-2 BPE train `s2_zipf_1000x500_m500` (`GOMAXPROCS=2`) | 1,529.1 ms (1,518.6–1,612.8) | 40.7 ms (38.8–42.3) | 37.6x |
| #53 | Stage-2 BPE train `s2_frac_1000x500_m500` (`GOMAXPROCS=2`) | 1,547.0 ms (1,540.3–1,636.2) | 56.2 ms (54.7–57.4) | 27.5x |
| #53 | Stage-2 BPE train `real_bn_w500_avg370_m500` (`GOMAXPROCS=2`) | 491.6 ms (490.2–521.5) | 19.7 ms (19.5–20.7) | 25.0x |
| #53 | Stage-2 BPE train `real_bn_frac_w500_m500` (`GOMAXPROCS=2`) | 441.0 ms (439.1–464.9) | 22.1 ms (22.0–23.7) | 19.9x |

Notes on trade-offs: #44 only applies up to the 2,048-byte batch GIL-keep limit (and releases the GIL while a large native call is active). In #50, cooperative yielding lowered contended p99 tail latency from 4.95 ms to 102 µs while raising contended p50 from 0.75 µs to 24.3 µs (uncontended single-call latency is unchanged); background `count_tokens_batch` throughput in the same run rose from 144.4 to 182.9 batches/s (143.9–146.9 vs 182.0–184.4). In Go, #46 and #49 stop normalizing/encoding early once `max_length` is reached instead of processing the full document (Python still converts the input string to UTF-8; cache-warm slices on the 1 MB base64 input measure higher, e.g. 13.51 ms vs 0.020 ms, 671x, in the same run). #53 produces identical merge counts and output hashes across all 20 benchmark scenarios at both `GOMAXPROCS=1` and `GOMAXPROCS=2` (range 1.57x on hostile repeats up to 68.4x on `s2_zipf_1000x1000_m1000`).

## Method

- **Input.** The benchmark applies NFC and whitespace normalization before passing text to each tokenizer. A round trip succeeds when `decode(encode(text)) == text` on the normalized text. Tokens per word divides the number of emitted IDs, excluding special tokens, by the number of whitespace-separated words.
- **Timing.** The benchmark sets `TOKENIZERS_PARALLELISM=false` and `RAYON_NUM_THREADS=1` and requests `num_threads=1` for banglatok, SentencePiece and tiktoken batches. It reports the median of five passes and shuffles the tokenizer and mode order on each pass. Timing starts at the encode call and ends when it returns a Python list of integer IDs. The benchmark calls the Rust `tokenizers` backend for Hugging Face models. Each batch holds 64 texts. The benchmark excludes model loading and quality checks.
- **SentencePiece baselines.** [train_sentencepiece_baselines.py](train_sentencepiece_baselines.py) trains SentencePiece Unigram and BPE on the original corpus's normalized training split. It uses byte fallback, `character_coverage=1.0` and identity normalization. It matches the bundled models' vocabulary sizes of 27,760 and 57,925. [results/sentencepiece-baselines.json](results/sentencepiece-baselines.json) records the settings and model hashes. The project does not publish the baselines as packages.
- **Candidates.** BNLP's `SentencepieceTokenizer` wraps the `bn_spm.model` used here. An earlier run measured the wrapper and found identical IDs. multilingual-E5 and BGE-M3 use the XLM-R tokenizer unchanged. The comparison used sentencepiece 0.2.3, tiktoken 0.14.0, tokenizers 0.23.3 and transformers 5.22.2.
- **Determinism.** Tokens per word, lossless round-trip rates and unknown token counts are deterministic. Speeds vary across runs.

## Limitations

- The benchmark used one machine, warm caches and five repeats per run.
- The SentencePiece baselines use only the original corpus. Their training data excludes the added dialect, private transcript and synthetic Banglish records. The comparison measures differences in training data as well as tokenizer design.
- Fewer tokens reduce computation and per-token API costs for the same text. The benchmark does not measure task accuracy. A language model must train on these vocabularies or adapt its embeddings to use them. For a downstream retrieval encoder trained natively on `bn-bpe-28k`, see [`iamaber/banglatok-embed-base`](https://huggingface.co/iamaber/banglatok-embed-base) ([source](https://github.com/iamaber/banglatok-embed)).
- The Latin-script group in BanglishRev includes both English and Banglish.
- BanglishRev contains product reviews. The benchmark does not test domains such as news or law.

## Reproduce

```sh
uv pip install . -r benchmarks/popular-requirements.txt     # or: python -m pip install ...
# training and validation splits: data/CORPUS.md (bntok fetch && bntok prepare), or the published
# splits at https://huggingface.co/datasets/iamaber/banglatok-training-corpus
python benchmarks/train_sentencepiece_baselines.py
mkdir -p data/raw/banglishrev
curl -L -r 0-67108863 -o data/raw/banglishrev/reviews-v1-head64m.json \
  "https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset/resolve/main/reviews%20v1.json"
curl -L -o models/comparison/bnlp.model \
  https://raw.githubusercontent.com/sagorbrur/bnlp/master/model/bn_spm.model
TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 python benchmarks/compare_popular.py \
  --sentencepiece models/comparison/bnlp.model \
  --sentencepiece models/comparison/sentencepiece-unigram-57925.model \
  --sentencepiece models/comparison/sentencepiece-bpe-57925.model \
  --sentencepiece models/comparison/sentencepiece-unigram-27760.model \
  --sentencepiece models/comparison/sentencepiece-bpe-27760.model --cpu-model "your CPU" \
  --output benchmarks/results/popular-comparison.json
# 15-tokenizer suite: also needs data/processed/test.jsonl
TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 python benchmarks/evaluate_axes.py \
  --sentencepiece models/comparison/bnlp.model \
  --sentencepiece models/comparison/sentencepiece-unigram-57925.model \
  --sentencepiece models/comparison/sentencepiece-bpe-57925.model \
  --sentencepiece models/comparison/sentencepiece-unigram-27760.model \
  --sentencepiece models/comparison/sentencepiece-bpe-27760.model \
  --output benchmarks/results/multi-axis-evaluation.json
# CPU operations: replaces the named host's entry in operations-comparison.json
python benchmarks/measure_operations.py --host apple_m5_arm64 --cpu-model "Apple M5"
```

You can omit either corpus. The script evaluates the files it finds.

---

## Historical `v0.6.0` baseline (2 December 2026)

> **Historical data:** The tables below record the earlier **`v0.6.0`** run from [results/popular-comparison.json](results/popular-comparison.json) (one Apple M5 thread, macOS 27, Python 3.12, 2 December 2026), before the runtime optimizations that lifted `bn-bpe-58k` from `79.6 MB/s` to `166.4 MB/s`. They are preserved for reproducibility and comparison against prior releases.

Neither bundled model trained on BanglishRev. The `v0.6.0` run found the following on BanglishRev reviews:

- `bn-bpe-58k` emits the fewest tokens among the lossless tokenizers tested. It emits 25% fewer tokens than `o200k_base`, 24% fewer than BanglaBERT, 23% fewer than XLM-R / multilingual-E5 / BGE-M3, 11% fewer than MuRIL and 63% fewer than Qwen3. On Bengali-script reviews, `bn-bpe-58k` uses 1.338 tokens per word and BanglaBERT uses 1.343. Their overall round-trip rates are 100% and 51.1%, respectively.
- At the same vocabulary size, `bn-bpe-58k` emits 4.9% fewer tokens than SentencePiece Unigram and 4.8% fewer than SentencePiece BPE. For `bn-bpe-28k`, the differences are 4.6% and 5.1%. The SentencePiece baselines used only the original corpus. The comparison does not separate the effects of the added data from those of `unicode-v1` and word-only SuperBPE.
- banglatok encoded text faster than every other tokenizer tested. Across single calls and batches of 64, it ran 1.8 to 2.2 times as fast as SentencePiece Unigram, 4.5 to 5.6 times as fast as SentencePiece BPE, 2.1 to 7.3 times as fast as tiktoken `o200k_base` and about 8.7 to 15.5 times as fast as Hugging Face `tokenizers`.
- Both bundled models reproduce all normalized inputs in this benchmark.

### Unseen-source BanglishRev product reviews (`v0.6.0`)

The benchmark uses 10,000 unique e-commerce reviews from [BanglishRev](https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset). BanglishRev is licensed under CC BY-NC-SA 4.0. The script takes a deterministic sample from the first 64 MiB of `reviews v1.json`. The SHA-256 digest of that file prefix starts with `553b8e1e`. The sample contains 1,297,966 UTF-8 bytes. Reviews range from 12 to 2,000 characters. The benchmark groups reviews by script: Bengali only, Latin only and mixed. The Latin group includes English and Banglish.

Each row gives median speeds over five passes, in MB/s. The first value is for single calls and the second is for batches of 64.

| Tokenizer | Vocab | Tokens/word | Lossless round trip | Texts with UNK | MB/s |
|---|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.340** | **100%** | **0** | 79.6 / **91.8** |
| banglatok `bn-bpe-28k` | 27,760 | 1.499 | 100% | 0 | **82.0** / 91.3 |
| SentencePiece Unigram 57,925, original data | 57,925 | 1.410 | 100% | 0 | 44.0 / 41.0 |
| SentencePiece BPE 57,925, original data | 57,925 | 1.407 | 100% | 0 | 17.7 / 17.4 |
| SentencePiece Unigram 27,760, original data | 27,760 | 1.572 | 100% | 0 | 45.4 / 44.1 |
| SentencePiece BPE 27,760, original data | 27,760 | 1.578 | 100% | 0 | 16.6 / 16.3 |
| BNLP bn_spm (SentencePiece) | 50,000 | 1.825 | 80.14% | 1,932 | 40.4 / 39.3 |
| tiktoken o200k_base (GPT-4o) | 200,019 | 1.780 | 100% | 0 | 37.1 / 12.6 |
| tiktoken cl100k_base (GPT-4) | 100,277 | 4.027 | 100% | 0 | 24.4 / 9.6 |
| BanglaBERT (csebuetnlp) | 32,000 | 1.771 | 51.10% | 1,110 | 9.1 / 9.1 |
| Bangla-BERT (sagorsarker) | 101,975 | 1.507 | 0.32% | 7,410 | 6.8 / 6.8 |
| MuRIL (Google) | 197,258 | 1.498 | 47.94% | 1,617 | 8.8 / 8.8 |
| mBERT cased | 119,547 | 2.122 | 47.97% | 1,706 | 8.0 / 8.1 |
| XLM-R / multilingual-E5 / BGE-M3 | 250,002 | 1.740 | 98.16% | 109 | 6.5 / 6.4 |
| Qwen3 | 151,669 | 3.588 | 100% | 0 | 6.0 / 5.9 |

| Tokenizer | Bengali script | Latin script | Mixed script |
|---|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | **1.338** | 1.335 | **1.384** |
| banglatok `bn-bpe-28k` | 1.489 | 1.497 | 1.552 |
| SentencePiece Unigram 57,925, original data | 1.397 | 1.414 | 1.440 |
| SentencePiece BPE 57,925, original data | 1.392 | 1.415 | 1.428 |
| SentencePiece Unigram 27,760, original data | 1.571 | 1.565 | 1.614 |
| SentencePiece BPE 27,760, original data | 1.569 | 1.580 | 1.610 |
| BNLP bn_spm | 1.396 | 2.157 | 1.545 |
| tiktoken o200k_base | 2.254 | 1.420 | 2.050 |
| BanglaBERT | 1.343 | 2.099 | 1.515 |
| Bangla-BERT (sagorsarker) | 1.866 | **1.234** | 1.705 |
| MuRIL | 1.499 | 1.499 | 1.486 |
| XLM-R / multilingual-E5 / BGE-M3 | 2.024 | 1.520 | 1.927 |
| Qwen3 | 6.282 | 1.504 | 5.323 |

Only sagorsarker's Bangla-BERT uses fewer tokens per word than `bn-bpe-58k` on Latin-script reviews. It lowercases and strips accents, reproduces 0.32% of normalized reviews and emits `[UNK]` in 74% of reviews. `bn-bpe-58k` uses the fewest tokens per word on Bengali and mixed scripts overall, and on every script among the lossless tokenizers tested.

### In-domain frozen validation split (`v0.6.0`)

The frozen validation split has 14,779 records from the sources in [data/CORPUS.md](../data/CORPUS.md). It has 3,013,257 bytes across the Bangla, Banglish, code-mixed and English groups. The bundled models and SentencePiece baselines use training records from the same sources. Use BanglishRev to compare tokenizers on an unseen source. The speed column gives MB/s for single calls followed by batches of 64.

| Tokenizer | Vocab | Tokens/word | Lossless round trip | Texts with UNK | MB/s |
|---|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.338** | **100%** | **0** | 93.1 / 101.7 |
| banglatok `bn-bpe-28k` | 27,760 | 1.508 | 100% | 0 | **95.1 / 102.4** |
| SentencePiece Unigram 57,925, original data | 57,925 | 1.384 | 100% | 0 | 45.5 / 44.8 |
| SentencePiece BPE 57,925, original data | 57,925 | 1.381 | 100% | 0 | 19.4 / 19.0 |
| SentencePiece Unigram 27,760, original data | 27,760 | 1.495 | 100% | 0 | 48.8 / 48.3 |
| SentencePiece BPE 27,760, original data | 27,760 | 1.512 | 100% | 0 | 18.2 / 18.0 |
| BNLP bn_spm | 50,000 | 1.861 | 87.95% | 647 | 42.7 / 42.2 |
| tiktoken o200k_base | 200,019 | 2.153 | 100% | 0 | 32.9 / 14.7 |
| tiktoken cl100k_base | 100,277 | 5.430 | 100% | 0 | 24.0 / 12.0 |
| BanglaBERT | 32,000 | 1.791 | 50.35% | 1,579 | 10.6 / 10.5 |
| Bangla-BERT (sagorsarker) | 101,975 | 1.698 | 0.64% | 11,971 | 7.8 / 7.8 |
| MuRIL | 197,258 | 1.629 | 50.19% | 352 | 10.0 / 10.0 |
| mBERT cased | 119,547 | 2.481 | 49.89% | 1,641 | 8.8 / 8.8 |
| XLM-R / multilingual-E5 / BGE-M3 | 250,002 | 2.035 | 91.60% | 20 | 7.6 / 7.6 |
| Qwen3 | 151,669 | 4.852 | 100% | 0 | 6.5 / 6.4 |

On the in-domain split, `bn-bpe-58k` emits 3.3% fewer tokens than same-size SentencePiece Unigram and 3.1% fewer than SentencePiece BPE.

The 16 hand-written test cases cover emoji, zero-width joiners and non-joiners, NUL, combining marks, other scripts, literal `<unk>` and `▁` text, URLs and an empty string. Both bundled models, both tiktoken encodings and Qwen3 reproduce all 16. The SentencePiece baselines reproduce 15, XLM-R reproduces 11, BNLP reproduces 8 and mBERT reproduces 6. BanglaBERT and MuRIL reproduce 5 each. The sagorsarker Bangla-BERT model reproduces 1.

### banglatok batches on every core (`v0.6.0`)

`encode_batch` distributes large batches across native worker threads. The benchmark times batches of 1,024 texts on all 10 M5 cores. Before timing, it checks that the token IDs match the IDs from a single thread. This section measures only banglatok.

| Corpus | Model | 10 threads |
|---|---|---:|
| Unseen-source reviews | `bn-bpe-58k` | 235.3 MB/s |
| Unseen-source reviews | `bn-bpe-28k` | 227.3 MB/s |
| In-domain validation | `bn-bpe-58k` | 293.7 MB/s |
| In-domain validation | `bn-bpe-28k` | 284.5 MB/s |

An earlier run on the same reviews measured 239 MB/s for `bn-bpe-58k` and 224 MB/s for `bn-bpe-28k`. Throughput with 10 threads is less than 10 times the single-thread rate. The Go encoder runs across cores, but converting the results to Python lists holds Python's global interpreter lock. `return_tensors="np"` writes to flat NumPy buffers instead.
