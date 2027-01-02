<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/banglatok-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/banglatok-wordmark.svg">
    <img src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/banglatok-wordmark.svg" alt="banglatok Bangla tokenizer logo" width="360" height="85">
  </picture>
</p>

<h1 align="center">banglatok: Fast, Lossless Bangla (Bengali) Tokenizer for Python &amp; Go</h1>

<p align="center">
  <strong>Subword BPE and Unigram tokenizers for Bengali script, Banglish (romanized Bengali), English, and code-mixed text.</strong><br>
  25% fewer tokens than GPT-4o on unseen reviews (35% on held-out text) · Zero Python dependencies · 100% lossless after NFC &amp; whitespace normalization.
</p>

<p align="center">
  <a href="https://pypi.org/project/banglatok/"><img alt="PyPI" src="https://img.shields.io/pypi/v/banglatok"></a>
  <a href="https://github.com/iamaber/banglatok/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamaber/banglatok/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10 through 3.15" src="https://img.shields.io/badge/python-3.10--3.15-blue">
  <a href="https://pkg.go.dev/github.com/iamaber/banglatok/tokenizer"><img alt="Go Reference" src="https://pkg.go.dev/badge/github.com/iamaber/banglatok/tokenizer.svg"></a>
  <a href="https://huggingface.co/iamaber/banglatok-embed-base"><img alt="Embedding Model" src="https://img.shields.io/badge/Hugging%20Face-banglatok--embed--base-0969da"></a>
  <a href="https://huggingface.co/spaces/iamaber/banglatok-playground"><img alt="Playground" src="https://img.shields.io/badge/Hugging%20Face-playground-FFD21E"></a>
  <a href="#license"><img alt="License" src="https://img.shields.io/badge/license-MIT%20%7C%20BSD--3--Clause%20%7C%20CC%20BY--SA%204.0-lightgrey"></a>
</p>

<p align="center">
  <a href="#why-banglatok">Why banglatok</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#models--downstream">Banglish Embeddings</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://huggingface.co/spaces/iamaber/banglatok-playground">Playground</a> ·
  <a href="https://iamaber.github.io/banglatok/">Website</a> ·
  <a href="https://github.com/iamaber/banglatok/blob/main/ROADMAP.md">Roadmap</a> ·
  <a href="#faq">FAQ</a>
</p>

---

> **Use banglatok for:** training Bangla/Banglish LLMs and retrieval embeddings, dataset preprocessing, fast offline token counting, and Go/Python serving workloads.
> **Don't use it for:** GPT/Claude API billing counts (different vocabulary), drop-in replacement on frozen BanglaBERT/XLM-R weights, or code/Markdown where newlines must round-trip verbatim (whitespace preservation & Apache-2.0 models are tracked in [v4 / issue #35](https://github.com/iamaber/banglatok/issues/35)).

## Why banglatok?

General-purpose tokenizers shatter Bengali script and romanized Banglish into short fragments — inflating sequence length, training compute, and inference latency. **banglatok keeps Bangla and Banglish words intact across scripts while remaining 100% lossless after NFC and whitespace normalization.**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/token-comparison-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/token-comparison.svg">
    <img alt="Side-by-side Bangla tokenizer comparison showing banglatok bn-bpe-58k uses 8 tokens on both Bangla and Banglish sentences with 100% normalized round-trip, compared to 16 and 12 for GPT-4o o200k_base, 7 (49.1% round-trip) and 12 for BanglaBERT, and 16 and 11 for XLM-R" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/token-comparison.svg" width="100%">
  </picture>
</p>

| What you get | Proof on held-out & unseen text |
|---|---|
| **Intact Bangla & Banglish words** | **25% fewer tokens** than GPT-4o `o200k_base` on 10,000 unseen BanglishRev reviews, and **34.8% fewer** (`1.319` vs `2.024` tokens/word) on 7,944 held-out texts (**4.3%** fewer than same-size SentencePiece BPE) |
| **Proven downstream retrieval win** | Powers [`iamaber/banglatok-embed-base`](https://huggingface.co/iamaber/banglatok-embed-base) (**107M params, 5.3× smaller than BGE-M3**), scoring **0.774 vs 0.387 nDCG@10** on zero-shot romanized Bengali (`belebele-bn-latn`, 488 docs) |
| **Native Go speed, zero Python deps** | **`166.4 MB/s`** single-thread (`178.6 MB/s` batch-64, **`437.0 MB/s`** batch-1024) on Apple M5 (`main`, 31 Dec 2026) — compiled Go + `cp310-abi3` C extension with zero Python runtime dependencies |
| **Lossless normalized round-trip + HF parity** | `decode(encode(text)) == normalize(text)`, **`0` `<unk>`** via UTF-8 byte fallback, and **`7,960/7,960`** exact ID match against Hugging Face `tokenizers` |

---

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/architecture-flow-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/architecture-flow.svg">
    <img alt="Four-stage banglatok Bangla tokenizer pipeline: incremental NFC normalize, script-aware unicode-v1 pre-tokenizer, word-only Stage-2 SuperBPE with byte fallback, and native Go core exposed via zero-dependency Python C-ABI" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/architecture-flow.svg" width="100%">
  </picture>
</p>

Text passes through a compiled Go core that skips unnecessary normalization on clean spans, stops early once `max_length` is filled, splits Bengali/Latin scripts, digits, and punctuation cleanly (`unicode-v1`), and applies word-only Stage-2 SuperBPE merges without gluing punctuation or digits. Normalization applies NFC and collapses whitespace (including newlines) into single spaces; see the [normalization rules](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#normalization).

---

## Quickstart

### Install

```sh
uv add banglatok                  # add to a uv project
uv pip install banglatok          # install into the active venv
uvx banglatok "আমি বাংলা বলি"       # run the CLI without installing
```

Or `pip install banglatok`. Prebuilt wheels bundle the compiled Go core and both pretrained vocabularies for CPython `3.10–3.15` on Linux `x86_64`/`aarch64`, macOS `x86_64`/`arm64`, and Windows `x86_64` — fully offline, no model download needed. Source builds require Go `1.25+` and a C compiler — see the [install guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#install).

### Python API

```python
from banglatok import Tokenizer

tok = Tokenizer.from_pretrained()                    # default "bn-bpe-58k"; also "bn-bpe-28k"
tok.tokenize("meetingটা ১০টায়, don't be late 🙂")
# [' meeting', 'টা', ' ১০', 'টায়', ',', ' don', "'t", ' be late', ' 🙂']

ids = tok.encode("আমি বাংলায় গান গাই। ami banglay gaan gai")
tok.decode(ids)                                      # 'আমি বাংলায় গান গাই। ami banglay gaan gai'

tok.encode_batch(["আমি ভালো আছি", "kemon acho?"])     # one native call across the batch
tok.count_tokens("অনেক লম্বা লেখা…")                  # count without allocating an ID list

# Model-ready tensors with <s> ... </s>, max_length early-stop, and <pad>:
batch = tok(["আমি ভালো আছি", "hi"], max_length=128, padding=True, return_tensors="np")  # or "pt"
batch["input_ids"], batch["attention_mask"]
```

<details>
<summary><b>Streaming decode (unreleased on <code>main</code>, shipping in <code>v0.8.0</code>)</b></summary>

If you install from `main` (not yet in PyPI `0.7.0`), `decode_stream` provides O(1)-per-token incremental decoding that buffers split UTF-8 byte-fallback tokens:

```python
stream = tok.decode_stream(skip_special_tokens=True)
chunks = [stream.step(token_id) for token_id in ids]
stream.flush()
```

</details>

### Command line

```sh
$ banglatok "আমি বাংলা বলি"
 আমি |  বাংলা |  বলি

$ echo "ami bangla boli" | banglatok --ids
4536 6705 11077

$ banglatok --count --model bn-bpe-28k < lines.txt    # one count per line
```

### Go API

Use the pure Go engine directly via [`pkg.go.dev/github.com/iamaber/banglatok/tokenizer`](https://pkg.go.dev/github.com/iamaber/banglatok/tokenizer):

```sh
go get github.com/iamaber/banglatok/tokenizer
```

```go
package main

import (
	"fmt"
	"log"

	"github.com/iamaber/banglatok/tokenizer"
)

func main() {
	// Load any compiled .bntok or JSON model (e.g., src/banglatok/pretrained/bn-bpe-58k.bntok)
	tok, err := tokenizer.Load("src/banglatok/pretrained/bn-bpe-58k.bntok")
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode("আমি বাংলা বলি। ami bangla boli")
	fmt.Println(ids)
	fmt.Println(tok.Decode(ids))
}
```

See the [user guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md) for special tokens, threads vs processes, streaming details, and the full API reference.

---

## Models & downstream

| Model | Vocab size | Held-out tokens/word (↓) | Single-thread M5 `main` (↑) | Load RAM delta (↓) | Best for |
|---|---:|---:|---:|---:|---|
| **`bn-bpe-58k`** *(default)* | 57,925 | **1.319** | 166.4 MB/s | 16.5 MiB | Shortest lossless sequences |
| `bn-bpe-28k` | 27,760 | 1.477 | **172.0 MB/s** | **13.9 MiB** | Compact embedding tables |

Both bundled `v3` models use native leading spaces, the `unicode-v1` pre-tokenizer, and word-only Stage-2 SuperBPE merges. Download [`bn-bpe-58k`](https://huggingface.co/iamaber/banglatok-bn-bpe-58k) or [`bn-bpe-28k`](https://huggingface.co/iamaber/banglatok-bn-bpe-28k) from Hugging Face, compare them live in the [browser playground](https://huggingface.co/spaces/iamaber/banglatok-playground), or see [Models](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) for build parameters and checksums.

### Powered by banglatok: [`iamaber/banglatok-embed-base`](https://huggingface.co/iamaber/banglatok-embed-base)

A **107M-parameter (`427 MB`)** cross-script Bangla, Banglish, and English retrieval encoder trained natively on `bn-bpe-28k` — shrinking the embedding table from **`192M`** (XLM-R 250k vocab at 768 width) to **`21.3M`** (**5.3× smaller** overall than BGE-M3):

- **Zero-shot romanized Bengali (`belebele-bn-latn`, 488 docs):** **`0.774` nDCG@10** vs `0.387` for `BGE-M3` and `0.328` for `multilingual-e5-large`.
- **Native Bengali-script mean (3 sets):** `0.833` dense (`0.863` with BM25 hybrid) vs `0.849` dense for `BGE-M3` — BGE-M3 still edges dense native Bangla slightly, while `banglatok-embed-base` leads on Banglish and hybrid search.
- Try the [Banglish Retrieval Colab Notebook](https://github.com/iamaber/banglatok/blob/main/examples/banglish_retrieval_demo.ipynb), [Hugging Face model card](https://huggingface.co/iamaber/banglatok-embed-base), or [source repo](https://github.com/iamaber/banglatok-embed).

> These vocabularies assign different token IDs than BanglaBERT and XLM-R. Train a new model on them (as in `banglatok-embed-base`) or adapt an existing model's embeddings — do not drop them into a frozen encoder.

---

## Benchmarks

All raw measurements live in `benchmarks/results/` and [POPULAR_COMPARISON.md](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md) (also summarized on the [comparison page](https://iamaber.github.io/banglatok/compare/bangla-tokenizers/)).

### 1. Cross-tokenizer comparison (`7,944` held-out texts, Apple M5, 1 thread)

Measured on **31 December 2026** on unreleased `main` (`9b86a73`, shipping in `v0.8.0`) across 4,726 frozen test records plus 3,218 fresh BanglishRev reviews (`1,425,488` UTF-8 bytes, mean `179` bytes/text, 7 buckets). On the separate **10,000-review unseen-source BanglishRev** split, `bn-bpe-58k` uses **25% fewer tokens** than GPT-4o `o200k_base`. Speeds are medians of 5 passes ([multi-axis-evaluation.json](https://github.com/iamaber/banglatok/blob/main/benchmarks/results/multi-axis-evaluation.json)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark.svg">
    <img alt="Bar chart: banglatok bn-bpe-58k uses 1.32 tokens per word (lower is better) and encodes at 166.4 MB/s on one Apple M5 thread (higher is better), against 1.38 and 48.5 MB/s for SentencePiece Unigram 58k and 2.02 and 32.4 MB/s for tiktoken o200k_base" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark.svg" width="100%">
  </picture>
</p>

| Axis | `bn-bpe-58k` | Best external tokenizer tested | Result |
|---|---:|---:|---|
| Speed, single calls (Apple M5, 1T) | **166.4 MB/s** | 52.1 MB/s (`SentencePiece Unigram 27,760`) | `bn-bpe-58k` (**3.2×** on M5) |
| Speed, batches of 64 (Apple M5, 1T) | **178.6 MB/s** | 51.5 MB/s (`SentencePiece Unigram 27,760`) | `bn-bpe-58k` (**3.5×** on M5) |
| Speed, long documents (Apple M5, 1T) | **137.2 MB/s** | 57.8 MB/s (`SentencePiece Unigram 27,760`) | `bn-bpe-58k` (**2.4×** on M5) |
| Lossless compression, 7 held-out buckets | **1.319 tok/w** (`100%` RT) | 1.377 tok/w (`SentencePiece BPE 57,925`, `100%` RT) | `bn-bpe-58k` (**4.3%** fewer tokens) |
| Lossless compression, 10k unseen BanglishRev | **25% fewer vs `o200k_base`** | See [POPULAR_COMPARISON.md](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md) | `bn-bpe-58k` |
| Memory, load delta / peak RSS | 16.5 / 47.4 MiB | **4.7 / 36.9 MiB** (`SentencePiece BPE 27,760`) | External (`bn-bpe-58k` uses **3.2×–22.8×** less load RAM than mBERT, MuRIL, `o200k_base`, Qwen3, XLM-R) |
| Subword BM25 retrieval (unpunctuated MRR@10) | 0.943–0.996 | Higher in 4 of 7 buckets (`SP BPE`/`Unigram`, `o200k_base`: +0.004 to +0.021) | External in 4 buckets; `bn-bpe-58k` in 2; 1 tie |

**Important caveats:**
- The SentencePiece baselines were trained only on the original base corpus (without added dialect, private speech, or synthetic Banglish data).
- The 3.2×–3.5× speed ratios above were measured on Apple M5; Linux `x86_64` competitor baselines are tracked in [ROADMAP.md](https://github.com/iamaber/banglatok/blob/main/ROADMAP.md) (PRs welcome via the [benchmark report template](https://github.com/iamaber/banglatok/issues/new?template=benchmark_report.yml)).
- Only the lossy `sagorsarker` Bangla-BERT used fewer tokens/word on Banglish and Latin-script reviews (`0.07%` and `0.0%` round-trip). Both bundled models matched their Hugging Face exports on all **`7,960`** checked inputs (`0` mismatches).

<details>
<summary><b>Full 15-tokenizer table and per-bucket breakdown (7,944 held-out texts, Apple M5, 1T)</b></summary>

All rows come from [multi-axis-evaluation.json](https://github.com/iamaber/banglatok/blob/main/benchmarks/results/multi-axis-evaluation.json). For the separate 10,000-review BanglishRev table, in-domain validation split, and historical `v0.6.0` baseline, see [POPULAR_COMPARISON.md](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md).

| Tokenizer | Vocab | Tokens/word (↓) | Round-trip | Texts w/ UNK | Single MB/s | Batch-64 MB/s | Load Δ (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.319** | **100.0%** | **0** | 166.4 | **178.6** | 16.5 |
| **banglatok `bn-bpe-28k`** | 27,760 | 1.477 | **100.0%** | **0** | **172.0** | 176.5 | 13.9 |
| SentencePiece BPE *(57,925, base corpus)* | 57,925 | 1.377 | 100.0% | 0 | 20.5 | 20.5 | 12.7 |
| SentencePiece Unigram *(57,925, base corpus)* | 57,925 | 1.381 | 100.0% | 0 | 48.5 | 48.2 | 20.6 |
| SentencePiece Unigram *(27,760, base corpus)* | 27,760 | 1.510 | 100.0% | 0 | 52.1 | 51.5 | 8.8 |
| SentencePiece BPE *(27,760, base corpus)* | 27,760 | 1.521 | 100.0% | 0 | 19.4 | 19.3 | **4.7** |
| MuRIL (Google) | 197,258 | 1.553 | 47.9% | 614 | 10.0 | 10.0 | 58.2 |
| Bangla-BERT (sagorsarker) | 101,975 | 1.659 | 0.6% | 5,866 | 7.8 | 7.9 | 34.2 |
| BanglaBERT (csebuetnlp) | 32,000 | 1.703 | 49.1% | 856 | 10.5 | 10.6 | 13.3 |
| BNLP `bn_spm` (SentencePiece) | 50,000 | 1.762 | 84.8% | 784 | 45.2 | 44.9 | 22.0 |
| XLM-R / multilingual-E5 / BGE-M3 | 250,002 | 1.927 | 93.5% | 50 | 7.9 | 8.0 | 377.1 |
| tiktoken `o200k_base` (GPT-4o) | 200,019 | 2.024 | 100.0% | 0 | 32.4 | 15.2 | 75.7 |
| mBERT cased | 119,547 | 2.388 | 47.5% | 1,089 | 8.9 | 8.9 | 52.2 |
| Qwen3 | 151,669 | 4.621 | 100.0% | 0 | 6.5 | 6.7 | 123.8 |
| tiktoken `cl100k_base` (GPT-4) | 100,277 | 5.211 | 100.0% | 0 | 20.7 | 12.1 | 39.4 |

**Tokens per word by bucket (lower is better):**

| Tokenizer | Bangla | Banglish | English | Code-mixed | Round-trip |
|---|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | **1.355** | **1.327** | **0.999** | **1.437** | **100.0%** |
| **banglatok `bn-bpe-28k`** | 1.534 | 1.484 | 1.096 | 1.603 | **100.0%** |
| SentencePiece Unigram 57,925 | 1.377 | 1.342 | 1.347 | 1.486 | 100.0% |
| BanglaBERT (csebuetnlp) | 1.436 | 2.330 | 1.751 | 2.005 | 49.1% |
| XLM-R / multilingual-E5 / BGE-M3 | 2.201 | 1.853 | 1.378 | 2.007 | 93.5% |
| tiktoken `o200k_base` | 2.422 | 1.831 | 1.188 | 2.072 | 100.0% |
| Qwen3 | 6.921 | 2.040 | 1.243 | 3.984 | 100.0% |

</details>

### 2. Multi-core operations & GPU pipeline (`bn-bpe-58k`, Apple M5 vs Linux `x86_64` + NVIDIA L4)

Measured on `10,000` BanglishRev reviews (`1.30 MB`, mean `130` bytes/text, median of 10 passes after 3 warmups). Apple M5 was measured on **31 December 2026** (`main` `b383bb6`); the 12-vCPU Linux `x86_64` + NVIDIA L4 host (PyTorch `2.14.1+cu130`, CUDA `13.0`) was measured on **5 December 2026** before `v0.6.3` ([operations-comparison.json](https://github.com/iamaber/banglatok/blob/main/benchmarks/results/operations-comparison.json)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops.svg">
    <img alt="Chart comparing core operations on Apple M5 arm64 vs Linux x86_64, NVIDIA L4 GPU transfer throughput, and early-stop max_length=64 docs/s speedups" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops.svg" width="100%">
  </picture>
</p>

| Workload | Apple M5 (`arm64`, 10T, `main`) | Linux `x86_64` (12 vCPU, pre-`0.6.3`) + `NVIDIA L4` |
|---|---:|---:|
| `encode(text)` (1T) | 161.6 MB/s (21.4M tok/s) | 28.3 MB/s (3.7M tok/s) |
| `encode_batch(..., batch=1024, all threads)` | 437.0 MB/s (57.7M tok/s) | 83.4 MB/s (11.0M tok/s) |
| `decode_batch(..., batch=1024, all threads)` | 477.1 MB/s (63.0M tok/s) | 130.6 MB/s (17.3M tok/s) |
| `count_tokens_batch(..., batch=1024, all threads)` | 840.4 MB/s (111.0M tok/s) | 221.2 MB/s (29.2M tok/s) |
| `tok(long_docs, max_length=64, 1T)` early stop vs full (100 docs, 13 KB each) | **0.21 ms** vs 6.02 ms (`470.1k docs/s`, **28.3×**) | **1.53 ms** vs 40.00 ms (`65.2k docs/s`, **26.1×**) |
| `tok(batch=1024, max_length=512, return_tensors="np")` (+ L4 H2D) | 474.6 MB/s (CPU only) | 54.8 MB/s CPU / 54.4 MB/s + `.to("cuda")` |

<details>
<summary><b>Internal optimizations on <code>main</code> since <code>v0.7.0</code> (for release notes &amp; systems readers)</b></summary>

Six targeted optimizations landed after `v0.7.0` (`b383bb6` vs `aaab768`) — covering streaming decode, small-batch GIL contention, cold unspaced truncation, incremental Bangla normalization, cooperative concurrency, and Stage-2 BPE training. All token IDs and Stage-2 model hashes match identically. These compare banglatok against its own prior `v0.7.0` implementation, not external tokenizers.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-runtime-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-runtime.svg">
    <img alt="Log-scale bar chart of six verified banglatok internal speedups vs v0.7.0 on Apple M5" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-runtime.svg" width="100%">
  </picture>
</p>

Trade-offs and full min–max ranges for PRs #44, #46, #48, #49, #50, and #53 are documented in [POPULAR_COMPARISON.md](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md#targeted-improvements-on-main-b383bb6-31-december-2026) (for example, #44 applies up to 2,048 bytes, and #50 cuts contended p99 from `4.95 ms` to `102 µs` while raising contended p50 from `0.75 µs` to `24.3 µs`).

</details>

---

## Recipes, examples & custom models

- **Measure your own Bangla Token Tax:** [`examples/bangla_token_tax.py`](https://github.com/iamaber/banglatok/blob/main/examples/bangla_token_tax.py) compares token counts on your text against installed tokenizers (`tiktoken`, `transformers`) as a Markdown table.
- **RAG / LangChain token-aware chunker:** [`examples/langchain_splitter.py`](https://github.com/iamaber/banglatok/blob/main/examples/langchain_splitter.py) splits Bangla & Banglish documents accurately by token budget.
- **Banglish semantic search notebook:** [`examples/banglish_retrieval_demo.ipynb`](https://github.com/iamaber/banglatok/blob/main/examples/banglish_retrieval_demo.ipynb) demonstrates `banglatok` + `iamaber/banglatok-embed-base` vs `BGE-M3`.
- **Load with `transformers`** ([guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#hugging-face)):
  ```python
  from transformers import AutoTokenizer

  hf = AutoTokenizer.from_pretrained("iamaber/banglatok-bn-bpe-58k")  # identical IDs (uses HF Rust backend)
  ```
  *(Note: `AutoTokenizer` runs Hugging Face `tokenizers` rather than banglatok's Go engine; native Transformers backend support is on the [roadmap](https://github.com/iamaber/banglatok/blob/main/ROADMAP.md).)*
- **Tokenize a `datasets` split** ([guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#tokenize-a-dataset-with-hugging-face-datasets)):
  ```python
  tokenized = dataset.map(lambda batch: tok(batch["text"], max_length=512), batched=True)
  ```
- **More guides:** [token budgets](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#count-tokens-and-stay-within-a-budget) · [PyTorch DataLoaders](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#feed-a-pytorch-dataloader) · [threads vs processes](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#threads-and-processes) (use `spawn` or `forkserver`, not `fork()`).

### Train your own model

The bundled `v3` models trained on the [base corpus](https://huggingface.co/datasets/iamaber/banglatok-training-corpus) (563,476 Wikipedia, Tatoeba, and BanglaTLit records) plus dialect transcripts (Ben-10, FeniVerse v1, BD-Dialect v2), a permitted private speech dataset (not redistributed), and synthetic Banglish — all deduplicated against evaluation splits. See [Models](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) for record counts, checksums, and source terms.

Train a custom Unigram or v3 BPE model (on Bangla, Banglish, or your own permissive corpus) with `cmd/bntok` (see the [training guide](https://github.com/iamaber/banglatok/blob/main/docs/TRAINING_AND_RESEARCH.md)):

```sh
go run ./cmd/bntok train -algorithm bpe -pretok unicode-v1 \
  -stage1-vocab 360 -vocab 400 -stage2-word-only \
  -input examples/training-records.jsonl -out models/toy-v3.json
banglatok -m models/toy-v3.json --json 'আমি বাংলা বলি। ami bangla boli'
```

---

## FAQ

### How do I tokenize Bangla text in Python?
Install with `pip install banglatok` (or `uv add banglatok`), then run `from banglatok import Tokenizer; Tokenizer.from_pretrained().tokenize("আমি বাংলা বলি")`. Both pretrained vocabularies ship inside the wheel and run offline with zero dependencies.

### Does banglatok support Banglish (romanized Bengali) and code-mixed text?
Yes. Bengali script, romanized Banglish, English, Bengali/ASCII digits, punctuation, and emoji share a single `unicode-v1` pre-tokenizer and Stage-2 SuperBPE vocabulary with UTF-8 byte fallback (`0` `<unk>`).

### How does banglatok compare with `tiktoken`, `BanglaBERT`, or `BNLP`?
- **vs `tiktoken` (`o200k_base` / GPT-4o):** `bn-bpe-58k` uses 25% fewer tokens on 10,000 unseen BanglishRev reviews and 34.8% fewer on 7,944 held-out texts. Note that you cannot use `banglatok` to calculate OpenAI API billing.
- **vs `BanglaBERT` / `XLM-R`:** `banglatok` is 100% lossless after NFC & whitespace normalization (`0` `<unk>` vs 49.1% round-trip for BanglaBERT), but its token IDs are not drop-in compatible with frozen BanglaBERT/XLM-R weights.
- **vs `BNLP`:** BNLP's basic tokenizer splits into surface words; `banglatok` produces subword BPE/Unigram token IDs for training and serving neural models, and runs several times faster than BNLP's SentencePiece tokenizer.

### Can I use banglatok in commercial projects?
The Go/Python software and trainer are **MIT** (with the Go runtime under **BSD-3-Clause**). The bundled `v3` model files are **CC BY-SA 4.0** due to Bengali Wikipedia training data — see the [Commercial & Licensing FAQ](https://github.com/iamaber/banglatok/blob/main/MODEL_LICENSE.md#commercial--licensing-faq). Clean-room **Apache-2.0 `v4` models** (also preserving newlines and adding chat tokens) are tracked in [issue #35](https://github.com/iamaber/banglatok/issues/35).

### Is `banglatok` affiliated with the ACL Findings 2026 "BANGLATOKENIZER" paper?
No. `banglatok` (`iamaber/banglatok`) is an independent open-source library and model suite maintained by Aber Islam.

---

## Documentation

| Document | Contents |
|---|---|
| [Project website](https://iamaber.github.io/banglatok/) | Quickstart, benchmarks, playground, and HTML guides |
| [Python Bangla tokenization guide](https://iamaber.github.io/banglatok/guides/tokenize-bangla-in-python/) | Step-by-step guide for Bengali script, Banglish, and Hugging Face |
| [Bangla tokenizer comparison](https://iamaber.github.io/banglatok/compare/bangla-tokenizers/) | Side-by-side comparison vs tiktoken, BanglaBERT, SentencePiece, BNLP, and XLM-R |
| [`iamaber/banglatok-embed-base`](https://huggingface.co/iamaber/banglatok-embed-base) | 107M retrieval model trained natively on `bn-bpe-28k` ([GitHub](https://github.com/iamaber/banglatok-embed)) |
| [User guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md) | Install, API, command line, Hugging Face, recipes, and troubleshooting |
| [Models](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) | Bundled model provenance, checksums, downstream model, and limitations |
| [Full benchmark report](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md) | All 15 tokenizers, BanglishRev splits, arm64 vs x86_64 + L4, and caveats |
| [Training guide](https://github.com/iamaber/banglatok/blob/main/docs/TRAINING_AND_RESEARCH.md) | Training custom BPE/Unigram models, corpus format, and model contract |
| [Roadmap](https://github.com/iamaber/banglatok/blob/main/ROADMAP.md) & [Changelog](https://github.com/iamaber/banglatok/blob/main/CHANGELOG.md) | Upcoming `v0.8.0`, Apache-2.0 `v4`, and release history |
| [Training dataset](https://huggingface.co/datasets/iamaber/banglatok-training-corpus) | Downloadable base splits, sources, attribution, and licenses |

## Contributing and citation

Contributions are welcome — from Go/Python performance work to **no-code Bangla dialect test cases** and **independent hardware benchmarks**. See [CONTRIBUTING.md](https://github.com/iamaber/banglatok/blob/main/CONTRIBUTING.md), [ROADMAP.md](https://github.com/iamaber/banglatok/blob/main/ROADMAP.md), [CODE_OF_CONDUCT.md](https://github.com/iamaber/banglatok/blob/main/CODE_OF_CONDUCT.md), [SECURITY.md](https://github.com/iamaber/banglatok/blob/main/SECURITY.md), and [GitHub Discussions](https://github.com/iamaber/banglatok/discussions).

If banglatok saves you tokens or compute, **consider starring the repository** to follow the upcoming Apache-2.0 `v4` release. If you use banglatok or its models in research, please cite [CITATION.cff](https://github.com/iamaber/banglatok/blob/main/CITATION.cff).

## License

| Component | License | Source |
|---|---|---|
| Software, trainer, docs, demo model | MIT | [LICENSE](https://github.com/iamaber/banglatok/blob/main/LICENSE) |
| Bundled `v3` models (`bn-bpe-58k`, `bn-bpe-28k`) | CC BY-SA 4.0 | [MODEL_LICENSE.md](https://github.com/iamaber/banglatok/blob/main/MODEL_LICENSE.md) |
| Go native runtime in wheels | BSD-3-Clause | [THIRD_PARTY_NOTICES.md](https://github.com/iamaber/banglatok/blob/main/THIRD_PARTY_NOTICES.md) |

The SPDX expression is `MIT AND BSD-3-Clause AND CC-BY-SA-4.0`. For commercial usage questions and the planned Apache-2.0 clean-room `v4` models ([issue #35](https://github.com/iamaber/banglatok/issues/35)), see [MODEL_LICENSE.md](https://github.com/iamaber/banglatok/blob/main/MODEL_LICENSE.md#commercial--licensing-faq). Training corpus text retains its source terms; the Python package does not include the training corpus.
