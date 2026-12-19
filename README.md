<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/banglatok-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/banglatok-wordmark.svg">
    <img src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/banglatok-wordmark.svg" alt="banglatok" width="360" height="85">
  </picture>
</p>

<p align="center">
  <strong>Fast, lossless subword tokenizers for Bangla, Banglish, English, and mixed-script text.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/banglatok/"><img alt="PyPI" src="https://img.shields.io/pypi/v/banglatok"></a>
  <a href="https://github.com/iamaber/banglatok/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamaber/banglatok/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10 through 3.15" src="https://img.shields.io/badge/python-3.10--3.15-blue">
  <a href="https://huggingface.co/iamaber/banglatok-embed-base"><img alt="Embedding Model" src="https://img.shields.io/badge/Hugging%20Face-banglatok--embed--base-0969da"></a>
  <a href="https://huggingface.co/spaces/iamaber/banglatok-playground"><img alt="Playground" src="https://img.shields.io/badge/Hugging%20Face-playground-FFD21E"></a>
  <a href="#license"><img alt="License" src="https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY--SA%204.0-lightgrey"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/iamaber/banglatok-embed-base">Embedding Model</a> ·
  <a href="https://huggingface.co/spaces/iamaber/banglatok-playground">Playground</a> ·
  <a href="https://iamaber.github.io/banglatok/">Documentation</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://pypi.org/project/banglatok/">PyPI</a>
</p>

---

General-purpose tokenizers shatter Bengali script and romanized Banglish into short fragments. `banglatok` keeps words intact across both scripts:

```text
Bangla:   "ডেলিভারি অনেক দেরিতে এসেছে কিন্তু প্রোডাক্ট ভালো"
  banglatok bn-bpe-58k (58k vocab) :  8 tokens   ডেলিভারি | অনেক | দের|িতে | এসেছে | কিন্তু | প্রোডাক্ট | ভালো
  GPT-4o o200k_base   (200k vocab) : 16 tokens   ড|েল|িভ|ারি | অনেক | দ|ের|িতে | এসেছে | কিন্তু | প্র|ো|ড|াক|্ট | ভালো
  XLM-R / BGE-M3      (250k vocab) : 16 tokens   (Qwen3 uses 51 byte-level tokens)

Banglish: "dhaka theke sylhet train er time koto?"
  banglatok bn-bpe-58k (58k vocab) :  8 tokens   dhaka | theke | sylhet | train | er | time | koto | ?
  GPT-4o o200k_base   (200k vocab) : 12 tokens   dh|aka | the|ke | syl|het | train | er | time | k|oto | ?
  BanglaBERT           (32k vocab) : 12 tokens   dh|##aka | theke | s|##yl|##het | tra|##in | er | time | koto | ?
```

Every bundled model guarantees 100% lossless round-trip on NFC-normalized text, UTF-8 byte fallback (no `<unk>`), identical Hugging Face `tokenizers` export, and zero Python runtime dependencies.

```python
from banglatok import Tokenizer

tok = Tokenizer.from_pretrained()
tok.tokenize("meetingটা ১০টায়, don't be late 🙂")
# [' meeting', 'টা', ' ১০', 'টায়', ',', ' don', "'t", ' be late', ' 🙂']
```

## Powered by banglatok: `iamaber/banglatok-embed-base`

[`iamaber/banglatok-embed-base`](https://huggingface.co/iamaber/banglatok-embed-base) ([GitHub: `iamaber/banglatok-embed`](https://github.com/iamaber/banglatok-embed)) is a 107M-parameter (`427 MB`) cross-script retrieval encoder trained natively on `bn-bpe-28k`.

- **12x smaller embedding matrix.** Replacing XLM-R's 250k vocabulary (`256M` embedding params) with `bn-bpe-28k` (`27,760` tokens, `21.3M` embedding params) shrinks the model to `427 MB`, 5.3x smaller than `BAAI/bge-m3` (`567M`, `2.27 GB`).
- **Pure dense retrieval (nDCG@10).** Scores `0.9946` on human Banglish, `0.7735` on `belebele-bn-latn` (2.0x `bge-m3`'s `0.3870`), `0.8391` on native Bengali `indicqa-bn-eval` (vs `0.8362` for `bge-m3`), `0.8330` Bangla-script mean, and `0.6484` on zero-shot `wands-en`.
- **With script-gated BM25 (`w=0.10`).** Holds `0.9946` on human Banglish, reaches `0.8629` Bangla-script mean (`+0.0139` over `bge-m3`'s `0.8490`), and reaches `0.6985` on zero-shot `wands-en` (`+0.0223` over `bge-m3`'s `0.6762`).

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("iamaber/banglatok-embed-base")
q = model.encode(["dhaka theke sylhet train er time koto?"], prompt_name="query")
p = model.encode(["ঢাকা থেকে সিলেটগামী পারাবত এক্সপ্রেস সকাল ৬টা ৩০ মিনিটে ছাড়ে।"], prompt_name="passage")
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark.svg">
    <img alt="Bar chart: banglatok bn-bpe-58k uses 1.32 tokens per word (lower is better) and encodes at 132.4 MB/s on one thread (higher is better), against 1.38 and 46.7 MB/s for SentencePiece Unigram 58k and 2.02 and 31.2 MB/s for tiktoken o200k_base" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark.svg" width="100%">
  </picture>
</p>

<p align="center">
  <i>7,935 held-out Bangla, Banglish, English, and mixed-script texts on one Apple M5 thread. See <a href="#benchmarks">Benchmarks</a> and <a href="https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md">method and limitations</a>.</i>
</p>

## Install

Install with [uv](https://docs.astral.sh/uv/) or `pip`:

```sh
uv add banglatok                  # add to a uv project
uv pip install banglatok          # install into the active venv
uvx banglatok "আমি বাংলা বলি"       # run the CLI without installing
```

```sh
pip install banglatok
```

Prebuilt wheels bundle the compiled Go core and support CPython 3.10 through 3.15 on Linux `x86_64`/`aarch64`, macOS `x86_64`/`arm64`, and Windows `x86_64`. Source builds require Go 1.24.9+ and a C compiler. See the [install guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#install).

## Quickstart

### Python API

```python
from banglatok import Tokenizer

tok = Tokenizer.from_pretrained()                    # default "bn-bpe-58k"; also "bn-bpe-28k"
ids = tok.encode("আমি বাংলায় গান গাই। ami banglay gaan gai")
tok.decode(ids)                                      # 'আমি বাংলায় গান গাই। ami banglay gaan gai'

tok.encode_batch(["আমি ভালো আছি", "kemon acho?"])     # batch encode in one native call
tok.count_tokens("অনেক লম্বা লেখা…")                  # token count without allocating an ID list

# Model-ready batch with <s> ... </s>, max_length truncation, and <pad>:
batch = tok(["আমি ভালো আছি", "hi"], max_length=128, padding=True)  # or return_tensors="np" / "pt"
batch["input_ids"], batch["attention_mask"]
```

### Command line

```sh
$ banglatok "আমি বাংলা বলি"
 আমি |  বাংলা |  বলি

$ echo "ami bangla boli" | banglatok --ids
4536 6705 11077

$ banglatok --count --model bn-bpe-28k < lines.txt    # one count per line
```

See the [user guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md) for normalization rules, special tokens, threads vs processes, and the complete API reference.

## Models

| Model | Vocabulary size | Held-out tokens/word (lower is better) | Single-thread speed on Apple M5 | Best for |
|---|---:|---:|---:|---|
| **`bn-bpe-58k`** | 57,925 | **1.317** | 132.4 MB/s | Shortest lossless sequences |
| `bn-bpe-28k` | 27,760 | 1.477 | **138.8 MB/s** | Smaller embedding tables (used by `banglatok-embed-base`) |

`bn-bpe-58k` is the default. Both models use version 3 BPE with native leading spaces, the `unicode-v1` script/digit/punctuation pre-tokenizer, and word-only Stage-2 SuperBPE merges (no attached punctuation or digits). Download [`bn-bpe-58k`](https://huggingface.co/iamaber/banglatok-bn-bpe-58k) or [`bn-bpe-28k`](https://huggingface.co/iamaber/banglatok-bn-bpe-28k) from Hugging Face, try them in the [playground](https://huggingface.co/spaces/iamaber/banglatok-playground), or see [Models](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) for build parameters and checksums.

> These vocabularies assign different token IDs than BanglaBERT and XLM-R. Use them to train a new model (as in `iamaber/banglatok-embed-base`) or adapt an existing model's embeddings. Do not drop them into an unchanged frozen encoder.

## Benchmarks

Two suites measure the current `v3` C-extension runtime (unchanged from `v0.6.1` through `v0.6.3`):

1. **Cross-tokenizer multi-axis suite (`7,935` held-out texts, `1.41 MB`, mean `178` bytes/text)** on Apple M5 (1 thread) comparing all 15 tokenizers ([raw JSON](https://github.com/iamaber/banglatok/blob/main/benchmarks/results/multi-axis-evaluation.json)).
2. **Operations and hardware suite (`10,000` shorter BanglishRev reviews, `1.30 MB`, mean `130` bytes/text)** comparing Apple M5 (`arm64`, 10 cores) against Linux `x86_64` (12 vCPU) + NVIDIA L4 ([raw JSON](https://github.com/iamaber/banglatok/blob/main/benchmarks/results/operations-comparison.json)). Shorter inputs have higher per-call overhead, which is why single-thread `encode(text)` is `115.8 MB/s` on the 10k reviews vs `132.4 MB/s` on the 7,935-text multi-axis corpus.

### 1. Cross-tokenizer comparison (`Apple M5`, 1 thread, 7,935 held-out texts)

Evaluated on 4,726 frozen test records plus 3,209 fresh BanglishRev reviews across 7 buckets (Bangla, Banglish, English, code-mixed, and reviews). Speeds are medians of five passes.

| Axis | `bn-bpe-58k` | Best external tokenizer tested | Result |
|---|---:|---:|---|
| Speed, single calls (1T) | **132.4 MB/s** | 49.9 MB/s (`SentencePiece Unigram 27,760`) | `bn-bpe-58k` (2.7x) |
| Speed, batches of 64 (1T) | **158.6 MB/s** | 48.6 MB/s (`SentencePiece Unigram 27,760`) | `bn-bpe-58k` (3.3x) |
| Speed, long documents (1T) | **110.5 MB/s** | 55.9 MB/s (`SentencePiece Unigram 27,760`) | `bn-bpe-58k` (2.0x) |
| Lossless compression, all 7 buckets | **1.317 tok/w** (100% round trip) | 1.379 tok/w (`SentencePiece BPE 57,925`, 100% round trip) | `bn-bpe-58k` (4.5% fewer tokens) |
| Memory, load delta / peak RSS | 28.3 / 59.2 MiB | **6.0 / 36.9 MiB** (`SentencePiece BPE 27,760`) | External (`bn-bpe-58k` uses 1.9x to 13.4x less load RAM than mBERT, Qwen3, and XLM-R) |
| Subword BM25 retrieval, unpunctuated queries (MRR@10) | 0.887 to 0.996 | Higher in 3 of 7 buckets (`SentencePiece`, +0.003 to +0.009) | External in 3 buckets; `bn-bpe-58k` in 3; tie in code-mixed |

Only the lossy `sagorsarker` Bangla-BERT used fewer tokens/word on Banglish and Latin-script reviews (reproducing 0.07% and 0% of those texts). Both bundled models matched their Hugging Face exports on all 7,951 checked inputs.

<details>
<summary>Full 15-tokenizer table and per-bucket breakdown (7,935 held-out texts, Apple M5, 1 thread)</summary>

All rows come from the same run ([multi-axis-evaluation.json](https://github.com/iamaber/banglatok/blob/main/benchmarks/results/multi-axis-evaluation.json)). For the separate 10,000-review BanglishRev table, in-domain validation split, and historical `v0.6.0` baseline, see [POPULAR_COMPARISON.md](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md).

| Tokenizer | Vocab | Tokens/word (lower) | Lossless round trip | Texts with UNK | Single MB/s (1T) | Batch-64 MB/s (1T) |
|---|---:|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.317** | **100.0%** | **0** | 132.4 | 158.6 |
| **banglatok `bn-bpe-28k`** | 27,760 | 1.477 | **100.0%** | **0** | **138.8** | **166.7** |
| SentencePiece BPE *(57,925, base corpus)* | 57,925 | 1.379 | 100.0% | 0 | 19.9 | 19.6 |
| SentencePiece Unigram *(57,925, base corpus)* | 57,925 | 1.383 | 100.0% | 0 | 46.7 | 45.7 |
| SentencePiece Unigram *(27,760, base corpus)* | 27,760 | 1.512 | 100.0% | 0 | 49.9 | 48.6 |
| SentencePiece BPE *(27,760, base corpus)* | 27,760 | 1.524 | 100.0% | 0 | 18.6 | 18.6 |
| MuRIL (Google) | 197,258 | 1.555 | 47.6% | 581 | 9.8 | 9.8 |
| Bangla-BERT (sagorsarker) | 101,975 | 1.664 | 0.7% | 5,843 | 7.6 | 7.7 |
| BanglaBERT (csebuetnlp) | 32,000 | 1.706 | 48.7% | 834 | 10.3 | 10.4 |
| BNLP `bn_spm` (SentencePiece) | 50,000 | 1.765 | 85.3% | 761 | 43.5 | 42.4 |
| XLM-R / multilingual-E5 / BGE-M3 | 250,002 | 1.929 | 93.9% | 30 | 7.7 | 7.7 |
| tiktoken `o200k_base` (GPT-4o) | 200,019 | 2.025 | 100.0% | 0 | 31.2 | 14.3 |
| mBERT cased | 119,547 | 2.393 | 47.2% | 1,032 | 8.6 | 8.8 |
| Qwen3 | 151,669 | 4.622 | 100.0% | 0 | 6.5 | 6.5 |
| tiktoken `cl100k_base` (GPT-4) | 100,277 | 5.209 | 100.0% | 0 | 20.4 | 11.3 |

**Tokens per word by bucket (lower is better):**

| Tokenizer | Bangla | Banglish | English | Code-mixed | Lossless round trip |
|---|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | **1.355** | **1.324** | **1.004** | **1.437** | **100.0%** |
| **banglatok `bn-bpe-28k`** | 1.534 | 1.477 | 1.101 | 1.603 | **100.0%** |
| SentencePiece Unigram 57,925 | 1.377 | 1.346 | 1.353 | 1.486 | 100.0% |
| BanglaBERT (csebuetnlp) | 1.436 | 2.327 | 1.759 | 2.005 | 48.7% |
| XLM-R / multilingual-E5 / BGE-M3 | 2.201 | 1.848 | 1.381 | 2.007 | 93.9% |
| `tiktoken o200k_base` | 2.422 | 1.825 | 1.188 | 2.072 | 100.0% |
| Qwen3 | 6.921 | 2.033 | 1.247 | 3.984 | 100.0% |

</details>

### 2. Operations and hardware comparison (`bn-bpe-58k`, Apple M5 vs Linux `x86_64` + NVIDIA L4)

Measured on the 10,000 BanglishRev reviews (median of 10 passes after 3 warmups) on a 10-core Apple M5 and a 12-vCPU Linux `x86_64` host with an NVIDIA L4 (PyTorch `2.14.1+cu130`, CUDA `13.0`). See [POPULAR_COMPARISON.md](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md) for `bn-bpe-28k` and single-thread decode rows.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops.svg">
    <img alt="Chart comparing core operations on Apple M5 arm64 vs Linux x86_64, NVIDIA L4 GPU transfer throughput, and early-stop max_length=64 docs/s speedups" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops.svg" width="100%">
  </picture>
</p>

| Workload | Apple M5 (`arm64`, 10T) | Linux `x86_64` (12 vCPU) + `NVIDIA L4` |
|---|---:|---:|
| `encode(text)` (1T) | 115.8 MB/s (15.3M tok/s) | 28.3 MB/s (3.7M tok/s) |
| `encode_batch(..., batch=1024, all threads)` | 305.5 MB/s (40.4M tok/s) | 83.4 MB/s (11.0M tok/s) |
| `decode_batch(..., batch=1024, all threads)` | 454.3 MB/s (60.0M tok/s) | 130.6 MB/s (17.3M tok/s) |
| `count_tokens_batch(..., batch=1024, all threads)` | 695.1 MB/s (91.8M tok/s) | 221.2 MB/s (29.2M tok/s) |
| `tok(long_docs, max_length=64, 1T)` early stop vs full encode (100 docs, 13 KB each) | **0.32 ms** vs 10.24 ms (`312.8k docs/s`, **32.0x** wall-time speedup) | **1.53 ms** vs 40.00 ms (`65.2k docs/s`, **26.1x** wall-time speedup) |
| `tok(batch=1024, max_length=512, return_tensors="np")` (+ L4 H2D) | 453.3 MB/s (CPU only) | 54.8 MB/s CPU / 54.4 MB/s + `.to("cuda")` |

**Notes:** On `long_docs` with `max_length=64`, early-stop truncation encodes only the first 62 content tokens plus `<s>`/`</s>` (~3.6% of each 13 KB document) and skips the rest of the text, so the table reports wall time and `docs/s` rather than dividing full-document bytes by truncated time. SentencePiece baselines trained only on the original base corpus (without the added dialect/private/synthetic data). Submit measurements from other CPUs or GPUs with the [benchmark report template](https://github.com/iamaber/banglatok/issues/new?template=benchmark_report.yml).

## Recipes

- [Load with `transformers`](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#hugging-face):
  ```python
  from transformers import AutoTokenizer

  hf = AutoTokenizer.from_pretrained("iamaber/banglatok-bn-bpe-58k")  # identical IDs
  ```
  Or export a custom BPE model with `tok.save_huggingface(directory)`.
- [Tokenize a `datasets` split](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#tokenize-a-dataset-with-hugging-face-datasets):
  ```python
  tokenized = dataset.map(lambda batch: tok(batch["text"], max_length=512), batched=True)
  ```
- [Initialize a new GPT-2 model](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#train-a-small-language-model-from-scratch):
  ```python
  from transformers import GPT2Config, GPT2LMHeadModel
  from banglatok import BOS_ID, EOS_ID, PAD_ID

  model = GPT2LMHeadModel(GPT2Config(vocab_size=tok.vocab_size, n_embd=256, n_layer=4,
                                     n_head=4, bos_token_id=BOS_ID, eos_token_id=EOS_ID,
                                     pad_token_id=PAD_ID))
  ```
- See the guides for [token budgets](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#count-tokens-and-stay-within-a-budget), [PyTorch DataLoaders](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#feed-a-pytorch-dataloader), and [threads vs processes](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#threads-and-processes) (use `spawn` or `forkserver`, not `fork()`).

## Training data and custom models

The bundled `v3` models trained on the [base corpus](https://huggingface.co/datasets/iamaber/banglatok-training-corpus) (563,476 Wikipedia, Tatoeba, and BanglaTLit records) plus dialect transcripts (Ben-10, FeniVerse v1, BD-Dialect v2), a permitted private speech dataset (not redistributed), and synthetic Banglish, all deduplicated against evaluation splits. See [Models](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) for record counts, checksums, and source terms.

Train your own Unigram or v3 BPE model from a clone using `cmd/bntok` (see the [training guide](https://github.com/iamaber/banglatok/blob/main/docs/TRAINING_AND_RESEARCH.md)):

```sh
go run ./cmd/bntok train -algorithm bpe -pretok unicode-v1 \
  -stage1-vocab 360 -vocab 400 -stage2-word-only \
  -input examples/training-records.jsonl -out models/toy-v3.json
banglatok -m models/toy-v3.json --json 'আমি বাংলা বলি। ami bangla boli'
```

## Documentation

| Document | Contents |
|---|---|
| [`iamaber/banglatok-embed-base`](https://huggingface.co/iamaber/banglatok-embed-base) | 107M retrieval embedding model trained natively on `bn-bpe-28k` ([GitHub](https://github.com/iamaber/banglatok-embed)) |
| [Project website](https://iamaber.github.io/banglatok/) | Quickstart, benchmarks, playground, and links to guides |
| [Launch article](https://iamaber.github.io/banglatok/articles/fast-lossless-bangla-tokenizer/) | Historical `v0.4.1` write-up on Bangla, Banglish, and mixed-script splitting |
| [User guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md) | Install, API, command line, Hugging Face, recipes, and troubleshooting |
| [Models](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) | How bundled models were built, training sources, checksums, downstream proof, and limitations |
| [Clean-room v4 plan](https://github.com/iamaber/banglatok/blob/main/docs/V4_CLEAN_ROOM_PLAN.md) | Engineering plan for `Apache-2.0` / `MIT` clean-room `v4` vocabularies for `banglatok-embed-base v2` |
| [Full benchmark report](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md) | All 15 tokenizers, BanglishRev and in-domain splits, arm64 vs x86_64 + NVIDIA L4 tables |
| [Training guide](https://github.com/iamaber/banglatok/blob/main/docs/TRAINING_AND_RESEARCH.md) | Training custom models, corpus format, and model contract |
| [Training dataset](https://huggingface.co/datasets/iamaber/banglatok-training-corpus) | Downloadable base splits, sources, attribution, and licenses |

## Contributing and citation

See [CONTRIBUTING.md](https://github.com/iamaber/banglatok/blob/main/CONTRIBUTING.md), [CODE_OF_CONDUCT.md](https://github.com/iamaber/banglatok/blob/main/CODE_OF_CONDUCT.md), [SECURITY.md](https://github.com/iamaber/banglatok/blob/main/SECURITY.md), and [RELEASING.md](https://github.com/iamaber/banglatok/blob/main/docs/RELEASING.md). If you use banglatok or its models, please cite [CITATION.cff](https://github.com/iamaber/banglatok/blob/main/CITATION.cff).

## License

| Component | License | Source |
|---|---|---|
| Software, docs, demo model | MIT | [LICENSE](https://github.com/iamaber/banglatok/blob/main/LICENSE) |
| Bundled `v3` models (`bn-bpe-58k`, `bn-bpe-28k`) | CC BY-SA 4.0 | [MODEL_LICENSE.md](https://github.com/iamaber/banglatok/blob/main/MODEL_LICENSE.md) |
| Go native runtime in wheels | BSD-3-Clause | [THIRD_PARTY_NOTICES.md](https://github.com/iamaber/banglatok/blob/main/THIRD_PARTY_NOTICES.md) |

The SPDX expression is `MIT AND BSD-3-Clause AND CC-BY-SA-4.0`. Training corpus text retains its source terms; the Python package does not include the training corpus.

The bundled `v3` vocabularies stay frozen under `CC-BY-SA-4.0` to preserve token-ID compatibility with `iamaber/banglatok-embed-base` `v1`. See the [clean-room v4 plan](https://github.com/iamaber/banglatok/blob/main/docs/V4_CLEAN_ROOM_PLAN.md) for the upcoming `Apache-2.0` / `MIT` vocabulary build targeting `banglatok-embed-base v2`.
