<p align="center">
  <img src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/banglatok-wordmark.svg" alt="banglatok" width="280">
</p>

<p align="center">
  <strong>Fast, lossless subword tokenizers for Bangla, English and Banglish (romanized Bengali), including code-mixed text.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/banglatok/"><img alt="PyPI" src="https://img.shields.io/pypi/v/banglatok"></a>
  <a href="https://github.com/iamaber/banglatok/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamaber/banglatok/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10–3.15" src="https://img.shields.io/badge/python-3.10%E2%80%933.15-blue">
  <a href="https://huggingface.co/spaces/iamaber/banglatok-playground"><img alt="Playground" src="https://img.shields.io/badge/Hugging%20Face-playground-FFD21E"></a>
  <a href="#license"><img alt="License" src="https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY--SA%204.0-lightgrey"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/iamaber/banglatok-playground">Playground</a> ·
  <a href="https://iamaber.github.io/banglatok/">Documentation</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://pypi.org/project/banglatok/">PyPI</a>
</p>

---

banglatok splits real Bangla text—the way people actually type it across scripts—into short, reversible token sequences with a zero-dependency Go native engine.

```python
from banglatok import Tokenizer

tok = Tokenizer.from_pretrained()
pieces = tok.tokenize("meetingটা ১০টায়, don't be late 🙂")
# ['meeting', 'টা', ' ১০', 'টায়', ',', " don't", ' be', ' late', ' 🙂']
```

| Why banglatok? | Summary |
|---|---|
| **Fewer tokens** | On unseen BanglishRev reviews, `bn-bpe-58k` emits **23% fewer tokens** than BanglaBERT and GPT-4o's `o200k_base`, **21% fewer** than XLM-R / mE5 / BGE-M3, **8% fewer** than MuRIL, and **62% fewer** than Qwen3. |
| **100% lossless round trip** | `decode(encode(text))` reproduces the normalized text (NFC + collapsed/trimmed whitespace) for every input. Never emits `<unk>`; unseen characters fall back to UTF-8 bytes; preserves case, ZWJ/ZWNJ, combining marks, and emoji. |
| **Fast on CPU** | On one Apple M5 thread, both models encode reviews at **103–106 MB/s** (**124 MB/s** in batches of 64) and reach **259 MB/s** across 10 cores — **2.3–3.0×** SentencePiece Unigram and **2.8–10.0×** `tiktoken o200k_base`. |
| **Zero dependencies** | Compiled Go engine accessed via `ctypes`. No runtime Python dependencies, typed (`py.typed`), thread-safe, and outputs match exported Hugging Face `tokenizers` JSON files ID-for-ID. |

<p align="center">
  <picture align="center">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark.svg">
    <img alt="Bar chart: banglatok bn-bpe-58k uses 1.37 tokens per word and encodes at 103.3 MB/s on one thread, against 1.41 and 44.0 MB/s for SentencePiece Unigram and 1.78 and 37.4 MB/s for tiktoken o200k_base" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark.svg" width="100%">
  </picture>
</p>

<p align="center">
  <i>Maintainer-run on Apple M5 (`arm64`): 10,000 unseen BanglishRev product reviews (single thread). <a href="https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md">Method and limitations</a>.</i>
</p>

## Install

Using [uv](https://docs.astral.sh/uv/) (recommended) or `pip`:

```sh
uv add banglatok                  # add to a uv project
uv pip install banglatok          # install into the active venv
uvx banglatok "আমি বাংলা বলি"       # run the CLI without installing
```

```sh
pip install banglatok
```

Prebuilt wheels cover CPython 3.10–3.15 on Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `arm64`) and Windows (`x86_64`). Source builds require Go 1.24.9+ and a C compiler ([install guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#install)).

## Quickstart

### Python API

```python
from banglatok import Tokenizer

tok = Tokenizer.from_pretrained()                    # default "bn-bpe-58k"; also "bn-bpe-28k"
ids = tok.encode("আমি বাংলায় গান গাই। ami banglay gaan gai")
tok.decode(ids)                                      # 'আমি বাংলায় গান গাই। ami banglay gaan gai'

tok.encode_batch(["আমি ভালো আছি", "kemon acho?"])     # batch encode in one native call
tok.count_tokens("অনেক লম্বা লেখা…")                  # token count without allocating an ID list

# Model-ready batch with <s> … </s>, max_length truncation, and <pad>:
batch = tok(["আমি ভালো আছি", "hi"], max_length=128, padding=True)
batch["input_ids"], batch["attention_mask"]
```

### Command line

```sh
$ banglatok "আমি বাংলা বলি"
আমি |  বাংলা |  বলি

$ echo "ami bangla boli" | banglatok --ids
4400 33899 34413

$ banglatok --count --model bn-bpe-28k < lines.txt    # one count per line
```

See the [user guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md) for normalization rules, special tokens, threads vs processes, and the complete API reference.

## Models

| Model | Vocab | Tokens / word (reviews) ↓ | Single-thread speed | Best for |
|---|---:|---:|---:|---|
| **`bn-bpe-58k`** *(default)* | 57,925 | **1.371** | 103.3 MB/s | Shortest sequences and maximum context efficiency |
| **`bn-bpe-28k`** | 27,760 | 1.566 | **106.2 MB/s** | Smaller embedding tables (~half vocab size) |

Both are BPE vocabularies with **space fusion** (a leading space and following subword share one ID, eliminating standalone space tokens without reserving markers like `▁`). Compared with `0.3.0`, both add dialect speech transcripts, a private internal dataset, and synthetic Banglish (`bn-bpe-28k` also adds Global Voices Bengali and Storybooks Bangladesh).

Models are also hosted on Hugging Face ([`bn-bpe-58k`](https://huggingface.co/iamaber/banglatok-bn-bpe-58k), [`bn-bpe-28k`](https://huggingface.co/iamaber/banglatok-bn-bpe-28k)) and testable in the browser on the [banglatok playground](https://huggingface.co/spaces/iamaber/banglatok-playground).

> [!NOTE]
> Token IDs differ from pretrained encoders such as BanglaBERT or XLM-R. Use these vocabularies when pretraining or adapting embeddings—swapping into an unchanged encoder will not improve accuracy.

## Benchmarks

### 1. Cross-tokenizer comparison (`Apple M5 arm64`, single thread)

Evaluated on 10,000 unseen e-commerce reviews from [BanglishRev](https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset) (`1,297,966` UTF-8 bytes across Bengali, English, Banglish, and mixed script; measured 2 December 2026 on Apple M5 `arm64`, Python 3.12, median of 5 passes).

| Tokenizer | Vocab | Tokens/word ↓ | Lossless ↑ | UNK texts ↓ | Single MB/s ↑ | Batch (64) MB/s ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.371** | **100%** | **0** | 103.3 | **124.3** |
| **banglatok `bn-bpe-28k`** | 27,760 | 1.566 | **100%** | **0** | **106.2** | 123.7 |
| SentencePiece Unigram *(58k, base corpus)* | 57,925 | 1.410 | 100% | 0 | 44.0 | 41.4 |
| BNLP `bn_spm` (SentencePiece) | 50,000 | 1.825 | 80.1% | 1,932 | 40.6 | 39.0 |
| tiktoken `o200k_base` (GPT-4o) | 200,019 | 1.780 | 100% | 0 | 37.4 | 12.5 |
| BanglaBERT (csebuetnlp) | 32,000 | 1.771 | 51.1% | 1,110 | 9.1 | 9.2 |
| MuRIL (Google) | 197,258 | 1.498 | 47.9% | 1,617 | 8.7 | 8.8 |
| XLM-R / multilingual-E5 / BGE-M3 | 250,002 | 1.740 | 98.2% | 109 | 6.5 | 6.5 |
| Qwen3 | 151,669 | 3.588 | 100% | 0 | 6.0 | 6.0 |

On all 10 M5 cores, batches of 1,024 reviews reached **258.6 MB/s** (`bn-bpe-58k`) and **245.5 MB/s** (`bn-bpe-28k`).

<details>
<summary>Full 15-tokenizer comparison table (including 28k/58k SentencePiece BPE/Unigram, cl100k_base, Bangla-BERT, mBERT)</summary>

| Tokenizer | Vocab | Tokens/word ↓ | Lossless ↑ | UNK texts ↓ | Single MB/s ↑ | Batch (64) MB/s ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.371** | **100%** | **0** | 103.3 | **124.3** |
| **banglatok `bn-bpe-28k`** | 27,760 | 1.566 | **100%** | **0** | **106.2** | 123.7 |
| SentencePiece Unigram *(57,925, base corpus)* | 57,925 | 1.410 | 100% | 0 | 44.0 | 41.4 |
| SentencePiece BPE *(57,925, base corpus)* | 57,925 | 1.407 | 100% | 0 | 17.8 | 17.4 |
| SentencePiece Unigram *(27,760, base corpus)* | 27,760 | 1.572 | 100% | 0 | 45.5 | 43.4 |
| SentencePiece BPE *(27,760, base corpus)* | 27,760 | 1.578 | 100% | 0 | 16.6 | 16.4 |
| BNLP `bn_spm` (SentencePiece) | 50,000 | 1.825 | 80.1% | 1,932 | 40.6 | 39.0 |
| tiktoken `o200k_base` (GPT-4o) | 200,019 | 1.780 | 100% | 0 | 37.4 | 12.5 |
| tiktoken `cl100k_base` (GPT-4) | 100,277 | 4.027 | 100% | 0 | 24.7 | 9.7 |
| BanglaBERT (csebuetnlp) | 32,000 | 1.771 | 51.1% | 1,110 | 9.1 | 9.2 |
| Bangla-BERT (sagorsarker) | 101,975 | 1.507 | 0.3% | 7,410 | 6.8 | 6.9 |
| MuRIL (Google) | 197,258 | 1.498 | 47.9% | 1,617 | 8.7 | 8.8 |
| XLM-R / multilingual-E5 / BGE-M3 | 250,002 | 1.740 | 98.2% | 109 | 6.5 | 6.5 |
| mBERT cased | 119,547 | 2.122 | 48.0% | 1,706 | 8.0 | 8.1 |
| Qwen3 | 151,669 | 3.588 | 100% | 0 | 6.0 | 6.0 |

</details>

**Compression by script (tokens per word ↓):**

| Tokenizer | Bengali script | Latin (English & Banglish) | Mixed script | Lossless round trip |
|---|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 1.362 | **1.372** | **1.403** | **100%** |
| **banglatok `bn-bpe-28k`** | 1.586 | 1.544 | 1.621 | **100%** |
| `tiktoken o200k_base` | 2.254 | 1.420 | 2.050 | 100% |
| BanglaBERT (csebuetnlp) | **1.343** | 2.099 | 1.515 | 51.1% |
| XLM-R / mE5 / BGE-M3 | 2.024 | 1.520 | 1.927 | 98.2% |
| Qwen3 | 6.282 | 1.504 | 5.323 | 100% |

### 2. Operations & GPU input pipeline (`Apple M5 arm64` vs `Linux x86_64 + NVIDIA L4`)

Tokenization runs on CPU. The chart and table compare `bn-bpe-58k` across an **Apple M5 (`arm64`, 10 cores)** and a **Linux `x86_64` host (8 vCPU) + NVIDIA L4 GPU** (`PyTorch 2.15.0+cu132`, `CUDA 13.2`) on the same 10,000 BanglishRev reviews (3 warmups, median of 10 passes). GPU rows measure **CPU tokenization (`return_tensors="np"`) plus host-to-device copy (`torch.from_numpy(...).to("cuda")` with `torch.cuda.synchronize()`)**.

<p align="center">
  <picture align="center">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops.svg">
    <img alt="Chart comparing core operations on Apple M5 arm64 vs Linux x86_64, NVIDIA L4 GPU transfer throughput, and bounded max_length=64 speedups" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops.svg" width="100%">
  </picture>
</p>

| Workload | Apple M5 (`arm64`, 10 cores) | Linux `x86_64` (8 vCPU) + `NVIDIA L4` |
|---|---:|---:|
| `encode(text)` (1T) | 118.1 MB/s (16.0M tok/s) | 25.8 MB/s (3.5M tok/s) |
| `encode_batch(..., batch=64, num_threads=1)` | 141.2 MB/s (19.1M tok/s) | 37.0 MB/s (5.0M tok/s) |
| `encode_batch(..., batch=1024, all threads)` | 244.7 MB/s (33.1M tok/s) | 62.5 MB/s (8.5M tok/s) |
| `decode_batch(..., batch=64, num_threads=1)` | 131.6 MB/s (17.8M tok/s) | 32.6 MB/s (4.4M tok/s) |
| `decode_batch(..., batch=1024, all threads)` | 164.1 MB/s (22.2M tok/s) | 38.0 MB/s (5.1M tok/s) |
| `count_tokens_batch(..., batch=1024, all threads)` | 468.8 MB/s (63.3M tok/s) | 126.0 MB/s (17.0M tok/s) |
| `tok(long_docs, max_length=64, num_threads=1)` vs full encode | **1,248.1** vs 116.5 MB/s (10.7×) | **343.1** vs 27.9 MB/s (12.3×) |
| `tok(batch=1024, max_length=512, return_tensors="np")` (CPU) | 333.1 MB/s (50.1M tok/s) | 68.6 MB/s (10.3M tok/s) |
| GPU H2D transfer only, batch 1,024 (`.to("cuda")` + sync) | — | 194.1 MB/s (29.2M tok/s) |
| End-to-end CPU `return_tensors="np"` + `.to("cuda")` (`NVIDIA L4`) | — | 33.8 MB/s (5.1M tok/s) |

Because isolated host-to-device transfer on the `NVIDIA L4` runs at **194.1 MB/s**, GPU feeding is bounded by Python/PyTorch tensor materialization and PCIe copy rather than CPU tokenization. Full `bn-bpe-28k` numbers and per-pass notes appear in the [full report](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md).

### How to read these benchmarks

- **Compression vs speed:** `bn-bpe-58k` is 2.8% shorter than same-size SentencePiece Unigram trained on the base corpus (part of which comes from added dialect/Banglish training data); the native Go implementation drives the 2.3–3.0× throughput lead.
- **Lossless vs lossy:** BanglaBERT is 1.4% shorter on Bengali-only text (at 51.1% round trip) and sagorsarker's Bangla-BERT lowercases Latin text (0.3% round trip overall). Among lossless tokenizers, `bn-bpe-58k` is most compact on every script.
- **Downstream models:** Shorter sequences cut compute and extend effective context length; they do not automatically raise task accuracy without training/adaptation.
- **Independent results:** Reproducible runs on other CPUs/GPUs are welcome via the [benchmark report template](https://github.com/iamaber/banglatok/issues/new?template=benchmark_report.yml).

## Recipes

Each snippet links to its full tested guide in [docs/USAGE.md](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md).

- **Load in `transformers`** ([guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#hugging-face)):
  ```python
  from transformers import AutoTokenizer

  hf = AutoTokenizer.from_pretrained("iamaber/banglatok-bn-bpe-58k")  # identical IDs
  ```
  Or export a custom BPE model with `tok.save_huggingface(directory)`.
- **Tokenize a `datasets` dataset** ([guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#tokenize-a-dataset-with-hugging-face-datasets)):
  ```python
  tokenized = dataset.map(lambda batch: tok(batch["text"], max_length=512), batched=True)
  ```
- **Train a GPT-2 model from scratch** ([guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#train-a-small-language-model-from-scratch)):
  ```python
  from transformers import GPT2Config, GPT2LMHeadModel
  from banglatok import BOS_ID, EOS_ID, PAD_ID

  model = GPT2LMHeadModel(GPT2Config(vocab_size=tok.vocab_size, n_embd=256, n_layer=4,
                                     n_head=4, bos_token_id=BOS_ID, eos_token_id=EOS_ID,
                                     pad_token_id=PAD_ID))
  ```
- **Budgets, DataLoaders & multiprocessing:** [count tokens against a budget](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#count-tokens-and-stay-within-a-budget), [feed a PyTorch DataLoader](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#feed-a-pytorch-dataloader), and [threads vs processes](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#threads-and-processes) (threads share one `Tokenizer`; worker processes must use `spawn` or `forkserver`, never `fork()`).

## Training data

Base corpus: [`iamaber/banglatok-training-corpus`](https://huggingface.co/datasets/iamaber/banglatok-training-corpus) (563,476 train / 14,779 validation / 16,712 test records from Bengali Wikipedia, Tatoeba, and BanglaTLit). `bn-bpe-28k` deduplicates that base and adds Global Voices Bengali (CC BY 3.0) and Storybooks Bangladesh (CC BY 3.0/4.0). Both models add:

| Addition | Records | Notes & license |
|---|---:|---|
| [Ben-10](https://huggingface.co/datasets/bengaliAI/Ben-10) dialect transcripts | 12,171 | Bengali.AI speech transcripts (filtered); CC0 1.0 |
| FeniVerse v1 & BD-Dialect v2 | 1,057 | 497 Feni + 560 regional dialect records; CC BY 4.0 |
| Private speech transcript dataset | 2,649 | Used with owner's permission; not redistributed |
| Synthetic Banglish | 4,656 | Generated in Latin script from Ben-10 & internal transcripts |

All additions were deduplicated against evaluation splits. Combined training files are not published due to the private dataset; checksums are in [docs/MODELS.md](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) and source terms on the [dataset card](https://huggingface.co/datasets/iamaber/banglatok-training-corpus).

## Train your own

From a clone of this repo, `cmd/bntok` trains Unigram or BPE vocabularies from JSONL and `Tokenizer(path)` loads them directly:

```sh
go run ./cmd/bntok train -algorithm bpe -vocab 384 \
  -input examples/training-records.jsonl -out models/toy-bpe.json
banglatok -m models/toy-bpe.json --json 'আমি বাংলা বলি। ami bangla boli'
python benchmarks/build_fused_model.py --base models/toy-bpe.json --budget 512 \
  --training examples/training-records.jsonl --output models/toy-fused.json
```

See [docs/TRAINING_AND_RESEARCH.md](https://github.com/iamaber/banglatok/blob/main/docs/TRAINING_AND_RESEARCH.md) for the corpus schema, fusion pipeline, and model contract.

## Documentation

| Document | Contents |
|---|---|
| [Project website](https://iamaber.github.io/banglatok/) | Quick start, benchmarks, playground and documentation hub |
| [Launch article](https://iamaber.github.io/banglatok/articles/fast-lossless-bangla-tokenizer/) | Why Bangla, Banglish and code-mixed text need a purpose-built tokenizer |
| [User guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md) | Install, API, command line, Hugging Face, recipes, troubleshooting |
| [Models](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) | How the bundled models were built, checksums, limitations |
| [Full benchmark report](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md) | All 15 tokenizers, per-script & in-domain splits, arm64 vs x86_64 + NVIDIA L4 tables |
| [Training guide](https://github.com/iamaber/banglatok/blob/main/docs/TRAINING_AND_RESEARCH.md) | Training custom models, corpus format, model contract |
| [Training dataset](https://huggingface.co/datasets/iamaber/banglatok-training-corpus) | Downloadable base splits, sources, attribution and licenses |

## Contributing

[CONTRIBUTING.md](https://github.com/iamaber/banglatok/blob/main/CONTRIBUTING.md) explains how to build, test and contribute ([Code of Conduct](https://github.com/iamaber/banglatok/blob/main/CODE_OF_CONDUCT.md), [GitHub Discussions](https://github.com/iamaber/banglatok/discussions), [SECURITY.md](https://github.com/iamaber/banglatok/blob/main/SECURITY.md), [RELEASING.md](https://github.com/iamaber/banglatok/blob/main/docs/RELEASING.md)). Independent benchmark runs, especially on Windows and Linux `arm64`, are welcome.

## Citation

If you use banglatok or its models, cite it with the metadata in [CITATION.cff](https://github.com/iamaber/banglatok/blob/main/CITATION.cff).

## License

| Component | License | Source |
|---|---|---|
| Software, docs, demo model | MIT | [LICENSE](https://github.com/iamaber/banglatok/blob/main/LICENSE) |
| Bundled models (`bn-bpe-58k`, `bn-bpe-28k`) | CC BY-SA 4.0 | [MODEL_LICENSE.md](https://github.com/iamaber/banglatok/blob/main/MODEL_LICENSE.md) |
| Go native runtime in wheels | BSD-3-Clause | [THIRD_PARTY_NOTICES.md](https://github.com/iamaber/banglatok/blob/main/THIRD_PARTY_NOTICES.md) |

SPDX expression: `MIT AND BSD-3-Clause AND CC-BY-SA-4.0`. Training corpus text keeps its source-specific terms and is not distributed inside the Python package.
