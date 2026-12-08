<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/banglatok-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/banglatok-wordmark.svg">
    <img src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/banglatok-wordmark.svg" alt="banglatok" width="360" height="85">
  </picture>
</p>

<p align="center">
  <strong>Lossless subword tokenizers for Bangla, English, Banglish, and text that mixes them.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/banglatok/"><img alt="PyPI" src="https://img.shields.io/pypi/v/banglatok"></a>
  <a href="https://github.com/iamaber/banglatok/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamaber/banglatok/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10 through 3.15" src="https://img.shields.io/badge/python-3.10%E2%80%933.15-blue">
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

banglatok encodes Bengali script, Banglish and English. Banglish is Bengali written in Latin script. The Python package uses a Go library and has no Python runtime dependencies.

```python
from banglatok import Tokenizer

tok = Tokenizer.from_pretrained()
pieces = tok.tokenize("meetingটা ১০টায়, don't be late 🙂")
# [' meeting', 'টা', ' ১০', 'টায়', ',', ' don', "'t", ' be late', ' 🙂']
```

| What banglatok does | Details |
|---|---|
| Fewer tokens | On unseen BanglishRev reviews, `bn-bpe-58k` emits 25% fewer tokens than GPT-4o's `o200k_base`, 24% fewer than BanglaBERT, 23% fewer than XLM-R / multilingual-E5 / BGE-M3, 11% fewer than MuRIL, and 63% fewer than Qwen3. |
| Lossless round trip | `decode(encode(text))` returns NFC-normalized text with collapsed whitespace. The tokenizer encodes characters missing from the vocabulary as UTF-8 bytes instead of emitting `<unk>`. It preserves case, joiners, combining marks and emoji. |
| CPU throughput | With `v0.6.1` on an Apple M5, the two bundled models encode reviews at 115.8 to 118.7 MB/s on one thread, 146.1 to 148.4 MB/s in batches of 64, and 305.5 to 310.5 MB/s across 10 cores. Across single calls and batches of 64 with `v0.6.0`, banglatok ran 1.8 to 2.2 times as fast as SentencePiece Unigram and 2.1 to 7.3 times as fast as tiktoken `o200k_base`. |
| Python package | The `cp310-abi3` C extension calls the Go library. The package falls back to `ctypes` if the extension is unavailable and ships `py.typed`. Threads can share a tokenizer. The Hugging Face `tokenizers` export returns the same token IDs. |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark.svg">
    <img alt="Bar chart: banglatok bn-bpe-58k uses 1.34 tokens per word and encodes at 79.6 MB/s on one thread, against 1.41 and 44.0 MB/s for SentencePiece Unigram and 1.78 and 37.1 MB/s for tiktoken o200k_base" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark.svg" width="100%">
  </picture>
</p>

<p align="center">
  <i>The benchmark used 10,000 unseen BanglishRev reviews on one Apple M5 thread. It ran on <code>v0.6.0</code> before the <code>v0.6.1</code> performance changes. See the <a href="https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md">method and limitations</a>.</i>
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

Wheels support CPython 3.10 through 3.15 on Linux `x86_64` and `aarch64`, macOS `x86_64` and `arm64`, and Windows `x86_64`. Source builds require Go 1.24.9 or newer and a C compiler. See the [install guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#install) for platform requirements.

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

| Model | Vocabulary size | Tokens per word on reviews | Single-thread speed on M5 | Best for |
|---|---:|---:|---:|---|
| **`bn-bpe-58k`** | 57,925 | **1.340** | 115.8 MB/s | Fewer tokens per word |
| `bn-bpe-28k` | 27,760 | 1.499 | **118.7 MB/s** | Smaller embedding tables |

`bn-bpe-58k` is the default. Both models use version 3 BPE. They store the leading space as part of each word-initial token instead of storing a second copy without the space. The `unicode-v1` pre-tokenizer separates scripts, digits and punctuation. The second merge stage combines frequent words into phrases without joining digits or punctuation. See [Models](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) for vocabulary sizes at each stage.

Download [`bn-bpe-58k`](https://huggingface.co/iamaber/banglatok-bn-bpe-58k) or [`bn-bpe-28k`](https://huggingface.co/iamaber/banglatok-bn-bpe-28k) from Hugging Face. Try either model in the [banglatok playground](https://huggingface.co/spaces/iamaber/banglatok-playground).

> These vocabularies assign different token IDs than BanglaBERT and XLM-R. Use them to train a new model or adapt an existing model's embeddings. Do not use them with an unchanged encoder.

## Benchmarks

### 1. Cross-tokenizer comparison (`Apple M5 arm64`, single thread)

The benchmark used 10,000 unseen [BanglishRev](https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset) reviews with 1,297,966 UTF-8 bytes of text. The reviews include Bengali, English, Banglish and mixed scripts. The table reports the median of five passes on an Apple M5 with Python 3.12. The benchmark ran on 2 December 2026 with `v0.6.0`, before the `v0.6.1` encoder and C extension changes.

| Tokenizer | Vocabulary size | Tokens per word | Lossless round trip | Texts with unknown tokens | Single call MB/s | Batch of 64 MB/s |
|---|---:|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.340** | **100%** | **0** | 79.6 | **91.8** |
| **banglatok `bn-bpe-28k`** | 27,760 | 1.499 | **100%** | **0** | **82.0** | 91.3 |
| SentencePiece Unigram *(57,925, base corpus)* | 57,925 | 1.410 | 100% | 0 | 44.0 | 41.0 |
| BNLP `bn_spm` (SentencePiece) | 50,000 | 1.825 | 80.1% | 1,932 | 40.4 | 39.3 |
| tiktoken `o200k_base` (GPT-4o) | 200,019 | 1.780 | 100% | 0 | 37.1 | 12.6 |
| BanglaBERT (csebuetnlp) | 32,000 | 1.771 | 51.1% | 1,110 | 9.1 | 9.1 |
| MuRIL (Google) | 197,258 | 1.498 | 47.9% | 1,617 | 8.8 | 8.8 |
| XLM-R / multilingual-E5 / BGE-M3 | 250,002 | 1.740 | 98.2% | 109 | 6.5 | 6.4 |
| Qwen3 | 151,669 | 3.588 | 100% | 0 | 6.0 | 5.9 |

On all 10 M5 cores, `bn-bpe-58k` encoded batches of 1,024 reviews at 235.3 MB/s and `bn-bpe-28k` reached 227.3 MB/s. On the in-domain validation split, the same models reached 293.7 and 284.5 MB/s, respectively.

<details>
<summary>Full comparison of 15 tokenizers, including SentencePiece BPE and Unigram at both vocabulary sizes, cl100k_base, Bangla-BERT and mBERT</summary>

| Tokenizer | Vocabulary size | Tokens per word | Lossless round trip | Texts with unknown tokens | Single call MB/s | Batch of 64 MB/s |
|---|---:|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.340** | **100%** | **0** | 79.6 | **91.8** |
| **banglatok `bn-bpe-28k`** | 27,760 | 1.499 | **100%** | **0** | **82.0** | 91.3 |
| SentencePiece Unigram *(57,925, base corpus)* | 57,925 | 1.410 | 100% | 0 | 44.0 | 41.0 |
| SentencePiece BPE *(57,925, base corpus)* | 57,925 | 1.407 | 100% | 0 | 17.7 | 17.4 |
| SentencePiece Unigram *(27,760, base corpus)* | 27,760 | 1.572 | 100% | 0 | 45.4 | 44.1 |
| SentencePiece BPE *(27,760, base corpus)* | 27,760 | 1.578 | 100% | 0 | 16.6 | 16.3 |
| BNLP `bn_spm` (SentencePiece) | 50,000 | 1.825 | 80.1% | 1,932 | 40.4 | 39.3 |
| tiktoken `o200k_base` (GPT-4o) | 200,019 | 1.780 | 100% | 0 | 37.1 | 12.6 |
| tiktoken `cl100k_base` (GPT-4) | 100,277 | 4.027 | 100% | 0 | 24.4 | 9.6 |
| BanglaBERT (csebuetnlp) | 32,000 | 1.771 | 51.1% | 1,110 | 9.1 | 9.1 |
| Bangla-BERT (sagorsarker) | 101,975 | 1.507 | 0.3% | 7,410 | 6.8 | 6.8 |
| MuRIL (Google) | 197,258 | 1.498 | 47.9% | 1,617 | 8.8 | 8.8 |
| XLM-R / multilingual-E5 / BGE-M3 | 250,002 | 1.740 | 98.2% | 109 | 6.5 | 6.4 |
| mBERT cased | 119,547 | 2.122 | 48.0% | 1,706 | 8.0 | 8.1 |
| Qwen3 | 151,669 | 3.588 | 100% | 0 | 6.0 | 5.9 |

</details>

#### Tokens per word by script

| Tokenizer | Bengali script | Latin (English & Banglish) | Mixed script | Lossless round trip |
|---|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | **1.338** | **1.335** | **1.384** | **100%** |
| **banglatok `bn-bpe-28k`** | 1.489 | 1.497 | 1.552 | **100%** |
| `tiktoken o200k_base` | 2.254 | 1.420 | 2.050 | 100% |
| BanglaBERT (csebuetnlp) | 1.343 | 2.099 | 1.515 | 51.1% |
| XLM-R / multilingual-E5 / BGE-M3 | 2.024 | 1.520 | 1.927 | 98.2% |
| Qwen3 | 6.282 | 1.504 | 5.323 | 100% |

### 2. Tokenizer operations and GPU transfer

Tokenization runs on the CPU. This benchmark measures `bn-bpe-58k` with `v0.6.1` on the same 10,000 BanglishRev reviews. It ran on a 10-core Apple M5 and a 12-vCPU Linux `x86_64` host with an NVIDIA L4, PyTorch `2.14.1+cu130` and CUDA `13.0`. It reports the median of 10 timed passes after three warmups. The `long_docs` workload joins the reviews into 100 documents of 100 reviews each. At `max_length=64`, the encoder stops after about 3.6% of each document. The throughput calculation divides the full input size in bytes by wall time. The last row measures tokenization with `return_tensors="np"`, transfer with `torch.from_numpy(...).to("cuda")` and a `torch.cuda.synchronize()` call.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops.svg">
    <img alt="Chart comparing core operations on Apple M5 arm64 vs Linux x86_64, NVIDIA L4 GPU transfer throughput, and bounded max_length=64 speedups" src="https://raw.githubusercontent.com/iamaber/banglatok/main/assets/benchmark-ops.svg" width="100%">
  </picture>
</p>

| Workload | Apple M5 (`arm64`, 10 cores) | Linux `x86_64` (12 vCPU) + `NVIDIA L4` |
|---|---:|---:|
| `encode(text)` (1T) | 115.8 MB/s (15.3M tok/s) | 28.3 MB/s (3.7M tok/s) |
| `encode_batch(..., batch=64, num_threads=1)` | 146.1 MB/s (19.3M tok/s) | 36.8 MB/s (4.9M tok/s) |
| `encode_batch(..., batch=1024, all threads)` | 305.5 MB/s (40.4M tok/s) | 83.4 MB/s (11.0M tok/s) |
| `decode_batch(..., batch=64, num_threads=1)` | 382.8 MB/s (50.6M tok/s) | 106.5 MB/s (14.1M tok/s) |
| `decode_batch(..., batch=1024, all threads)` | 454.3 MB/s (60.0M tok/s) | 130.6 MB/s (17.3M tok/s) |
| `count_tokens_batch(..., batch=1024, all threads)` | 695.1 MB/s (91.8M tok/s) | 221.2 MB/s (29.2M tok/s) |
| `tok(long_docs, max_length=64, num_threads=1)` vs full encode | **4,091.3** vs 127.7 MB/s (32.0×) | **853.1** vs 32.7 MB/s (26.1×) |
| `tok(batch=1024, max_length=512, return_tensors="np")` (CPU) | 453.3 MB/s (66.9M tok/s) | 54.8 MB/s (8.1M tok/s) |
| Host-to-device transfer only, batch 1,024 (`.to("cuda")` + sync) | Not applicable | 150.1 MB/s (22.1M tok/s) |
| CPU tokenization with `return_tensors="np"` and transfer to the NVIDIA L4 | Not applicable | 54.4 MB/s (8.0M tok/s) |

CPU tokenization limits throughput on the NVIDIA L4 host. Tokenization alone ran at 54.8 MB/s. Tokenization and transfer together ran at 54.4 MB/s, while transfer alone ran at 150.1 MB/s. The [full report](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md) includes `bn-bpe-28k` results and single-thread `decode(ids)` throughput.

### 3. Multi-axis trade-offs (speed, compression, memory, and lexical retrieval)

The evaluator ran on 7,935 held-out texts: 4,726 from the frozen test split and 3,209 BanglishRev reviews outside the main review sample. The texts cover Bangla, Banglish, English and mixed scripts. It ran once with `v0.6.1` model files on an Apple M5 with one thread, and each speed is the median of five passes. `bn-bpe-58k` was faster than every external tokenizer on short texts and long documents, and used the fewest tokens among lossless tokenizers. It used more memory than SentencePiece, and same-size SentencePiece scored slightly higher in 3 of 7 subword-BM25 retrieval buckets. See the [raw results](https://github.com/iamaber/banglatok/blob/main/benchmarks/results/multi-axis-evaluation.json).

| Axis | `bn-bpe-58k` | Best external tokenizer tested | Winner |
|---|---:|---:|---|
| Speed, short single calls (1T) | **132.4 MB/s** | 49.9 MB/s (`SentencePiece Unigram 27,760`) | `bn-bpe-58k` (2.7×) |
| Speed, batches of 64 (1T) | **158.6 MB/s** | 48.6 MB/s (`SentencePiece Unigram 27,760`) | `bn-bpe-58k` (3.3×) |
| Speed, long-document single calls (1T) | **110.5 MB/s** | 55.9 MB/s (`SentencePiece Unigram 27,760`) | `bn-bpe-58k` (2.0×) |
| Lossless compression, all 7 buckets | **1.317 tokens/word** (100% round trip) | 1.379 tokens/word (`SentencePiece BPE 57,925`, 100% round trip) | `bn-bpe-58k` (4.5% fewer tokens) |
| Memory, load delta / peak RSS | 28.3 / 59.2 MiB | **6.0 / 36.9 MiB** (`SentencePiece BPE 27,760`) | External (22 MiB less; `bn-bpe-58k` loads with 1.9× to 13.4× less memory than mBERT, Qwen3 and XLM-R) |
| Subword BM25 retrieval, unpunctuated queries (MRR@10, 120 queries per bucket) | 0.887 to 0.996 | Higher in 3 of 7 buckets (same-size SentencePiece, +0.003 to +0.009) | External in English, Latin-script reviews and mixed script; `bn-bpe-58k` in 3 buckets; tie in code-mixed |

Only the lossy sagorsarker Bangla-BERT used fewer tokens per word, on Banglish and Latin-script reviews. It reproduced 0.07% and 0% of those texts. Both bundled models matched their Hugging Face exports on all 7,951 checked inputs.

### How to read these benchmarks

- `bn-bpe-58k` emits 4.9% fewer tokens than SentencePiece Unigram at the same vocabulary size. `bn-bpe-28k` emits 4.6% fewer. The SentencePiece baselines use only the original training corpus. The comparison includes differences in both training data and tokenizer design. With `v0.6.0`, banglatok ran 1.8 to 2.2 times as fast as SentencePiece Unigram on one thread.
- On Bengali-script reviews, `bn-bpe-58k` uses 1.338 tokens per word and BanglaBERT uses 1.343. Across all reviews, BanglaBERT reproduces 51.1% of normalized inputs. The sagorsarker Bangla-BERT model lowercases Latin text and reproduces 0.3% of normalized inputs. In each script group, `bn-bpe-58k` uses the fewest tokens per word among lossless tokenizers.
- The cross-tokenizer comparison used `v0.6.0`. The operations benchmark used `v0.6.1` with the same version 3 models, `bn-bpe-58k` and `bn-bpe-28k`. Token counts match across the benchmarks.
- Shorter sequences reduce computation and let more text fit within the same token limit. They do not establish better task accuracy.
- Use the [benchmark report template](https://github.com/iamaber/banglatok/issues/new?template=benchmark_report.yml) to submit measurements from other CPUs or GPUs.

## Recipes

- [Load the bundled model with `transformers`](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#hugging-face):
  ```python
  from transformers import AutoTokenizer

  hf = AutoTokenizer.from_pretrained("iamaber/banglatok-bn-bpe-58k")  # identical IDs
  ```
  Or export a custom BPE model with `tok.save_huggingface(directory)`.
- [Tokenize a dataset with `datasets`](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#tokenize-a-dataset-with-hugging-face-datasets):
  ```python
  tokenized = dataset.map(lambda batch: tok(batch["text"], max_length=512), batched=True)
  ```
- [Initialize a new GPT-2 model for training](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#train-a-small-language-model-from-scratch):
  ```python
  from transformers import GPT2Config, GPT2LMHeadModel
  from banglatok import BOS_ID, EOS_ID, PAD_ID

  model = GPT2LMHeadModel(GPT2Config(vocab_size=tok.vocab_size, n_embd=256, n_layer=4,
                                     n_head=4, bos_token_id=BOS_ID, eos_token_id=EOS_ID,
                                     pad_token_id=PAD_ID))
  ```
- See the guides for [token budgets](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#count-tokens-and-stay-within-a-budget), [PyTorch DataLoaders](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#feed-a-pytorch-dataloader), and [threads and processes](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md#threads-and-processes). Threads can share a `Tokenizer`. Worker processes must start with `spawn` or `forkserver` instead of `fork()`.

## Training data

The [base corpus](https://huggingface.co/datasets/iamaber/banglatok-training-corpus) has 563,476 training records, 14,779 validation records, and 16,712 test records from Bengali Wikipedia, Tatoeba, and BanglaTLit. `bn-bpe-28k` uses a deduplicated base and adds Global Voices Bengali under CC BY 3.0 and Storybooks Bangladesh under CC BY 3.0 or 4.0. Both models also use these sources:

| Addition | Records | Notes & license |
|---|---:|---|
| [Ben-10](https://huggingface.co/datasets/bengaliAI/Ben-10) dialect transcripts | 12,171 | Bengali.AI speech transcripts (filtered); CC0 1.0 |
| FeniVerse v1 & BD-Dialect v2 | 1,057 | 497 Feni + 560 regional dialect records; CC BY 4.0 |
| Private speech transcript dataset | 2,649 | Used with owner's permission; not redistributed |
| Synthetic Banglish | 4,656 | Generated in Latin script from Ben-10 & internal transcripts |

The training process deduplicates added records against the evaluation splits. The project does not publish the combined training files because they include private data. See [Models](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) for checksums and the [dataset card](https://huggingface.co/datasets/iamaber/banglatok-training-corpus) for source terms.

## Train your own

Run `cmd/bntok` from a repository clone to train a Unigram or BPE model on a JSON Lines corpus. Load the trained model with `Tokenizer(path)`. For example:

```sh
go run ./cmd/bntok train -algorithm bpe -pretok unicode-v1 \
  -stage1-vocab 360 -vocab 400 -stage2-word-only \
  -input examples/training-records.jsonl -out models/toy-v3.json
banglatok -m models/toy-v3.json --json 'আমি বাংলা বলি। ami bangla boli'
```

The [training guide](https://github.com/iamaber/banglatok/blob/main/docs/TRAINING_AND_RESEARCH.md) explains the corpus format, version 3 pre-tokenization, SuperBPE training and the model format.

## Documentation

| Document | Contents |
|---|---|
| [Project website](https://iamaber.github.io/banglatok/) | Quickstart, benchmarks, playground and links to guides |
| [Launch article](https://iamaber.github.io/banglatok/articles/fast-lossless-bangla-tokenizer/) | How banglatok splits Bangla, Banglish and mixed text |
| [User guide](https://github.com/iamaber/banglatok/blob/main/docs/USAGE.md) | Install, API, command line, Hugging Face, recipes, troubleshooting |
| [Models](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) | How the bundled models were built, checksums, limitations |
| [Full benchmark report](https://github.com/iamaber/banglatok/blob/main/benchmarks/POPULAR_COMPARISON.md) | All 15 tokenizers, per-script & in-domain splits, arm64 vs x86_64 + NVIDIA L4 tables |
| [Training guide](https://github.com/iamaber/banglatok/blob/main/docs/TRAINING_AND_RESEARCH.md) | Training custom models, corpus format, model contract |
| [Training dataset](https://huggingface.co/datasets/iamaber/banglatok-training-corpus) | Downloadable base splits, sources, attribution, and licenses |

## Contributing

The [contribution guide](https://github.com/iamaber/banglatok/blob/main/CONTRIBUTING.md) lists build and test instructions. Follow the [code of conduct](https://github.com/iamaber/banglatok/blob/main/CODE_OF_CONDUCT.md) and ask questions in [GitHub Discussions](https://github.com/iamaber/banglatok/discussions). Use the [security policy](https://github.com/iamaber/banglatok/blob/main/SECURITY.md) to report vulnerabilities and the [release procedure](https://github.com/iamaber/banglatok/blob/main/docs/RELEASING.md) to publish a release. Submit independent benchmark results with the template above, including results on Windows and Linux `arm64`.

## Citation

If you use banglatok or its models, cite banglatok using [CITATION.cff](https://github.com/iamaber/banglatok/blob/main/CITATION.cff).

## License

| Component | License | Source |
|---|---|---|
| Software, docs, demo model | MIT | [LICENSE](https://github.com/iamaber/banglatok/blob/main/LICENSE) |
| Bundled models (`bn-bpe-58k`, `bn-bpe-28k`) | CC BY-SA 4.0 | [MODEL_LICENSE.md](https://github.com/iamaber/banglatok/blob/main/MODEL_LICENSE.md) |
| Go native runtime in wheels | BSD-3-Clause | [THIRD_PARTY_NOTICES.md](https://github.com/iamaber/banglatok/blob/main/THIRD_PARTY_NOTICES.md) |

The SPDX expression is `MIT AND BSD-3-Clause AND CC-BY-SA-4.0`. Training corpus text retains its source terms. The Python package does not include the training corpus.
