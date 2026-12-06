# Comparison with popular Bangla-capable tokenizers

[compare_popular.py](compare_popular.py) ran the cross-tokenizer comparison on 2 December 2026 using one thread on an Apple M5 with macOS 27 and Python 3.12. The raw measurements are in [results/popular-comparison.json](results/popular-comparison.json). The separate operations benchmark below was refreshed after the v3 encoder and C-shim optimizations on the same M5 and a 12-vCPU Linux `x86_64` host with an NVIDIA L4. It measured batches across cores, decoding, token counts, bounded encoding and transfers to the GPU.

Neither bundled model trained on BanglishRev. On those reviews, the benchmark found the following:

- `bn-bpe-58k` emits the fewest tokens among the lossless tokenizers tested. It emits 25% fewer tokens than `o200k_base`, 24% fewer than BanglaBERT, 23% fewer than XLM-R / multilingual-E5 / BGE-M3, 11% fewer than MuRIL and 63% fewer than Qwen3. On Bengali-script reviews, `bn-bpe-58k` uses 1.338 tokens per word and BanglaBERT uses 1.343. Their overall round-trip rates are 100% and 51.1%, respectively.
- At the same vocabulary size, `bn-bpe-58k` emits 5.0% fewer tokens than SentencePiece Unigram and 4.8% fewer than SentencePiece BPE. For `bn-bpe-28k`, the differences are 4.6% and 5.0%. The SentencePiece baselines used only the original corpus. The comparison does not separate the effects of the added data from those of `unicode-v1` and word-only SuperBPE.
- banglatok is the fastest tokenizer tested. Across single calls and batches of 64, it is 1.8 to 2.2× as fast as SentencePiece Unigram, 4.5 to 5.6× as fast as SentencePiece BPE, 2.1 to 7.3× as fast as tiktoken `o200k_base`, and about 8.7 to 15.5× as fast as Hugging Face `tokenizers`.
- Both bundled models reproduce all normalized inputs in this benchmark.

## Unseen-source BanglishRev product reviews

The benchmark uses 10,000 unique e-commerce reviews from [BanglishRev](https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset), licensed under CC BY-NC-SA 4.0. The script takes a deterministic sample from the first 64 MiB of `reviews v1.json`, with SHA-256 starting `553b8e1e`. The sample totals 1,297,966 UTF-8 bytes, with reviews between 12 and 2,000 characters. The benchmark groups reviews by script: Bengali only, Latin only and mixed. The Latin group includes English and Banglish.

Speed is MB/s for single calls / batches of 64, median of 5 passes.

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
| XLM-R / mE5 / BGE-M3 | 2.024 | 1.520 | 1.927 |
| Qwen3 | 6.282 | 1.504 | 5.323 |

Only sagorsarker's Bangla-BERT uses fewer tokens per word than `bn-bpe-58k` on Latin-script reviews. It lowercases and strips accents, reproduces 0.32% of normalized reviews and emits `[UNK]` in 74% of reviews. `bn-bpe-58k` uses the fewest tokens per word on Bengali and mixed scripts overall, and on every script among the lossless tokenizers tested.

## In-domain frozen validation split

The frozen validation split contains 14,779 records from the sources in [data/CORPUS.md](../data/CORPUS.md). It totals 3,013,257 bytes across the Bangla, Banglish, code-mixed and English buckets. The bundled models and SentencePiece baselines trained on records from the same sources. Use BanglishRev for a comparison on an unseen source. Speed is in megabytes per second for single calls and batches of 64.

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
| XLM-R / mE5 / BGE-M3 | 250,002 | 2.035 | 91.60% | 20 | 7.6 / 7.6 |
| Qwen3 | 151,669 | 4.852 | 100% | 0 | 6.5 / 6.4 |

In-domain, `bn-bpe-58k` is 3.3% shorter than same-size SentencePiece Unigram and 3.1% shorter than SentencePiece BPE.

On 16 authored stress cases (emoji, ZWJ/ZWNJ, NUL, combining marks, other scripts, literal `<unk>`/`▁` text, URLs and an empty string), both bundled models, both tiktoken encodings and Qwen3 reproduce all 16. The SentencePiece baselines reproduce 15, XLM-R 11, BNLP 8, mBERT 6, BanglaBERT and MuRIL 5, and sagorsarker's Bangla-BERT 1.

## banglatok batches on every core

`encode_batch` distributes large batches across native worker threads. The benchmark times batches of 1,024 texts on all 10 M5 cores. Before timing, it checks that the token IDs match the IDs from a single thread. This section measures only banglatok.

| Corpus | Model | 10 threads |
|---|---|---:|
| Unseen-source reviews | `bn-bpe-58k` | 235.3 MB/s |
| Unseen-source reviews | `bn-bpe-28k` | 227.3 MB/s |
| In-domain validation | `bn-bpe-58k` | 293.7 MB/s |
| In-domain validation | `bn-bpe-28k` | 284.5 MB/s |

An earlier run on the same reviews measured 239 MB/s for `bn-bpe-58k` and 224 MB/s for `bn-bpe-28k`. Throughput with 10 threads is less than 10 times the single-thread rate. The Go encoder runs across cores, but converting the results to Python lists holds Python's global interpreter lock. `return_tensors="np"` writes to flat NumPy buffers instead.

## Operations and GPU input pipeline (`arm64` vs `x86_64` + `NVIDIA L4`)

Raw measurements are in [results/operations-comparison.json](results/operations-comparison.json), and [plot_operations.py](plot_operations.py) renders the summary chart. To measure decode throughput, zero-allocation token counting, bounded prefix encoding (`max_length`), NumPy tensor output, and end-to-end GPU feeding, both bundled models ran across the same 10,000 BanglishRev reviews (`1,297,966` UTF-8 bytes, ordered SHA-256 `24267460…`, `171,483` `bn-bpe-58k` tokens, `191,752` `bn-bpe-28k` tokens) using 3 warmup passes and median of 10 timed passes on two hosts:

- **ARM host:** Apple M5 (`arm64`, 10 cores), macOS 27, Python 3.12.13.
- **x86_64 + GPU host:** Linux `x86_64` container (12 vCPU, `Linux-6.6.159+`), Python 3.13.16, **NVIDIA L4**, PyTorch `2.14.1+cu130`, CUDA `13.0`.

Tokenization in `banglatok` runs on the host CPU. The `long_docs` test joins consecutive blocks of 100 reviews into 100 long documents (`1,307,866` UTF-8 bytes) and compares a full `encode_batch(..., num_threads=1)` pass against `tok(long_docs, max_length=64, padding=True, num_threads=1)` (where MB/s divides total input document bytes by wall time while early-stop only tokenizes the ~3.6% prefix of 62 content tokens per document). GPU rows use `tok(..., max_length=512, padding=True, return_tensors="np")` followed by `torch.from_numpy(...).to("cuda")` for both `input_ids` and `attention_mask` plus `torch.cuda.synchronize()`.

### `bn-bpe-58k`

| Operation | Apple M5 (`arm64`, 10T) | Linux `x86_64` (12 vCPU) + `NVIDIA L4` |
|---|---:|---:|
| `encode(text)` (1T) | 115.8 MB/s (15.3M tok/s) | 28.3 MB/s (3.7M tok/s) |
| `encode_batch` 64 (1T) | 146.1 MB/s (19.3M tok/s) | 36.8 MB/s (4.9M tok/s) |
| `encode_batch` 1,024 (all threads) | 305.5 MB/s (40.4M tok/s) | 83.4 MB/s (11.0M tok/s) |
| `decode(ids)` (1T) | 206.1 MB/s (27.2M tok/s) | 48.1 MB/s (6.4M tok/s) |
| `decode_batch` 64 (1T) | 382.8 MB/s (50.6M tok/s) | 106.5 MB/s (14.1M tok/s) |
| `decode_batch` 1,024 (all threads) | 454.3 MB/s (60.0M tok/s) | 130.6 MB/s (17.3M tok/s) |
| `count_tokens(text)` (1T) | 166.7 MB/s (22.0M tok/s) | 40.8 MB/s (5.4M tok/s) |
| `count_tokens_batch` 1,024 (all threads) | 695.1 MB/s (91.8M tok/s) | 221.2 MB/s (29.2M tok/s) |
| `long_docs` full `encode_batch` (1T) | 127.7 MB/s (16.7M tok/s) | 32.7 MB/s (4.3M tok/s) |
| `long_docs` `max_length=64` (1T) | 4,091.3 MB/s (32.0× faster) | 853.1 MB/s (26.1× faster) |
| `tok(..., return_tensors="np")` batch 64 (1T) | 175.0 MB/s (25.8M tok/s) | 30.2 MB/s (4.5M tok/s) |
| `tok(..., return_tensors="np")` batch 1,024 (all threads) | 453.3 MB/s (66.9M tok/s) | 54.8 MB/s (8.1M tok/s) |
| GPU H2D transfer only, batch 1,024 (`.to("cuda")` + sync) | — | 150.1 MB/s (22.1M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 64 (1T) | — | 22.6 MB/s (3.3M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 1,024 (12T) | — | 54.4 MB/s (8.0M tok/s) |

### `bn-bpe-28k`

| Operation | Apple M5 (`arm64`, 10T) | Linux `x86_64` (12 vCPU) + `NVIDIA L4` |
|---|---:|---:|
| `encode(text)` (1T) | 118.7 MB/s (17.5M tok/s) | 28.9 MB/s (4.3M tok/s) |
| `encode_batch` 64 (1T) | 148.4 MB/s (21.9M tok/s) | 38.2 MB/s (5.7M tok/s) |
| `encode_batch` 1,024 (all threads) | 310.5 MB/s (45.9M tok/s) | 90.0 MB/s (13.3M tok/s) |
| `decode(ids)` (1T) | 207.1 MB/s (30.6M tok/s) | 48.0 MB/s (7.1M tok/s) |
| `decode_batch` 64 (1T) | 366.4 MB/s (54.1M tok/s) | 103.0 MB/s (15.2M tok/s) |
| `decode_batch` 1,024 (all threads) | 465.9 MB/s (68.8M tok/s) | 130.7 MB/s (19.3M tok/s) |
| `count_tokens(text)` (1T) | 163.6 MB/s (24.2M tok/s) | 40.8 MB/s (6.0M tok/s) |
| `count_tokens_batch` 1,024 (all threads) | 692.8 MB/s (102.3M tok/s) | 230.1 MB/s (34.0M tok/s) |
| `long_docs` full `encode_batch` (1T) | 117.2 MB/s (17.2M tok/s) | 32.8 MB/s (4.8M tok/s) |
| `long_docs` `max_length=64` (1T) | 4,163.5 MB/s (35.5× faster) | 889.9 MB/s (27.2× faster) |
| `tok(..., return_tensors="np")` batch 64 (1T) | 168.9 MB/s (27.6M tok/s) | 34.4 MB/s (5.6M tok/s) |
| `tok(..., return_tensors="np")` batch 1,024 (all threads) | 435.6 MB/s (71.1M tok/s) | 82.5 MB/s (13.5M tok/s) |
| GPU H2D transfer only, batch 1,024 (`.to("cuda")` + sync) | — | 138.8 MB/s (22.6M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 64 (1T) | — | 22.2 MB/s (3.6M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 1,024 (12T) | — | 60.4 MB/s (9.9M tok/s) |

On the Apple M5, `return_tensors="np"` avoids building a Python list per sequence and runs about 40–48% faster than `encode_batch` for batches of 1,024 (453.3 vs 305.5 MB/s for `bn-bpe-58k`). On the 12-vCPU Colab L4 host, CPU tokenization + GPU transfer (`batch=1,024`) tracks the host tokenization rate closely (54.4 MB/s vs 54.8 MB/s for `bn-bpe-58k`, and 60.4 MB/s vs 82.5 MB/s for `bn-bpe-28k`), while isolated H2D transfer reaches 138.8–150.1 MB/s.

## Method

- **Input.** The benchmark applies NFC and whitespace normalization before passing text to each tokenizer. A round trip succeeds when `decode(encode(text)) == text` on the normalized text. Tokens per word divides the number of emitted IDs, excluding special tokens, by the number of whitespace-separated words.
- **Timing.** The benchmark sets `TOKENIZERS_PARALLELISM=false` and `RAYON_NUM_THREADS=1` and requests `num_threads=1` for banglatok, SentencePiece and tiktoken batches. It reports the median of five passes and shuffles the tokenizer and mode order on each pass. Timing starts at the encode call and ends when it returns a Python list of integer IDs. The benchmark calls the Rust `tokenizers` backend for Hugging Face models. Each batch holds 64 texts. The benchmark excludes model loading and quality checks.
- **SentencePiece baselines.** [train_sentencepiece_baselines.py](train_sentencepiece_baselines.py) trains SentencePiece Unigram and BPE on the original corpus's normalized training split with byte fallback, `character_coverage=1.0`, identity normalization, and a total vocabulary equal to each bundled model's (27,760 and 57,925). Settings and model hashes are in [results/sentencepiece-baselines.json](results/sentencepiece-baselines.json). They are not published packages.
- **Candidates.** BNLP's `SentencepieceTokenizer` wraps exactly this `bn_spm.model`; an earlier run measured the wrapper itself with identical IDs. Multilingual-E5 and BGE-M3 use the XLM-R tokenizer unchanged. Versions: sentencepiece 0.2.3, tiktoken 0.14.0, tokenizers 0.23.3, transformers 5.22.2.
- **Determinism.** Tokens per word, losslessness and UNK counts are deterministic. Speeds vary from run to run.

## Limitations

- The benchmark used one machine, warm caches and five repeats per run.
- The SentencePiece baselines use the original corpus only. They did not see the dialect, private internal or synthetic Banglish data the bundled models add, so the gap to them is not a pure algorithm comparison.
- Fewer tokens reduce computation and per-token API costs for the same text. The benchmark does not measure task accuracy. A language model must train on these vocabularies or adapt its embeddings to use them.
- Script buckets on BanglishRev do not separate English from Banglish within Latin-script text.
- BanglishRev is review text. Formal domains such as news and law may behave differently.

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
```

You can omit either corpus. The script evaluates the files it finds.
