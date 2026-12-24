# Comparison with popular Bangla-capable tokenizers

[compare_popular.py](compare_popular.py) ran the cross-tokenizer comparison on 2 December 2026 (`v0.6.0` baseline) on one Apple M5 thread with macOS 27 and Python 3.12. See [results/popular-comparison.json](results/popular-comparison.json) for those raw measurements. For the `v0.7.0` runtime across all 15 tokenizers on 7,935 held-out texts (where `bn-bpe-58k` reaches `139.4 MB/s` single-thread), see [results/multi-axis-evaluation.json](results/multi-axis-evaluation.json). The operations benchmark below ran `v0.7.0` on the same M5, and an earlier `v0.6.1+` runtime on a 12-vCPU Linux `x86_64` host with an NVIDIA L4. It measured batch encoding across cores, decoding, token counting, early-stop encoding with a token limit, and transfers to the GPU.

Neither bundled model trained on BanglishRev. The benchmark found the following on BanglishRev reviews:

- `bn-bpe-58k` emits the fewest tokens among the lossless tokenizers tested. It emits 25% fewer tokens than `o200k_base`, 24% fewer than BanglaBERT, 23% fewer than XLM-R / multilingual-E5 / BGE-M3, 11% fewer than MuRIL and 63% fewer than Qwen3. On Bengali-script reviews, `bn-bpe-58k` uses 1.338 tokens per word and BanglaBERT uses 1.343. Their overall round-trip rates are 100% and 51.1%, respectively.
- At the same vocabulary size, `bn-bpe-58k` emits 4.9% fewer tokens than SentencePiece Unigram and 4.8% fewer than SentencePiece BPE. For `bn-bpe-28k`, the differences are 4.6% and 5.1%. The SentencePiece baselines used only the original corpus. The comparison does not separate the effects of the added data from those of `unicode-v1` and word-only SuperBPE.
- banglatok encoded text faster than every other tokenizer tested. Across single calls and batches of 64, it ran 1.8 to 2.2 times as fast as SentencePiece Unigram, 4.5 to 5.6 times as fast as SentencePiece BPE, 2.1 to 7.3 times as fast as tiktoken `o200k_base` and about 8.7 to 15.5 times as fast as Hugging Face `tokenizers`.
- Both bundled models reproduce all normalized inputs in this benchmark.

## Unseen-source BanglishRev product reviews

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

## In-domain frozen validation split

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

[results/operations-comparison.json](results/operations-comparison.json) has the raw measurements. [plot_operations.py](plot_operations.py) draws the summary chart. [measure_operations.py](measure_operations.py) took the Apple M5 measurements on 24 December 2026 with `v0.7.0`. The Linux and GPU measurements are from 5 December 2026, before `v0.6.3`. The script that took them is not in the repository, so the GPU rows cannot be reproduced from a checkout. Because the two hosts ran different versions, the columns do not isolate the hardware difference.

The Apple M5 suites ran three times, and each published file is the run with the median `bn-bpe-58k` single-call speed. That speed ranged from 134.0 to 144.8 MB/s in the 15-tokenizer suite and from 131.6 to 134.7 MB/s here.

The benchmark uses the same 10,000 BanglishRev reviews for both bundled models. The reviews have 1,297,966 UTF-8 bytes. The SHA-256 digest of the ordered inputs starts with `24267460`. `bn-bpe-58k` emits 171,483 tokens and `bn-bpe-28k` emits 191,752 tokens. The benchmark takes the median of 10 timed passes after three warmups on each host:

- Apple M5 with 10 `arm64` cores, macOS 27 and Python 3.12.13.
- Linux `x86_64` container with 12 virtual CPUs, `Linux-6.6.159+`, Python 3.13.16, an NVIDIA L4, PyTorch `2.14.1+cu130` and CUDA `13.0`.

The host CPU runs the tokenizer. The `long_docs` test joins consecutive blocks of 100 reviews into 100 documents with 1,307,866 UTF-8 bytes (~13.1 KB per document). It compares full encoding with `encode_batch(..., num_threads=1)` against `tok(long_docs, max_length=64, padding=True, num_threads=1)`. The bounded call stops after encoding 62 content tokens plus `<s>`/`</s>` per document, about 3.6% of the input. Because early-stop truncation skips the remaining ~96.4% of each document, the `long_docs` rows report wall time, `docs/s`, and wall-time speedup rather than dividing full-document bytes by truncated time. For the GPU rows, the benchmark calls `tok(..., max_length=512, padding=True, return_tensors="np")`. It transfers `input_ids` and `attention_mask` with `torch.from_numpy(...).to("cuda")` and finishes with `torch.cuda.synchronize()`.

### `bn-bpe-58k`

| Operation | Apple M5 (`arm64`, 10T) | Linux `x86_64` (12 vCPU) + `NVIDIA L4` |
|---|---:|---:|
| `encode(text)` (1T) | 133.6 MB/s (17.6M tok/s) | 28.3 MB/s (3.7M tok/s) |
| `encode_batch` 64 (1T) | 171.1 MB/s (22.6M tok/s) | 36.8 MB/s (4.9M tok/s) |
| `encode_batch` 1,024 (all threads) | 403.1 MB/s (53.2M tok/s) | 83.4 MB/s (11.0M tok/s) |
| `decode(ids)` (1T) | 204.7 MB/s (27.0M tok/s) | 48.1 MB/s (6.4M tok/s) |
| `decode_batch` 64 (1T) | 359.9 MB/s (47.5M tok/s) | 106.5 MB/s (14.1M tok/s) |
| `decode_batch` 1,024 (all threads) | 463.0 MB/s (61.2M tok/s) | 130.6 MB/s (17.3M tok/s) |
| `count_tokens(text)` (1T) | 170.3 MB/s (22.5M tok/s) | 40.8 MB/s (5.4M tok/s) |
| `count_tokens_batch` 1,024 (all threads) | 800.6 MB/s (105.8M tok/s) | 221.2 MB/s (29.2M tok/s) |
| `long_docs` full `encode_batch` (100 docs, 1T) | 6.34 ms (15.8k docs/s, 206.2 MB/s) | 40.00 ms (2.5k docs/s, 32.7 MB/s) |
| `long_docs` `max_length=64` early stop (100 docs, 1T) | 0.22 ms (455.7k docs/s, 28.9x faster) | 1.53 ms (65.2k docs/s, 26.1x faster) |
| `tok(..., return_tensors="np")` batch 64 (1T) | 170.8 MB/s (25.2M tok/s) | 30.2 MB/s (4.5M tok/s) |
| `tok(..., return_tensors="np")` batch 1,024 (all threads) | 432.2 MB/s (63.8M tok/s) | 54.8 MB/s (8.1M tok/s) |
| Host-to-device transfer only, batch 1,024 (`.to("cuda")` + sync) | Not applicable | 150.1 MB/s (22.1M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 64 (1T) | Not applicable | 22.6 MB/s (3.3M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 1,024 (12T) | Not applicable | 54.4 MB/s (8.0M tok/s) |

### `bn-bpe-28k`

| Operation | Apple M5 (`arm64`, 10T) | Linux `x86_64` (12 vCPU) + `NVIDIA L4` |
|---|---:|---:|
| `encode(text)` (1T) | 129.0 MB/s (19.1M tok/s) | 28.9 MB/s (4.3M tok/s) |
| `encode_batch` 64 (1T) | 166.4 MB/s (24.6M tok/s) | 38.2 MB/s (5.7M tok/s) |
| `encode_batch` 1,024 (all threads) | 388.8 MB/s (57.4M tok/s) | 90.0 MB/s (13.3M tok/s) |
| `decode(ids)` (1T) | 196.7 MB/s (29.1M tok/s) | 48.0 MB/s (7.1M tok/s) |
| `decode_batch` 64 (1T) | 341.6 MB/s (50.5M tok/s) | 103.0 MB/s (15.2M tok/s) |
| `decode_batch` 1,024 (all threads) | 439.6 MB/s (64.9M tok/s) | 130.7 MB/s (19.3M tok/s) |
| `count_tokens(text)` (1T) | 168.3 MB/s (24.9M tok/s) | 40.8 MB/s (6.0M tok/s) |
| `count_tokens_batch` 1,024 (all threads) | 801.7 MB/s (118.4M tok/s) | 230.1 MB/s (34.0M tok/s) |
| `long_docs` full `encode_batch` (100 docs, 1T) | 6.53 ms (15.3k docs/s, 200.4 MB/s) | 39.92 ms (2.5k docs/s, 32.8 MB/s) |
| `long_docs` `max_length=64` early stop (100 docs, 1T) | 0.19 ms (517.6k docs/s, 33.8x faster) | 1.47 ms (68.0k docs/s, 27.2x faster) |
| `tok(..., return_tensors="np")` batch 64 (1T) | 169.4 MB/s (27.6M tok/s) | 34.4 MB/s (5.6M tok/s) |
| `tok(..., return_tensors="np")` batch 1,024 (all threads) | 439.9 MB/s (71.8M tok/s) | 82.5 MB/s (13.5M tok/s) |
| Host-to-device transfer only, batch 1,024 (`.to("cuda")` + sync) | Not applicable | 138.8 MB/s (22.6M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 64 (1T) | Not applicable | 22.2 MB/s (3.6M tok/s) |
| CPU `return_tensors="np"` + `.to("cuda")`, batch 1,024 (12T) | Not applicable | 60.4 MB/s (9.9M tok/s) |

On the Apple M5, `return_tensors="np"` avoids building a Python list for each sequence. It runs about 7% to 13% faster than `encode_batch` for batches of 1,024. With `bn-bpe-58k`, the rates are 432.2 and 403.1 MB/s, respectively. On the 12-vCPU Colab host with an NVIDIA L4, `bn-bpe-58k` runs at 54.4 MB/s with transfer and 54.8 MB/s without transfer for batches of 1,024. `bn-bpe-28k` runs at 60.4 MB/s with transfer and 82.5 MB/s without transfer. Host-to-device transfer alone runs at 138.8 to 150.1 MB/s.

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
