# Comparison with popular Bangla-capable tokenizers

This is one run on an Apple M5 (arm64, 10 cores), macOS 27, Python 3.12, on 29 November 2026. The raw result is [results/popular-comparison.json](results/popular-comparison.json). [compare_popular.py](compare_popular.py) runs the comparison. Every timing in the tables is **single-threaded**. A later section reports multi-core banglatok batches.

**Summary.** On text from a source it never trained on:

- `bn-bpe-58k` gives the shortest lossless sequences among tokenizers people use for Bangla today. It emits 23% fewer tokens than BanglaBERT and `o200k_base`, 21% fewer than XLM-R/mE5/BGE-M3, 8% fewer than MuRIL and 62% fewer than Qwen3.
- `bn-bpe-58k` is 2.8% shorter than same-size SentencePiece Unigram and 2.6% shorter than SentencePiece BPE. Those baselines were trained on the original corpus only, so part of this gap is the added training data.
- `bn-bpe-28k` is 0.4% shorter than the original-data SentencePiece Unigram 28k baseline and 0.8% shorter than the BPE one.
- Most of the advantage over popular tokenizers therefore comes from the training data and vocabulary size, not from the algorithm.
- banglatok is the fastest tokenizer tested. Across single calls and batches of 64, it is 2.3 to 3.0× as fast as SentencePiece Unigram, 5.9 to 7.5× as fast as SentencePiece BPE, 2.8 to 9.7× as fast as tiktoken `o200k_base`, and about 12 to 21× as fast as Hugging Face `tokenizers`.
- Both bundled models reproduce every input exactly.

## Unseen-source BanglishRev product reviews

These are 10,000 unique, naturally written e-commerce reviews (12–2,000 characters) from [BanglishRev](https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset) (CC BY-NC-SA 4.0). They were sampled deterministically from the first 64 MiB of `reviews v1.json` (SHA-256 `553b8e1e…`), which is 1,297,966 UTF-8 bytes. None of this source is in our training data. Buckets are by script: Bengali only, Latin only (English and Banglish), and mixed.

Speed is MB/s for single calls / batches of 64, median of 5 passes.

| Tokenizer | Vocab | Tokens/word | Lossless round trip | Texts with UNK | MB/s |
|---|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.371** | **100%** | **0** | **103.1** / 122.6 |
| banglatok `bn-bpe-28k` | 27,760 | 1.566 | 100% | 0 | **103.1** / **122.8** |
| SentencePiece Unigram 57,925, original data | 57,925 | 1.410 | 100% | 0 | 43.2 / 41.1 |
| SentencePiece BPE 57,925, original data | 57,925 | 1.407 | 100% | 0 | 17.5 / 17.3 |
| SentencePiece Unigram 27,760, original data | 27,760 | 1.572 | 100% | 0 | 44.7 / 43.5 |
| SentencePiece BPE 27,760, original data | 27,760 | 1.578 | 100% | 0 | 16.5 / 16.4 |
| BNLP bn_spm (SentencePiece) | 50,000 | 1.825 | 80.14% | 1,932 | 39.9 / 39.1 |
| tiktoken o200k_base (GPT-4o) | 200,019 | 1.780 | 100% | 0 | 36.8 / 12.7 |
| tiktoken cl100k_base (GPT-4) | 100,277 | 4.027 | 100% | 0 | 24.2 / 9.7 |
| BanglaBERT (csebuetnlp) | 32,000 | 1.771 | 51.10% | 1,110 | 8.9 / 9.1 |
| Bangla-BERT (sagorsarker) | 101,975 | 1.507 | 0.32% | 7,410 | 6.7 / 6.8 |
| MuRIL (Google) | 197,258 | 1.498 | 47.94% | 1,617 | 8.6 / 8.7 |
| mBERT cased | 119,547 | 2.122 | 47.97% | 1,706 | 8.0 / 8.0 |
| XLM-R / multilingual-E5 / BGE-M3 | 250,002 | 1.740 | 98.16% | 109 | 6.4 / 6.4 |
| Qwen3 | 151,669 | 3.588 | 100% | 0 | 6.0 / 5.9 |

| Tokenizer | Bengali script | Latin script | Mixed script |
|---|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 1.362 | 1.372 | **1.403** |
| banglatok `bn-bpe-28k` | 1.586 | 1.544 | 1.621 |
| SentencePiece Unigram 57,925, original data | 1.397 | 1.414 | 1.440 |
| SentencePiece BPE 57,925, original data | 1.392 | 1.415 | 1.428 |
| SentencePiece Unigram 27,760, original data | 1.571 | 1.565 | 1.614 |
| SentencePiece BPE 27,760, original data | 1.569 | 1.580 | 1.610 |
| BNLP bn_spm | 1.396 | 2.157 | 1.545 |
| tiktoken o200k_base | 2.254 | 1.420 | 2.050 |
| BanglaBERT | **1.343** | 2.099 | 1.515 |
| Bangla-BERT (sagorsarker) | 1.866 | **1.234** | 1.705 |
| MuRIL | 1.499 | 1.499 | 1.486 |
| XLM-R / mE5 / BGE-M3 | 2.024 | 1.520 | 1.927 |
| Qwen3 | 6.282 | 1.504 | 5.323 |

Two tokenizers beat ours on a single script, and both lose text. BanglaBERT is 1.4% shorter on Bengali-only text, but it reproduces only half of all inputs. Sagorsarker's Bangla-BERT is shorter on Latin-script text because it lowercases and strips accents; it reproduces 0.32% of inputs and emits `[UNK]` in 74% of them. Among lossless tokenizers, `bn-bpe-58k` is the most compact on every script.

## In-domain frozen validation split

These are the 14,779 validation records from [data/CORPUS.md](../data/CORPUS.md): 3,013,257 bytes in Bangla, Banglish, code-mixed and English buckets. All models trained on our data saw the training split of the same sources, so this corpus favors them over the published tokenizers. The unseen-source tables above are the fairer comparison. Speed is MB/s for single calls / batches of 64.

| Tokenizer | Vocab | Tokens/word | Lossless round trip | Texts with UNK | MB/s |
|---|---:|---:|---:|---:|---:|
| **banglatok `bn-bpe-58k`** | 57,925 | **1.377** | **100%** | **0** | **134.3 / 153.4** |
| banglatok `bn-bpe-28k` | 27,760 | 1.556 | 100% | 0 | 133.0 / 152.8 |
| SentencePiece Unigram 57,925, original data | 57,925 | 1.384 | 100% | 0 | 45.2 / 44.4 |
| SentencePiece BPE 57,925, original data | 57,925 | 1.381 | 100% | 0 | 19.3 / 19.0 |
| SentencePiece Unigram 27,760, original data | 27,760 | 1.495 | 100% | 0 | 48.5 / 47.6 |
| SentencePiece BPE 27,760, original data | 27,760 | 1.512 | 100% | 0 | 18.3 / 18.0 |
| BNLP bn_spm | 50,000 | 1.861 | 87.95% | 647 | 42.3 / 41.8 |
| tiktoken o200k_base | 200,019 | 2.153 | 100% | 0 | 32.8 / 14.9 |
| tiktoken cl100k_base | 100,277 | 5.430 | 100% | 0 | 23.9 / 12.1 |
| BanglaBERT | 32,000 | 1.791 | 50.35% | 1,579 | 10.4 / 10.4 |
| Bangla-BERT (sagorsarker) | 101,975 | 1.698 | 0.64% | 11,971 | 7.8 / 7.8 |
| MuRIL | 197,258 | 1.629 | 50.19% | 352 | 9.9 / 9.8 |
| mBERT cased | 119,547 | 2.481 | 49.89% | 1,641 | 8.7 / 8.7 |
| XLM-R / mE5 / BGE-M3 | 250,002 | 2.035 | 91.60% | 20 | 7.5 / 7.4 |
| Qwen3 | 151,669 | 4.852 | 100% | 0 | 6.5 / 6.5 |

In-domain, `bn-bpe-58k` is 0.5% shorter than same-size SentencePiece Unigram and 0.3% shorter than BPE.
The original-data 28k SentencePiece baselines are 2.8–3.9% shorter than
`bn-bpe-28k` here, because this split matches their training data.

On 16 authored stress cases (emoji, ZWJ/ZWNJ, NUL, combining marks, other scripts, literal `<unk>`/`▁` text, URLs and an empty string), both bundled models, both tiktoken encodings and Qwen3 reproduce all 16. The SentencePiece baselines reproduce 15, XLM-R 11, BNLP 8, mBERT 6, BanglaBERT and MuRIL 5, and sagorsarker's Bangla-BERT 1.

## banglatok batches on every core

`encode_batch` spreads large batches across native worker threads. The harness times it separately, on all 10 cores, in batches of 1,024 texts. Before timing, it checks that the multi-threaded IDs equal a one-thread encode of the same texts. No other tokenizer was measured this way, so these numbers are not a comparison.

| Corpus | Model | 10 threads |
|---|---|---:|
| Unseen-source reviews | `bn-bpe-58k` | 258.6 MB/s |
| Unseen-source reviews | `bn-bpe-28k` | 244.3 MB/s |
| In-domain validation | `bn-bpe-58k` | 333.6 MB/s |
| In-domain validation | `bn-bpe-28k` | 321.5 MB/s |

These numbers vary between runs. A run an hour earlier measured 239 and 224 MB/s on the reviews, so treat them as approximate. Ten threads give far less than ten times the one-thread batch speed: the Go encoder scales across cores, but building the Python ID lists holds the GIL and runs on one core.

## Method

- **Same input for everyone.** Text is NFC- and whitespace-normalized once, before any candidate sees it. "Lossless round trip" means `decode(encode(text)) == text` on that normalized text. Tokens per word divides all emitted IDs, without special tokens, by whitespace-separated words.
- **Timing.** The comparison tables are single-threaded: `TOKENIZERS_PARALLELISM=false`, `RAYON_NUM_THREADS=1`, `num_threads=1` for banglatok, SentencePiece and tiktoken batches. Each value is the median of five full passes, with candidate and mode order shuffled on every pass. Timed work runs from the public encode call to a Python list of integer IDs. Hugging Face models use their Rust `tokenizers` backend directly, the fastest path they offer. Batches hold 64 texts. Model loading and quality checks are not timed.
- **SentencePiece baselines.** [train_sentencepiece_baselines.py](train_sentencepiece_baselines.py) trains SentencePiece Unigram and BPE on the original corpus's normalized training split with byte fallback, `character_coverage=1.0`, identity normalization, and a total vocabulary equal to each bundled model's (27,760 and 57,925). Settings and model hashes are in [results/sentencepiece-baselines.json](results/sentencepiece-baselines.json). They are not published packages.
- **Candidates.** BNLP's `SentencepieceTokenizer` wraps exactly this `bn_spm.model`; an earlier run measured the wrapper itself with identical IDs. Multilingual-E5 and BGE-M3 use the XLM-R tokenizer unchanged. Versions: sentencepiece 0.2.3, tiktoken 0.14.0, tokenizers 0.23.3, transformers 5.22.2.
- **Determinism.** Tokens per word, losslessness and UNK counts are deterministic. Speeds vary from run to run.

## Limitations

- The benchmark used one machine, warm caches and five repeats per run.
- The SentencePiece baselines use the original corpus only. They did not see the dialect, private internal or synthetic Banglish data the bundled models add, so the gap to them is not a pure algorithm comparison.
- Fewer tokens means shorter sequences and lower compute or API cost per text. It does not by itself mean better downstream accuracy. Our vocabularies only help an encoder or LLM that was trained or adapted to use them.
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

Either corpus may be omitted; the harness evaluates whichever files exist.
