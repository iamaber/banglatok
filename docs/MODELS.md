# Bundled models

banglatok bundles two models which load offline with
`Tokenizer.from_pretrained(name)`. The package, Python import and command are
all named `banglatok`; the `bn-bpe-*` names select its models. See the
[user guide](USAGE.md#choosing-a-model) for examples.

| Name | Vocabulary | Base BPE | Fused IDs | Use it when |
|---|---:|---:|---:|---|
| `bn-bpe-58k` (default) | 57,925 | 32,000 | 25,925 | You want the shortest sequences |
| `bn-bpe-28k` | 27,760 | 16,000 | 11,760 | You want half the vocabulary |

The vocabulary counts include 4 control IDs and 256 byte-fallback IDs.

Both models replace the previous release of the same name. Token IDs changed
for both, so re-encode any stored IDs.

## Training data

Both models share these additions. They were deduplicated against the frozen
validation and test splits, Ben-10's valid split, 16 held-out YouTube videos
and BanglishRev.

- Ben-10 dialect speech transcripts, 12,171 records. Bengali.AI,
  [bengaliAI/Ben-10](https://huggingface.co/datasets/bengaliAI/Ben-10) at
  `ec1613b99066de1cd92dde0e9f054cbb2905d67f`, CC0 1.0. 431 rows with
  self-introductions, institutions or numbers were removed. Ben-10's valid
  split is held out.
- FeniVerse v1 (Feni dialect), 497 records, doi:10.17632/25r923frfj.1,
  CC BY 4.0.
- BD-Dialect v2 (Chittagong, Noakhali, Sylhet, Rajshahi, Mymensingh), 560
  records, Rahman, Hasan Muna and Prity 2026, doi:10.17632/k769s4vk5z.2,
  CC BY 4.0.
- 2 Cents Podcast YouTube automatic captions (Bengali), 2,649 records from
  training videos. The channel owner gave permission to train on them and to
  distribute the resulting model files. No viewer comments were used, and
  the channel's video descriptions were not used as training text. 16 videos
  are held out for evaluation. The raw captions are not redistributed.
- 4,656 synthetic Banglish sentences, written in Latin letters by OpenAI
  gpt-6-luna from Bengali-script training sentences: 2,326 from Ben-10, 2,325
  from the YouTube captions and 5 from the channel's video descriptions. A
  model judge rated 90% of a 150-sentence sample natural. This was an agent
  judgment, not a human review.

Each model adds these to a different base:

- `bn-bpe-58k`: the original corpus,
  [`iamaber/banglatok-training-corpus`](https://huggingface.co/datasets/iamaber/banglatok-training-corpus),
  563,476 training records (Bengali Wikipedia `20231101.bn`, Tatoeba,
  BanglaTLit). Its combined training split has 584,009 records.
- `bn-bpe-28k`: the original corpus after deduplication, plus Global Voices
  Bengali (61,351 records, CC BY 3.0) and Storybooks Bangladesh (40 records,
  CC BY 3.0/4.0). Its combined training split has 633,629 records.

The combined training files are not published, because they include the
permission-only YouTube captions. Their checksums are below. No private data
other than the owner-permitted YouTube captions was used. Dataset text keeps
its source-specific terms, separate from the tokenizer files' CC BY-SA 4.0
license.

## How they were built

1. The added sources were deduplicated against the frozen validation and test
   splits and the evaluation holdouts.
2. `bntok train -algorithm bpe` learned each base BPE model (32,000 IDs for
   58k, 16,000 for 28k) with the default 40/25/25/10 mixture, and
   `benchmarks/build_fused_model.py` fused it up to the final vocabulary size.
   Fusion adds IDs for a space followed by a frequent word-initial base ID; the
   64,000 most frequent non-piece training words become load-time cache entries
   without changing token IDs.
3. `go run ./tools/compile_model src/banglatok/pretrained/*.json` wrote each
   `.bntok` sidecar. It records the SHA-256 of the exact JSON and compiled
   payload; `go test ./tokenizer` rejects stale sidecars.

```sh
go run ./cmd/bntok train -algorithm bpe -vocab 32000 \
  -input <58k-train.jsonl> -out bpe-32000.json
python benchmarks/build_fused_model.py --base bpe-32000.json \
  --training <58k-train.jsonl> --budget 57925 --output bn-bpe-58k.json
go run ./cmd/bntok train -algorithm bpe -vocab 16000 \
  -input <28k-train.jsonl> -out bpe-16000.json
python benchmarks/build_fused_model.py --base bpe-16000.json \
  --training <28k-train.jsonl> --budget 27760 --output bn-bpe-28k.json
go run ./tools/compile_model src/banglatok/pretrained/*.json
```

| Artifact | SHA-256 |
|---|---|
| `bn-bpe-58k.json` | `e8ee82d165bd10ce63bdfee5ee96847f9c6a94753c35321a7a990857531705ec` |
| `bn-bpe-58k.bntok` | `1b1f8a7cb9bb0808b5e608fa0f833947224ba7e32967c34a51fcb73c72524a58` |
| `bn-bpe-28k.json` | `96f6b4e5bed3c71a797d91c171200609ddc98945df7519a0043fdd33d9cfd4a5` |
| `bn-bpe-28k.bntok` | `19a7705e898260e9b2e511dad190cf82dbc874fc179309dee12684252442fd87` |
| 58k base `bpe-32000.json` | `2c5de2f808ce0e3bf333631de323054e924097dcb0f83b20359e7c91861c2b69` |
| 28k base `bpe-16000.json` | `03121a4401d3022af1a7c2aac2ec9cd9d379c0daf0023d67a0ac6eafdbf819df` |
| 58k training split | `294c2c2688e844c79ba021244c9511bccd63fd3320f73649cde29912605c2604` |
| 28k training split | `1da5f0ca8bf3db55f188a282c9cd8900d4d7ce32f575affce6d57bba03ab105e` |

The base `bpe-*.json` files and training splits are not distributed in the
Python package. Their hashes identify the exact local training inputs.

## Behavior

- Lossless: `decode(encode(text)) == normalize(text)` for any string. Normalization is NFC plus whitespace collapse and trim.
- No unknown tokens. Characters not in the vocabulary fall back to their UTF-8 bytes.
- Case, Bengali marks, ZWJ/ZWNJ, digits, punctuation and emoji are preserved. Nothing is transliterated, lowercased or stemmed.
- Control IDs are `0 <pad>`, `1 <unk>` (never emitted), `2 <s>` and `3 </s>`. `encode` never adds them. Use `tokenizer(texts, add_special_tokens=True)` when you need them.
- They export to Hugging Face format with `save_huggingface(directory)`, but their vocabulary IDs differ from pretrained encoders such as BanglaBERT or XLM-R. Using one with such an encoder means re-initializing or adapting its embeddings.

## Evaluation

Change in total tokens against the previous release of the same name. Lower is
better.

| Evaluation | `bn-bpe-58k` | `bn-bpe-28k` |
|---|---:|---:|
| Frozen validation, 14,779 texts | +0.28% | +0.20% |
| Unseen BanglishRev reviews, 10,000 | -0.62% | -0.27% |
| Ben-10 valid dialect speech, 1,596 | -10.74% | -5.82% |
| YouTube held-out captions, 16 videos (241 records) | -5.02% | -4.91% |

On frozen validation, the 58k buckets changed by Bangla +0.43%, English
+0.01%, Banglish +0.07% and code-mixed -0.18%. All are within the 1%/2% bucket
limits.

No candidate passed the strict rule we set before training, which allowed no
increase on standard text. After seeing the results, the maintainer accepted
this release rule instead: standard text may rise at most 0.5% if dialect
improves at least 5%, and BanglishRev and YouTube must not get worse. Both
models pass it.

Caveats:

- One 84-word passage appears in both a training video and a held-out video.
- Ben-10 has no speaker IDs, so its train and valid splits may share speakers.
- The YouTube gain held after removing the affected videos: on the other 170
  records, 58k emits 75,407 tokens against 79,853 for the previous release.

The same-machine comparison with popular tokenizers is in
[POPULAR_COMPARISON.md](../benchmarks/POPULAR_COMPARISON.md).

## Limitations

- The training data is Wikipedia-heavy Bangla, sentence-level English, Banglish from social-media comments, dialect speech transcripts and podcast captions. Domains far from these (legal, medical, code, other scripts) will fragment more.
- The code-mixed bucket of the original corpus is small: 4,709 training records and 156 validation records.
- Better compression and speed do not by themselves mean better downstream accuracy. In our experiments, swapping a banglatok vocabulary into multilingual-E5 did not beat the unchanged model.

## License of the model files

The software is MIT-licensed. The vocabularies and cached word lists are
statistics learned from attributed text. To respect the source terms
conservatively, all bundled model files are distributed under **CC BY-SA
4.0**. [MODEL_LICENSE.md](../MODEL_LICENSE.md) lists the attribution for every
source.
