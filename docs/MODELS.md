# Bundled models

banglatok bundles two models that load offline with
`Tokenizer.from_pretrained(name)`. The package, Python import and command are
all named `banglatok`; the `bn-bpe-*` names select its models. See the
[user guide](USAGE.md#choosing-a-model) for examples.

| Name | Format | Vocabulary | Stage-1 (`unicode-v1`) | Stage-2 (word-only SuperBPE) | Use it when |
|---|---|---:|---:|---:|---|
| `bn-bpe-58k` (default) | v3 BPE | 57,925 | 50,000 | 7,925 | You want the shortest sequences |
| `bn-bpe-28k` | v3 BPE | 27,760 | 24,000 | 3,760 | You want half the vocabulary |

The vocabulary counts include 4 control IDs and 256 byte-fallback IDs.

Both models replace version 2 models with the same names from releases `0.4.x` and `0.5.0`. Token IDs changed for both models. If you stored token IDs, encode the source text again with the new model.

## Training data

The maintainers added the following sources to both models. They deduplicated the added records against the frozen validation and test splits, Ben-10's validation split, the held-out private transcripts and BanglishRev.

- Ben-10 dialect speech transcripts, 12,171 records. Bengali.AI,
  [bengaliAI/Ben-10](https://huggingface.co/datasets/bengaliAI/Ben-10) at
  `ec1613b99066de1cd92dde0e9f054cbb2905d67f`, CC0 1.0. The maintainers removed
  431 rows with self-introductions, institutions or numbers. Ben-10's valid
  split is held out.
- FeniVerse v1 (Feni dialect), 497 records, doi:10.17632/25r923frfj.1,
  CC BY 4.0.
- BD-Dialect v2 (Chittagong, Noakhali, Sylhet, Rajshahi, Mymensingh), 560
  records, Rahman, Hasan Muna and Prity 2026, doi:10.17632/k769s4vk5z.2,
  CC BY 4.0.
- A private internal dataset of Bengali speech transcripts, 2,649 training
  records. The data owner gave permission to train on it and to distribute the
  resulting model files. A separate part is held out for evaluation. The
  dataset is not redistributed.
- OpenAI gpt-6-luna romanized 4,656 Bengali-script training sentences to produce synthetic Banglish. It used 2,326 sentences from Ben-10 and 2,330 from the private dataset. An automated review rated 90% of a 150-sentence sample as natural. No human reviewed the sample.

Each model adds these to a different base:

- `bn-bpe-58k`: the original corpus,
  [`iamaber/banglatok-training-corpus`](https://huggingface.co/datasets/iamaber/banglatok-training-corpus),
  563,476 training records (Bengali Wikipedia `20231101.bn`, Tatoeba,
  BanglaTLit). Its combined training split has 584,009 records.
- `bn-bpe-28k`: the original corpus after deduplication, plus Global Voices
  Bengali (61,351 records, CC BY 3.0) and Storybooks Bangladesh (40 records,
  CC BY 3.0/4.0). Its combined training split has 633,629 records.

The combined training files are not published, because they include the
private internal dataset. Their checksums are below. The models use no other
private data. Dataset text keeps its source-specific terms, separate from the
tokenizer files' CC BY-SA 4.0 license.

## How they were built

1. The maintainers deduplicated the added sources against the frozen
   validation and test splits and the evaluation holdouts.
2. `bntok train -algorithm bpe -pretok unicode-v1` trained each version 3
   model with the default 40/25/25/10 mixture:
   - **Stage 1** learns subwords with native leading spaces. `unicode-v1` separates scripts, digits and punctuation. The maximum piece length is 13 runes. Stage 1 uses 50,000 IDs for `bn-bpe-58k` and 24,000 for `bn-bpe-28k`.
   - **Stage 2** uses `-stage2-word-only` to merge frequent sequences of words without merging punctuation or digits into phrases. The maximum piece length is 24 runes. The final vocabularies have 57,925 and 27,760 IDs.
   - The 64,000 most frequent non-piece training chunks become load-time cache
     entries without changing token IDs.
3. `go run ./tools/compile_model src/banglatok/pretrained/*.json` wrote each
   `.bntok` sidecar. It records the SHA-256 of the exact JSON and compiled
   payload; `go test ./tokenizer` rejects stale sidecars.

```sh
go run ./cmd/bntok train -algorithm bpe -pretok unicode-v1 \
  -stage1-vocab 50000 -vocab 57925 -max-piece-runes 13 \
  -stage2-max-piece-runes 24 -stage2-word-only \
  -input <58k-train.jsonl> -out src/banglatok/pretrained/bn-bpe-58k.json
go run ./cmd/bntok train -algorithm bpe -pretok unicode-v1 \
  -stage1-vocab 24000 -vocab 27760 -max-piece-runes 13 \
  -stage2-max-piece-runes 24 -stage2-word-only \
  -input <28k-train.jsonl> -out src/banglatok/pretrained/bn-bpe-28k.json
go run ./tools/compile_model src/banglatok/pretrained/*.json
```

| Artifact | SHA-256 |
|---|---|
| `bn-bpe-58k.json` | `9968287bbecb4d544ead2f6345c0bd2519ddf7ce2e2050747a0799e92a76aa9c` |
| `bn-bpe-58k.bntok` | `c7e9a768df5782e55c335d31390a8f384e775375b0d145ba10d8682b4e820d64` |
| `bn-bpe-28k.json` | `d976c61f5a97256d97985e707648197e7af6824fa9a146f1ca4b83f70c4d6906` |
| `bn-bpe-28k.bntok` | `508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd` |
| 58k training split | `294c2c2688e844c79ba021244c9511bccd63fd3320f73649cde29912605c2604` |
| 28k training split | `1da5f0ca8bf3db55f188a282c9cd8900d4d7ce32f575affce6d57bba03ab105e` |

The combined training splits are not distributed in the Python package. Their
hashes identify the exact local training inputs, which are identical to the
inputs for `0.4.0` and `0.5.0`.

## Behavior

- Lossless: `decode(encode(text)) == normalize(text)` for any string. Normalization is NFC plus whitespace collapse and trim.
- No unknown tokens. Characters not in the vocabulary fall back to their UTF-8 bytes.
- The tokenizer preserves case, Bengali marks, ZWJ/ZWNJ, digits, punctuation and emoji. It does not transliterate, lowercase or stem anything.
- Control IDs are `0 <pad>`, `1 <unk>` (never emitted), `2 <s>` and `3 </s>`. `encode` never adds them. Use `tokenizer(texts, add_special_tokens=True)` when you need them.
- They export to Hugging Face format with `save_huggingface(directory)`, but their vocabulary IDs differ from pretrained encoders such as BanglaBERT or XLM-R. Using one with such an encoder means re-initializing or adapting its embeddings.

## Evaluation

The table shows the change in total tokens against the `0.5.0` version 2 release of the same name. Both releases trained on the same training splits. Lower is better.

| Evaluation | `bn-bpe-58k` | `bn-bpe-28k` |
|---|---:|---:|
| Frozen validation, 14,779 texts | -2.80% | -3.10% |
| Unseen BanglishRev reviews, 10,000 | -2.23% | -4.28% |
| Extra validation (Wikipedia EN/BN + Pralekha, 50,253 texts) | -5.84% | -5.56% |
| Ben-10 held-out dialect speech, 259 records | -0.59% | -1.35% |
| Global Voices Bengali held-out, 1,403 records | -4.66% | -5.64% |
| Private speech held-out, 47 records | -10.97% | -10.19% |

On frozen validation, `bn-bpe-58k` used 2.29% fewer tokens for Bangla, 1.99% fewer for Banglish and 10.78% fewer for English. It used 2.37% more tokens on the 156 code-mixed records because the pre-tokenizer separates punctuation. `bn-bpe-28k` used 2.63% fewer tokens for Bangla, 2.43% fewer for Banglish, 10.15% fewer for English and 0.90% fewer for code-mixed text. Pieces with attached punctuation fell from 13.3% in `0.5.0`, or 4,230 pieces, to 0.02% in `0.6.0`, or nine English contractions.

Caveats:

- One 84-word passage appears in both the training and held-out parts of the
  private internal dataset.
- Ben-10 has no speaker IDs, so its train and valid splits may share speakers.
- The private held-out gain held after removing the affected records. On the
  other 170 records, `bn-bpe-58k` emits 75,407 tokens against 79,853 for the
  previous release.

The same-machine comparison with popular tokenizers is in
[POPULAR_COMPARISON.md](../benchmarks/POPULAR_COMPARISON.md).

## Downstream model: `iamaber/banglatok-embed-base`

Hot-swapping a banglatok vocabulary into an existing pretrained encoder does not work well without retraining. In our earlier experiments, swapping a banglatok vocabulary into `multilingual-E5` did not beat the unchanged model.

Training a model natively on `bn-bpe-28k` tells a different story. [`iamaber/banglatok-embed-base`](https://huggingface.co/iamaber/banglatok-embed-base) ([source repository](https://github.com/iamaber/banglatok-embed)) is a 107M-parameter (`427 MB`) cross-script retrieval encoder trained from scratch on the pinned `bn-bpe-28k` vocabulary:

- **12x smaller embedding matrix.** Using `bn-bpe-28k` (27,760 tokens) instead of XLM-R's 250k vocabulary cuts embedding parameters from `256M` to `21.3M`, keeping total model size 5.3x smaller than `BAAI/bge-m3` (`567M`, `2.27 GB`).
- **Pure dense retrieval (nDCG@10).** Scores `0.9946` on human Banglish (vs `0.7060` for `bge-m3`), `0.7735` on `belebele-bn-latn` (2.0x `bge-m3`'s `0.3870`), `0.8391` on native Bengali `indicqa-bn-eval` (vs `0.8362` for `bge-m3`), `0.8330` Bangla-script mean, and `0.6484` on zero-shot `wands-en`.
- **With script-gated BM25 (`w=0.10`).** Holds `0.9946` on human Banglish while reaching `0.8629` Bangla-script mean (`+0.0139` over `bge-m3`'s `0.8490`) and `0.6985` zero-shot `wands-en` (`+0.0223` over `bge-m3`'s `0.6762`).

## Limitations

- The training data includes mostly Wikipedia for Bangla, sentences for English, social media comments for Banglish and transcripts for dialect and conversational speech. Expect more tokens per word on legal text, medical text, code and other scripts.
- The code-mixed bucket of the original corpus is small: 4,709 training records and 156 validation records.
- Better compression and speed do not by themselves mean better downstream accuracy. In our experiments, hot-swapping a banglatok vocabulary into a frozen `multilingual-E5` encoder did not beat the unchanged model; downstream gains come from training natively on the vocabulary, as in `iamaber/banglatok-embed-base`.

## License of the model files

The software is MIT-licensed. The vocabularies and cached word lists are
statistics learned from attributed text. To respect the source terms
conservatively, all bundled `v3` model files are distributed under **CC BY-SA
4.0**. [MODEL_LICENSE.md](../MODEL_LICENSE.md) lists the attribution for every
source.

Both `v3` vocabularies (`bn-bpe-58k` and `bn-bpe-28k`) remain frozen under CC
BY-SA 4.0 to preserve token-ID compatibility for `iamaber/banglatok-embed-base`
`v1`. See [V4_CLEAN_ROOM_PLAN.md](V4_CLEAN_ROOM_PLAN.md) for the clean-room
`Apache-2.0` / `MIT` `v4` vocabulary plan targeting `banglatok-embed-base v2`.
