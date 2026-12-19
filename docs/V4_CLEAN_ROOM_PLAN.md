# Clean-Room v4 Vocabulary Plan (Apache-2.0 / MIT)

Status: Proposed engineering plan targeting `banglatok-embed-base v2`.

This plan specifies how to build clean-room `v4` BPE vocabularies (`bn-bpe-v4-28k` and optionally `bn-bpe-v4-58k`) under `Apache-2.0` or `MIT` with zero ShareAlike (`CC-BY-SA`), non-commercial (`NC`), or private training data.

## 1. Why v3 stays frozen

The bundled `v3` vocabularies (`bn-bpe-28k` and `bn-bpe-58k`) remain frozen and supported for `iamaber/banglatok-embed-base` `v1` and all existing downstream users:

- `bn-bpe-28k.json` SHA-256: `d976c61f5a97256d97985e707648197e7af6824fa9a146f1ca4b83f70c4d6906`
- `bn-bpe-28k.bntok` SHA-256: `508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd`
- `bn-bpe-58k.json` SHA-256: `9968287bbecb4d544ead2f6345c0bd2519ddf7ce2e2050747a0799e92a76aa9c`
- `bn-bpe-58k.bntok` SHA-256: `c7e9a768df5782e55c335d31390a8f384e775375b0d145ba10d8682b4e820d64`

Changing any token ID or merge rule invalidates trained embedding tables in `banglatok-embed-base v1`. The clean-room vocabularies will ship under distinct names (`bn-bpe-v4-28k`, `bn-bpe-v4-58k`) rather than replacing the `v3` artifacts.

## 2. Root cause of CC-BY-SA-4.0 in v3

`banglatok` code is MIT-licensed, but the bundled `v3` model files carry `CC-BY-SA-4.0` ([MODEL_LICENSE.md](../MODEL_LICENSE.md), [MODELS.md](MODELS.md)) for two reasons:

1. **Wikipedia ShareAlike text.** Both `bn-bpe-58k` and `bn-bpe-28k` train on the original base corpus, which includes Bengali Wikipedia dump `20231101.bn` (`CC-BY-SA-3.0 / GFDL`).
2. **Private unpublished speech transcripts.** Both models include `2,649` private internal Bengali speech training rows plus `2,330` synthetic Banglish rows derived from them. Because that data cannot be redistributed, external users cannot reproduce the exact `v3` training splits from public manifests.

Downstream [`iamaber/banglatok-embed-base`](https://huggingface.co/iamaber/banglatok-embed-base) `v1` also carries `CC-BY-SA-4.0` because it bundles `bn-bpe-28k` and trains on ShareAlike datasets (`Dakshina`, `OpenSLR-53`, and `SWIM-IR`). Removing ShareAlike dependencies from the tokenizer is prerequisite step 1 for an `Apache-2.0` `v2` embedding model.

## 3. Clean-room permissive corpus recipe

Every record in the `v4` training split must come from a checksum-locked public source recorded in `data/sources-v4.lock.json` with an allowlisted SPDX identifier and machine-readable attribution.

### Allowlisted licenses

Only non-ShareAlike, commercially permissive licenses are allowed:

- `CC0-1.0` / Public Domain
- `MIT`
- `Apache-2.0`
- `BSD-2-Clause` / `BSD-3-Clause`
- `CC-BY-2.0`, `CC-BY-3.0`, `CC-BY-4.0` (attribution preserved in `NOTICE` / model card; no ShareAlike obligation)

### Target source mix by bucket

| Bucket | Target weight | Candidate permissive sources | Notes |
|---|---:|---|---|
| `bangla` | `0.40` | Global Voices Bengali (`61,351` rows, `CC-BY-3.0`), Storybooks Bangladesh (`40` rows, `CC-BY-3.0/4.0`), Ben-10 train (`12,171` rows, `CC0-1.0`), FeniVerse v1 (`497` rows, `CC-BY-4.0`), BD-Dialect v2 (`560` rows, `CC-BY-4.0`), EComReviews-BD Bengali slice (`CC-BY-4.0`), BNLI (`23,067` rows, `CC-BY-4.0`), Tatoeba Bengali (`CC-BY-2.0`), plus audited `CC-BY` / `CC0` / public-domain Bengali prose to replace Wikipedia formal coverage | Formal non-Wikipedia Bengali prose (e.g. open Bengali literature, open government/news feeds with explicit `CC-BY` or public-domain terms) is required so Bengali formal fertility does not regress after dropping Wikipedia. |
| `banglish` | `0.25` | BanglaTLit train and BanglaTLit-PT (`MIT` repo, subject to upstream comment provenance audit), EComReviews-BD Latin/Banglish slice (`CC-BY-4.0`), plus clean-room synthetic Banglish romanized strictly from `CC0-1.0` / `CC-BY` Bangla rows above | Generate any synthetic Banglish using an open-weights permissive model or deterministic transliterator whose output terms allow `Apache-2.0` / `MIT` redistribution. |
| `english` | `0.25` | Tatoeba English (`CC-BY-2.0`), Amazon ESCI English product titles and descriptions (`Apache-2.0`, WANDS-deduplicated), plus a small permissive technical/code/URL slice (`MIT` / `Apache-2.0` standard library docstrings and structured SKUs/numbers/URLs) | Keeps English, product search (`WANDS`-style), numbers, and URLs compact for retrieval models. |
| `code-mixed` | `0.10` | BnSentMix (`14,233` docs, `CC-BY-4.0`), EComReviews-BD mixed-script reviews (`CC-BY-4.0`), and BanglaTLit mixed-script train rows (`MIT`) | Increases natural Bangla-English code-mixed coverage beyond the `4,709` rows in the v3 base corpus. |

### Hard exclusions (blocklist)

The `v4` corpus builder must reject all of the following:

1. **All ShareAlike (`SA`) datasets and Wikipedia derivatives.** Exclude Bengali Wikipedia (`20231101.bn`), `Dakshina` (`CC-BY-SA-4.0`), `OpenSLR-53` (`CC-BY-SA-4.0`), `SWIM-IR` (`CC-BY-SA-4.0`), and Wikipedia-derived retrieval corpora (`MIRACL`, `Mr. TyDi`, `IndicQA`, `Belebele`, `FLORES`) even where dataset packaging metadata lists `Apache-2.0`, because their underlying passages originate from Wikipedia (`CC-BY-SA`).
2. **All non-commercial (`NC` / `NC-SA`) datasets.** Exclude `BanglishRev` (evaluation-only, `CC-BY-NC-SA-4.0`), `BanglaRQA`, `NCTB-QA`, `XNLI-bn`, `MixSarc`, and `Samanantar`.
3. **All private or unredistributable datasets.** Exclude the private internal Bengali speech dataset (`2,649` train rows plus held-out rows) and the `2,330` synthetic Banglish rows derived from it.
4. **All evaluation holdouts.** Run exact-match (normalized, ZWJ-insensitive) and 64-bit SimHash / 8-word shingle deduplication against the frozen validation and test splits, `BanglishRev`, `Ben-10` valid, `MIRACL bn dev`, `Mr. TyDi bn test`, `IndicQA`, `Belebele` (`bn` and `bn-latn`), `Dakshina test`, `BanglaTLit test`, and all `42,994` documents and `480` queries of `wayfair/WANDS`.

## 4. Reproducible build, train, export, and evaluate pipeline

Keep the `v3` binary/JSON format (`unicode-v1` pre-tokenizer, native leading spaces, `-stage2-word-only` SuperBPE) so existing `banglatok` runtimes load `v4` vocabularies with zero engine changes.

```sh
# 1. Build the Go CLI
go build -o bin/bntok ./cmd/bntok

# 2. Fetch, verify checksums, prepare, and audit the clean-room v4 manifest
bin/bntok fetch -manifest data/sources-v4.lock.json -raw data/raw/v4
bin/bntok prepare -manifest data/sources-v4.lock.json -raw data/raw/v4 -out data/processed/v4
bin/bntok audit -input data/processed/v4 -raw data/raw/v4

# 3. Train bn-bpe-v4-28k (primary target for banglatok-embed-base v2)
bin/bntok train -algorithm bpe -pretok unicode-v1 \
  -stage1-vocab 24000 -vocab 27760 \
  -max-piece-runes 13 -stage2-max-piece-runes 24 -stage2-word-only \
  -mixture bangla=0.40,banglish=0.25,english=0.25,code-mixed=0.10 \
  -input data/processed/v4/train.jsonl \
  -out models/bn-bpe-v4-28k.json

# 4. Optional larger vocabulary (bn-bpe-v4-58k)
bin/bntok train -algorithm bpe -pretok unicode-v1 \
  -stage1-vocab 50000 -vocab 57925 \
  -max-piece-runes 13 -stage2-max-piece-runes 24 -stage2-word-only \
  -mixture bangla=0.40,banglish=0.25,english=0.25,code-mixed=0.10 \
  -input data/processed/v4/train.jsonl \
  -out models/bn-bpe-v4-58k.json

# 5. Compile verified .bntok sidecars and run Go evaluation
go run ./tools/compile_model models/bn-bpe-v4-28k.json models/bn-bpe-v4-58k.json
bin/bntok evaluate -model models/bn-bpe-v4-28k.json -input data/processed/validation.jsonl
```

Export Hugging Face `tokenizer.json` and run multi-axis parity and fertility benchmarks:

```sh
python -c '
from banglatok import Tokenizer
for name in ("bn-bpe-v4-28k", "bn-bpe-v4-58k"):
    Tokenizer(f"models/{name}.bntok").save_huggingface(f"exports/{name}")
'
python benchmarks/evaluate_axes.py
```

## 5. Automated acceptance gates

A `v4` vocabulary cannot ship until every gate below passes in CI:

### License and provenance gate

- 100% of training records carry an allowlisted non-ShareAlike SPDX tag in `data/sources-v4.lock.json`.
- Zero records from Wikipedia, `CC-BY-SA`, `NC`, `NC-SA`, or private datasets.
- `bin/bntok audit` reports `0` train/eval overlap; WANDS leakage check reports `0` exact and `0` 8-word shingle matches.
- Full training split is reproducible from `data/sources-v4.lock.json` and publishes SHA-256 checksums for every input shard and output artifact.

### Contract and parity gate

- `decode(encode(text)) == normalize(text)` on 100% of the `7,935` held-out multi-axis texts and all `16` edge-case inputs (`0` round-trip failures, `0` `<unk>` emissions).
- 100% token-ID parity across Go `.bntok`, Python `banglatok`, and Hugging Face `AutoTokenizer` loaded from `exports/bn-bpe-v4-*`.
- Strict `Stage2WordOnly` check passes with no attached punctuation, digits, or standalone joiner merges outside allowed contractions.

### Fertility and speed gate

Targets are anchored to measured `v3` baselines on the `7,935` held-out multi-axis corpus ([results/multi-axis-evaluation.json](../benchmarks/results/multi-axis-evaluation.json)):

| Metric (7,935 held-out texts) | `v3 bn-bpe-28k` baseline | `v4 bn-bpe-v4-28k` gate | `v3 bn-bpe-58k` baseline | `v4 bn-bpe-v4-58k` gate |
|---|---:|---:|---:|---:|
| Overall tokens/word (lower is better) | `1.477` | `<= 1.50` | `1.317` | `<= 1.34` |
| Bangla bucket tokens/word | `1.534` | `<= 1.56` | `1.355` | `<= 1.38` |
| Banglish bucket tokens/word | `1.477` | `<= 1.48` | `1.324` | `<= 1.33` |
| English bucket tokens/word (WANDS proxy) | `1.101` | `<= 1.15` | `1.004` | `<= 1.05` |
| Code-mixed bucket tokens/word | `1.603` | `<= 1.60` | `1.437` | `<= 1.45` |
| Single-thread speed (Apple M5) | `138.8 MB/s` | within 5% of v3 | `132.4 MB/s` | within 5% of v3 |

Also check WANDS English product query and document fertility directly (`<= 1.25` tokens/word for `bn-bpe-v4-28k`) before starting embedding pretraining.

## 6. Migration roadmap for `banglatok-embed-base v2` under Apache-2.0

1. **Phase 1: Corpus assembly and legal audit.** Lock `data/sources-v4.lock.json` with formal permissive Bangla prose plus the audited permissive sources above. Verify zero ShareAlike, non-commercial, private, or evaluation leakage.
2. **Phase 2: Train and publish `bn-bpe-v4-28k` (and `58k`).** Run the pipeline in Section 4, clear all gates in Section 5, and publish under `Apache-2.0` / `MIT` on Hugging Face (`iamaber/banglatok-bn-bpe-v4-28k`) and as an optional/bundled model in `banglatok` while keeping `v3` (`bn-bpe-28k`, `bn-bpe-58k`) unchanged.
3. **Phase 3: Clean-room embedding corpus and training (`banglatok-embed-base v2`).** In [`iamaber/banglatok-embed`](https://github.com/iamaber/banglatok-embed), replace the remaining ShareAlike training datasets (`Dakshina`, `OpenSLR-53`, `SWIM-IR`) with clean-room permissive equivalents, initialize a fresh 27,760-row embedding table on `bn-bpe-v4-28k`, and re-run dual-teacher distillation and listwise KL specialist souping.
4. **Phase 4: Joint Apache-2.0 release.** Release `iamaber/banglatok-embed-base` `v2` weights and `bn-bpe-v4-28k` under `Apache-2.0` once `v2` matches or beats `v1` on the frozen 8-benchmark suite (`0.8253` pure dense 3-pillar mean, `0.8520` script-gated hybrid). Keep `v1` pinned to `bn-bpe-28k` (`v3`) via tagged revision on Hugging Face.
