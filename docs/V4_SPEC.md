# v4 tokenizer engineering specification

**Draft for [issue #35](https://github.com/iamaber/banglatok/issues/35).**
The primary model is `bn-bpe-v4-28k` for a future `banglatok-embed-base v2`.
The larger `bn-bpe-v4-58k` must pass the same gates if built. **Apache-2.0 is
the planned target license** for the new model files, pending final legal and
provenance review of every source, transformation and distribution artifact.
No source has been cleared by this document.

The [v3 models](MODELS.md), their names, checksums, IDs and
[CC BY-SA 4.0 terms](../MODEL_LICENSE.md) stay frozen. The software remains MIT.
This draft supersedes the issue's assumption that existing v3 loaders suffice.
Preserving whitespace and enlarging the control range require a new format.
Only the [normalization fixtures](../tokenizer/v4_whitespace_spec_test.go)
are executable today. The v4 manifest, trainer, runtime, exports and model
acceptance jobs are future work.

## 1. Clean-room permissive corpus inventory and hard blocklist

Start from fresh public snapshots. Never seed either BPE stage, the character
inventory, frequencies or caches from v3 artifacts, processed splits, mixed
corpus exports or synthetic rows. Compare v3 only during evaluation. Target
training weights are 40% Bangla, 25% Banglish, 25% English and 10% code-mixed.
Track usable records and bytes by source and bucket after filtering.

### Candidates for review

The SPDX labels below come from the [existing source inventory](../MODEL_LICENSE.md)
and [corpus notes](../data/CORPUS.md). Verify rights to the underlying text,
including translations, separately from repository licenses and dataset cards.

| Public candidate | Reported SPDX | Admission checks |
|---|---|---|
| [BanglaTLit](https://github.com/farhanishmam/BanglaTLit) | `MIT` (repository) | Audit original comments and aggregated sources individually. Exclude unverifiable records and held-out pairs. |
| [Ben-10](https://huggingface.co/datasets/bengaliAI/Ben-10) | `CC0-1.0` | Review train transcripts only, filter identifying details and exclude valid. |
| [FeniVerse v1](https://doi.org/10.17632/25r923frfj.1) | `CC-BY-4.0` | Pin version 1, verify dialect text rights and retain credits. |
| [BD-Dialect v2](https://doi.org/10.17632/k769s4vk5z.2) | `CC-BY-4.0` | Pin version 2 and verify attribution for each dialect subset. |
| [Global Voices Bengali](https://bn.globalvoices.org/) | `CC-BY-3.0` | Keep only verified original prose with author and translator credits. Exclude partner republications, quotes, captions and embeds. |
| [Storybooks Bangladesh](https://global-asp.github.io/storybooks-bangladesh/stories/bn/) | `CC-BY-3.0` or `CC-BY-4.0` | Check each colophon and record its exact license, writer and translator. Exclude unverified stories and illustrations. |

**Coverage gaps to fill before training**

- **Formal Bangla.** Find explicitly licensed long-form literature,
  government publications or news with enough domain diversity to replace
  Wikipedia. Public access alone does not qualify a work.
- **English and code.** Audit permissive technical prose, source files,
  Markdown, product descriptions, identifiers and URLs. Check file-level
  notices, vendored examples and WANDS overlap.
- **Banglish and code-mixing.** Seek public, attributable conversational
  writing. For new romanizations, use only cleared parents, record the
  transliterator revision and settings, verify output rights and keep the
  entire family in one split. No private prompts or source material.

### Proposed `data/sources-v4.lock.json` schema

This schema is documentation only. Use one entry per immutable shard and
license, with distinct selectors for differently licensed subsets. The six
values in `spdx` are the complete initial allowlist. This narrows the issue's
candidate list, so `CC-BY-2.0` Tatoeba, `BSD-2-Clause` and unverified
public-domain claims remain excluded.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "required": ["version", "sources"],
  "properties": {
    "version": {"const": 1},
    "sources": {
      "type": "array", "minItems": 1,
      "items": {
        "type": "object", "additionalProperties": false,
        "required": ["id", "url", "revision", "sha256", "bytes", "selector",
                     "spdx", "license_url", "attribution", "changes", "review"],
        "properties": {
          "id": {"$ref": "#/$defs/text"},
          "url": {"$ref": "#/$defs/url"},
          "revision": {"$ref": "#/$defs/text"},
          "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
          "bytes": {"type": "integer", "minimum": 1},
          "selector": {"$ref": "#/$defs/text"},
          "spdx": {"enum": ["CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause",
                            "CC-BY-3.0", "CC-BY-4.0"]},
          "license_url": {"$ref": "#/$defs/url"},
          "attribution": {
            "type": "array", "minItems": 1,
            "items": {
              "type": "object", "additionalProperties": false,
              "required": ["title", "creators", "source_url", "notice"],
              "properties": {
                "title": {"$ref": "#/$defs/text"},
                "creators": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/text"}},
                "source_url": {"$ref": "#/$defs/url"},
                "notice": {"type": "string"}
              }
            }
          },
          "changes": {"$ref": "#/$defs/text"},
          "review": {"$ref": "#/$defs/text"}
        }
      }
    }
  },
  "$defs": {
    "text": {"type": "string", "minLength": 1},
    "url": {"type": "string", "format": "uri", "pattern": "^https://"}
  }
}
```

Require unique source IDs, immutable revisions, raw byte counts and SHA-256
verification before extraction. `selector` identifies the exact files, split,
fields and filter revision. `review` must resolve to an approved review of
the pinned content and downstream terms. A string or SPDX tag alone cannot
grant approval. Retain the original notices, credit lines and changes in a
generated attribution file referenced by the model card and distribution.

Each training row must resolve to a source ID, original record key, applicable
attribution entries and bucket. Track parent keys and transformation versions
for derived rows. Reject missing lineage, conflicting terms, duplicate IDs,
unreviewed changes and checksum mismatches. Publish the recipe, split seed,
tool versions and checksums of ordered splits and resulting artifacts.

### Hard blocklist

Apply these exclusions to every ancestor, including mirrors, translations,
excerpts and synthetic derivatives. Blocklist decisions override packaging
metadata and any apparent allowlist match.

- **All ShareAlike (SA) material and all Wikipedia derivatives.** Exclude
  Wikipedia dumps, MIRACL, Mr. TyDi, IndicQA, Belebele, FLORES, Dakshina,
  OpenSLR-53 and SWIM-IR.
- **All non-commercial (NC and NC-SA) material.** Exclude BanglishRev,
  BanglaRQA, NCTB-QA, XNLI-bn, MixSarc and Samanantar from training.
- **All private or unredistributable sources.** This includes the internal
  speech transcripts and every romanization derived from them.
- **All evaluation holdouts.** Protect frozen validation and test sets,
  BanglishRev, Ben-10 valid, BanglaTLit validation/test, Global Voices and
  speech holdouts, MIRACL bn dev, Mr. TyDi bn test, IndicQA, Belebele bn and
  bn-latn, Dakshina test, all 42,994 WANDS documents and 480 queries, and
  the whitespace, code and Markdown suites. Protect new holdouts by default.

Use a separate evaluation process with authorized inputs or exclusion
fingerprints. Never send holdout text to training or publish restricted rows.
For comparison only, apply NFC, drop ZWJ/ZWNJ, lowercase and join Unicode
whitespace fields with one space. Reject exact matches, any shared contiguous
eight-word shingle and near duplicates (the [corpus SimHash](../corpus/prepare.go)
over at least 12 words, 64 bits, Hamming distance ≤ 3). Exclude the whole
source group on a hit. Repeat after derivation and on the final split.
Fail closed on missing checks. These tests can detect overlap without ruling
out all paraphrases, so lineage review remains mandatory.

## 2. Lossless whitespace and newline contract (`nfc-preserve-ws-v1`)

For ordinary text, `decode(encode(input)) == N(input)`. First replace each
maximal run of invalid UTF-8 bytes with **one** U+FFFD, as in
`strings.ToValidUTF8(input, "\uFFFD")`. Then apply exact Unicode NFC using
the package's `nfc` helper. Pin the Unicode tables in the build record.
Losslessness applies to that result. Already valid NFC text must return
byte-for-byte, including empty and whitespace-only inputs.

| Input (escaped) | v3 `nfc-whitespace-v1` | v4 `nfc-preserve-ws-v1` |
|---|---|---|
| `"  a\t b  "` | `"a b"` | `"  a\t b  "` |
| `"a\r\n\r\n    b\n"` | `"a b"` | `"a\r\n\r\n    b\n"` |
| `"\n\t"` | `""` | `"\n\t"` |
| `"ক\u09c7\u09be \xff\xfe"` | `"কো �"` | `"কো �"` |

v3 trims Unicode whitespace and collapses internal runs to one U+0020.
v4 preserves every whitespace code point in order. Keep LF, CRLF and lone
CR distinct. Never expand tabs, trim line ends, fold non-breaking spaces,
remove blank lines or add a final newline. Preserve Python and Go indentation,
Markdown hard breaks, list spacing and fences. Preserve case, Bengali matras
subject to NFC composition, ZWJ (U+200D), ZWNJ (U+200C), emoji sequences,
digits and punctuation. Apply the same rules at corpus ingestion, training,
inference and export. Do not pass text through v3 `Normalize` or line-based
trimming during preparation.

### Draft pre-tokenizer (`unicode-v2`)

1. Partition normalized text into maximal whitespace (`unicode.IsSpace`)
   and non-whitespace runs. Within whitespace, isolate each CRLF pair as
   one chunk, each remaining CR, LF, VT, FF, NEL, U+2028 and U+2029 as its
   own chunk, and each intervening run of horizontal whitespace as one
   chunk. Concatenation must exactly recover `N(input)`.
2. Within each non-whitespace run reuse [unicode-v1](../tokenizer/pretok.go)
   script, contraction, digit and punctuation boundaries, including Bengali
   joiner continuations. Discard the synthetic leading-space convention.
   Stage 1 may learn merges **inside** each whitespace chunk, including
   indentation. The only cross-chunk exception is a whole whitespace run
   consisting of one ASCII space between two non-whitespace runs. Attach
   that real space to the next run's first atom before Stage 1. Never attach
   part of a longer run. Never strip a leading space at decode.
3. Stage 2 may combine strict word pieces with at most one real ASCII space
   between words and an optional real leading space. Exclude standalone
   whitespace, digit, punctuation, standalone joiner, control and byte
   fallback IDs as operands. A newline, tab, indentation or blank line must
   always end the pending word sequence. Enforce this in training and model
   validation, including intermediate merge results.

For example, `"a b\r\n    c\t\td"` enters Stage 1 as
`["a", " b", "\r\n", "    ", "c", "\t\t", "d"]`. Only the first two
chunks can form a multiword piece. A whitespace chunk can produce multiple
IDs, including individual fallback bytes.

### Streaming proof obligations

Buffer incomplete UTF-8, invalid runs, unresolved NFC sequences, trailing
CR and unfinished runs until their boundaries are known. Splitting input
inside CRLF, a matra sequence or a candidate single-space separator must
produce the same IDs as one-shot encoding.

Extend the Z3 SMT proofs and [Go verifier](../tokenizer/stage2_verify_test.go)
for v4. Prove that
standalone whitespace and fallback IDs cannot participate in any Stage-2
merge, even through the merge graph's transitive flag propagation. After the
fixed point, a cut between `x` and `y` is safe when `s2EndLeft(x)` or
`s2StartRight(y)` is clear. Check that only finalized IDs count toward an
early stop. Compare streaming, cached and limited outputs to global Stage-2
BPE for all chunk splits and limits on bounded fixtures. Include a negative
test admitting a newline merge. Today's v3 proofs do not establish these
v4 properties.

## 3. Reserved chat and instruct special tokens

Both sizes use the same version-4 layout. The first four IDs retain their
v3 meanings. The spelling for extension ID `n` is `<|reserved_n|>` with
`n` written in decimal.

| ID | Spelling or mapping | Purpose |
|---:|---|---|
| 0 | `<pad>` | Padding |
| 1 | `<unk>` | Reserved, never emitted by text encoding |
| 2 | `<s>` | Begin sequence |
| 3 | `</s>` | End sequence |
| 4 | `<\|im_start\|>` | Begin message |
| 5 | `<\|im_end\|>` | End message |
| 6 | `<\|system\|>` | System role |
| 7 | `<\|user\|>` | User role |
| 8 | `<\|assistant\|>` | Assistant role |
| 9 | `<\|tool_call\|>` | Tool call |
| 10 | `<\|tool_response\|>` | Tool result |
| 11 | `<\|think\|>` | Begin reasoning span |
| 12 | `</\|think\|>` | End reasoning span |
| 13–31 | `<\|reserved_13\|>` through `<\|reserved_31\|>` | User extensions |
| 32–287 | `32 + b` for byte `b` in `0..255` | Literal UTF-8 fallback |
| 288 onward | `288 + piece index` | Learned vocabulary |

Plain text encoding adds no controls. Literal strings such as `<|user|>`
must round-trip as text. Insert controls only via explicit IDs in a trusted
template or structured API. Never merge across them. Reject controls in
strict text decode, or omit them when explicitly skipping specials. Bind
extensions in a versioned downstream mapping shared by all clients, without
changing base IDs or recognizing literals in ordinary input.

v3 uses IDs 4–259 for bytes and starts learned pieces at 260. Require
`version=4`, `algorithm=bpe`, `normalization=nfc-preserve-ws-v1`,
`pre_tokenizer=unicode-v2` and an explicit Stage-1 merge count. Version
the compiled format and dispatch offsets, caches, decoding, streaming and
exports by model version. Reject incompatible headers and stale sidecars.
Never relabel v3 files or reuse their embedding tables. Re-encode source
text for a new model. Target 24,000 / 27,760 Stage-1 / total IDs for 28k
and 50,000 / 57,925 for 58k, including controls and bytes.

## 4. Automated acceptance gates

Run the [executable contract](../tokenizer/v4_whitespace_spec_test.go) now
with `go test ./tokenizer -run '^TestV4'`. It checks literal v4 outputs,
valid UTF-8, idempotence and the actual v3 `Normalize` results. It does
not exercise a trained v4 tokenizer.

Require all of the following before shipping each model.

1. **Provenance.** Verify every source, approval, attribution and row
   lineage. Require zero disallowed records and zero exact, SimHash or
   eight-word shingle holdout matches, including WANDS. Rebuild from the
   locked inputs and compare split and artifact checksums. Missing evidence
   or a skipped audit fails the gate.
2. **Fidelity.** Require 100% normalized round-trip and zero `<unk>` IDs
   on every `v4WhitespaceSpecCases` input, the [stress cases](../benchmarks/compare_popular.py),
   all 7,944 held-out texts, the separate 10,000 BanglishRev sample and
   raw code/Markdown holdouts. Include literal control spellings. Feed raw
   inputs to each model, never pre-collapse v4 inputs.
3. **Parity.** Require identical token ID sequences and decoded text across
   Go JSON and compiled models, installed Python bindings and exported
   Hugging Face `tokenizers`, including single and batch calls. Disable
   automatic specials for plain text. Check explicit template IDs separately.
   For Unicode-only APIs pass the repaired input for invalid-byte cases and
   test raw malformed bytes directly in Go. Require streaming and prefix
   equivalence, the extended barrier checks and unchanged v3 golden IDs.
4. **Fertility and throughput.** Compare each size to its same-size v3
   baseline on identical ordered inputs. Fertility is total ordinary IDs
   divided by the sum of `len(text.split())` over input records. Compare
   before rounding. Report token counts and bytes per token as well.

Use the [7,944-text benchmark](../benchmarks/results/multi-axis-evaluation.json)
(4,726 frozen test records and 3,218 reviews, digest prefix `353fb3cc`)
in place of the issue's older 7,935-text run. Retain its proposed ceilings
with the [updated v3 baselines](../benchmarks/POPULAR_COMPARISON.md).

| Tokens per word | v3 28k | v4 28k maximum | v3 58k | v4 58k maximum |
|---|---:|---:|---:|---:|
| Overall | 1.477 | 1.50 | 1.319 | 1.34 |
| Bangla | 1.534 | 1.56 | 1.355 | 1.38 |
| Banglish | 1.484 | 1.48 | 1.327 | 1.33 |
| English | 1.096 | 1.15 | 0.999 | 1.05 |
| Code-mixed | 1.603 | 1.60 | 1.437 | 1.45 |

The following additional targets are provisional until the first measurements.

- On the [10,000-review sample](../benchmarks/results/operations-comparison.json)
  (digest prefix `24267460`), require fertility ≤ 1.02 times v3. Check the
  full ordered-input digest for both benchmarks. A changed sample needs
  its own paired baseline.
- Freeze separate raw Python, Go and Markdown holdouts before training.
  For each, require fertility ≤ 1.15 times v3 on raw inputs and ≤ 1.05
  times v3 when both receive the same v3-normalized copy. Report the raw
  cost of retaining layout separately. The collapsed comparison cannot
  satisfy the fidelity gate.
- Before embedding training, require 28k WANDS query and document
  fertility each ≤ 1.25. Require single-thread encoding throughput ≥ 95%
  of same-size v3 on the 7,944 texts with matched hardware, harness and
  repeat counts. Publish per-bucket results and all failures.
