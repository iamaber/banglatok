# Changelog

All notable changes to **banglatok** are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Token ID contract:** Performance and runtime releases preserve token IDs byte-for-byte. Only deliberate model-version bumps (`v0.4.0` and `v0.6.0` below) change bundled model token IDs.

## [Unreleased]

## [0.8.0] - 2027-01-02

### Added
- `decode_stream` / `DecodeStream` for O(1)-per-token incremental decoding with UTF-8 byte-fallback buffering (PR #48).
- `ROADMAP.md`, `CHANGELOG.md`, Go `pkg.go.dev` doc comments and `tokenizer/example_test.go`.
- Shareable examples: `examples/bangla_token_tax.py`, `examples/langchain_splitter.py`, and `examples/banglish_retrieval_demo.ipynb`.

### Changed
- Small-batch GIL retention up to 2,048 bytes to avoid Python GIL reacquisition stalls beside busy threads (PR #44).
- Single-pass incremental NFC normalization stopping early when `max_length` is reached (PR #46).
- Early-stop encoding inside long runs without whitespace (e.g., base64, minified JSON, CJK) once `max_length` is met (PR #49).
- Cooperative yielding in saturated batch workers, cutting concurrent short-call p99 tail latency from milliseconds to ~100 µs (PR #50).
- Doubly-linked delta updates in Stage-2 BPE training for identical hashes with large training speedups (PR #53).
- Reduced overhead in Python `as_index` and decode error checks (PR #52) and odd-budget pair tie-breaks (PR #47).
- Refreshed 15-tokenizer multi-axis benchmark (`7,944` held-out texts) and Apple M5 operations benchmarks, redesigned README with light/dark SVGs, and resolved full-codebase audit findings (PRs #54–#57, #61).
- Reorganized `benchmarks/POPULAR_COMPARISON.md` so current 31 December 2026 results lead above the historical `v0.6.0` baseline.

### Fixed
- Resolved full-codebase audit findings across Go, C, Python, site, and benchmarks (PR #57).
- Bumped `actions/upload-pages-artifact` (PR #60).

## [0.7.0] - 2026-12-22

### Changed
- Updated `golang.org/x/text` to `0.39.0` and required Go 1.25+ for source builds.
- Standardized the `_fast` C extension filename to `abi3.so` across Python versions and rejected misnamed extensions in wheel validation.
- Stripped local toolchain paths from the bundled PGO profile.
- Expanded CI to run Hugging Face, NumPy, and PyTorch tests.
- Refreshed user guide outputs, platform minimums, Unicode 17 source-build normalization note (Go 1.27+), and model training source notices.

### Fixed
- Matched Hugging Face longest-first pair truncation.
- Locked array size while decoding to prevent concurrent resize bugs.
- Prevented `bntok train` from overwriting its input file and required `-pretok` with `-stage1-vocab`.
- Rejected training buckets without a mixture weight.
- Handled closed stdout pipes silently before final flush and formatted CLI failures on one line.
- Corrected early-stop throughput chart units to `docs/s` and tightened lossless/embedding documentation claims.

## [0.6.3] - 2026-12-19

### Changed
- Slimmed wheels by excluding redundant `.json` copies where precompiled `.bntok` sidecars are bundled, with ABI/handle/CLI guards.
- Highlighted `iamaber/banglatok-embed-base` (107M retrieval encoder trained natively on `bn-bpe-28k`) and documented the clean-room `v4` plan.

### Fixed
- Fixed `_fast.c` re-entrant `__index__` crashes, 32-bit caps, and Stage-2 Hugging Face export parity.
- Skipped `setup.py` guard test when `setuptools.command.bdist_wheel` is absent.

## [0.6.2] - 2026-12-08

### Added
- Portable `-stage2-word-punct` Stage-2 BPE option and multi-axis evaluation harness (`benchmarks/evaluate_axes.py`).

### Changed
- Avoided double-encoding long inputs and cached `PyLong` IDs in Python.
- Refreshed README benchmark results and charts.

### Fixed
- Hardened `v3` tokenization, Hugging Face exports, and evaluation edge cases.

## [0.6.1] - 2026-12-06

### Added
- `cp310-abi3` C shim (`_fast`) for zero-copy UTF-8 handling and fast list/decode marshaling.
- Native offsets, pair batching, and fast NumPy/PyTorch decode & tensor paths.
- Stage-2 verifier test and refreshed `default.pgo` profile.

### Changed
- Optimized Go `v3` encoder, Stage-2 barriers, caches, decode, and load paths.
- Added flat sorted Unigram trie and single-pass `AppendDecodeLimit`.
- Refreshed Apple M5 and NVIDIA L4 operations benchmarks and charts.

## [0.6.0] - 2026-12-02

### Changed (Breaking — Token IDs changed)
- Upgraded both bundled models (`bn-bpe-58k` and `bn-bpe-28k`) from `v2` to **`v3` BPE** using native leading spaces, the script-aware `unicode-v1` pre-tokenizer, and word-only Stage-2 SuperBPE merges (trained on the same splits as `0.4.0`/`0.5.0`). Re-encode any previously stored token IDs.

### Added
- `v3` BPE format with `leadspace` and `unicode-v1` pre-tokenizers and word-only Stage-2 SuperBPE training.

## [0.5.0] - 2026-12-02

### Added
- Native batch decoding (`decode_batch`), `text_pair` encoding, and `return_offsets_mapping`.
- CLI `--decode` mode and batched piped input.
- Standalone compiled `.bntok` model loading, atomic artifact writes, `bntok fuse`, `bntok compile`, and configurable training mixtures.

### Changed
- Sped up long-word encoding, added early-stop at `max_length`, reused Unigram training state, and streamlined BPE pair updates.
- Fixed empty-text evaluation metrics and made CLI pipe newline tests portable.

## [0.4.1] - 2026-11-30

### Changed
- Packaging and release hygiene patch following `v0.4.0`.

## [0.4.0] - 2026-11-30

### Changed (Breaking — Token IDs changed)
- Consolidated the 28k model lineup to a single `bn-bpe-28k` model.
- Retrained both `bn-bpe-58k` and `bn-bpe-28k` (`v2`) with Ben-10, FeniVerse v1, BD-Dialect v2, permitted private speech transcripts, and synthetic Banglish data (plus Global Voices Bengali and Storybooks Bangladesh for `bn-bpe-28k`). Re-encode any previously stored token IDs.

### Fixed
- Rendered Hugging Face training summary text verbatim without brace formatting bugs.

## [0.3.0] - 2026-11-25

### Added
- Bundled `bn-bpe-28k-v2` and published public-corpus model provenance.

### Removed
- Removed deprecated `bntok encode` CLI subcommand.

## [0.2.4] - 2026-11-18
- Maintenance release.

## [0.2.3] - 2026-11-14
- Maintenance release.

## [0.2.2] - 2026-11-13
- Published training corpus references, Hub benchmarks, and documentation corrections.

## [0.2.1] - 2026-11-13
- Added usage guides and consistent installation documentation.

## [0.2.0] - 2026-11-13
- Initial public tagged release of banglatok.

[Unreleased]: https://github.com/iamaber/banglatok/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/iamaber/banglatok/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/iamaber/banglatok/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/iamaber/banglatok/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/iamaber/banglatok/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/iamaber/banglatok/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/iamaber/banglatok/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/iamaber/banglatok/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/iamaber/banglatok/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/iamaber/banglatok/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/iamaber/banglatok/compare/v0.2.4...v0.3.0
[0.2.4]: https://github.com/iamaber/banglatok/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/iamaber/banglatok/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/iamaber/banglatok/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/iamaber/banglatok/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/iamaber/banglatok/releases/tag/v0.2.0
