# Roadmap

This roadmap tracks planned milestones for **banglatok**. Priorities and timelines may shift based on community feedback and benchmark evidence; discuss proposals in [GitHub Issues](https://github.com/iamaber/banglatok/issues).

## Near term: `v0.8.0`

- **Ship `decode_stream` / `DecodeStream` to PyPI:** Include the O(1)-per-token incremental streaming decoder (currently on `main`) with full UTF-8 byte-fallback buffering and `step()` / `flush()` / `reset()` APIs.
- **Ship post-`0.7.0` runtime & training optimizations:** Bundle the verified serving speedups already on `main` (small-batch GIL retention, incremental single-pass NFC normalization, early-stop inside unspaced runs, cooperative batch-worker yielding, and doubly-linked Stage-2 BPE training updates — all keeping `v3` token IDs byte-for-byte identical).
- **Updated PyPI & Hugging Face cards:** Refresh package READMEs, model cards, and release benchmarks to match the `v0.8.0` measurements.
- **README snippet CI verification:** Execute Python and CLI snippets from `README.md` and `docs/USAGE.md` in CI against the built wheel so docs cannot drift from the API.

## Next major model generation: `v4` ([issue #35](https://github.com/iamaber/banglatok/issues/35))

The bundled `v3` models (`bn-bpe-58k`, `bn-bpe-28k`) carry a CC BY-SA 4.0 license and collapse whitespace runs and newlines. Planned `v4` models aim to solve both for LLM pretraining and commercial deployment:

- **Apache-2.0 clean-room corpus:** Train on permissively licensed, fully auditable public sources with no share-alike or private-dataset restrictions.
- **Lossless whitespace and newline preservation:** Round-trip exact indentation, blank lines, code blocks, and markdown structure instead of collapsing whitespace to a single space.
- **Reserved chat / instruct special tokens:** Reserve structured slots for roles, tool calls, and thinking markers alongside `<pad>`, `<unk>`, `<s>`, and `</s>`.
- **No silent ID breaks:** Ship `v4` under explicit new versioned model names so existing `v3` token ID contracts remain stable.

## Ecosystem integrations

- **Native Hugging Face `PreTrainedTokenizer` fast backend:** Tighter integration beyond static `save_huggingface()` export so users can plug banglatok directly into `transformers` and `datasets` pipelines.
- **Hub model loading:** Support `Tokenizer.from_pretrained("iamaber/...")` to fetch versioned `.bntok` artifacts directly from the Hugging Face Hub with checksum verification (while keeping bundled models 100% offline).
- **Framework recipes:** Maintained examples and adapters for LangChain, LlamaIndex, and vLLM serving stacks (starting with [`examples/langchain_splitter.py`](examples/langchain_splitter.py)).

## Community & multi-script expansion

- **PR-driven "Bangla Token Tax" leaderboard:** Invite reproducible community submissions (using [`examples/bangla_token_tax.py`](examples/bangla_token_tax.py) and the benchmark report issue template), including refreshed Linux `x86_64` competitor baselines alongside Apple M5 `arm64`.
- **Reusable South Asian & code-mixed training templates:** Generalize the `unicode-v1` + word-only Stage-2 SuperBPE recipes for related scripts and romanized registers — including **Assamese**, **Hinglish/Hindi**, **Roman Urdu/Urdu**, and **Nepali**.
