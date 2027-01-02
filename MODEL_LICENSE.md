# Bundled model files

The JSON and `.bntok` files in `src/banglatok/pretrained/` are licensed under
the Creative Commons Attribution-ShareAlike 4.0 International License
(CC BY-SA 4.0): https://creativecommons.org/licenses/by-sa/4.0/legalcode

Both bundled models contain subword vocabularies, merge rules and frequent-word
lists learned from:

- Bengali Wikipedia (dump `20231101.bn`, via the `wikimedia/wikipedia`
  dataset). © Wikipedia contributors, CC BY-SA 3.0 / GFDL.
- Tatoeba sentences, via the ManyThings.org Anki exports. © Tatoeba
  contributors, CC BY 2.0.
- BanglaTLit, https://github.com/farhanishmam/BanglaTLit. MIT License.
- Ben-10 dialect speech transcripts by Bengali.AI,
  https://huggingface.co/datasets/bengaliAI/Ben-10, commit
  `ec1613b99066de1cd92dde0e9f054cbb2905d67f`. CC0 1.0.
- FeniVerse v1 (Feni dialect), doi:10.17632/25r923frfj.1. CC BY 4.0.
- BD-Dialect v2, Rahman, Hasan Muna and Prity (2026),
  doi:10.17632/k769s4vk5z.2. CC BY 4.0.
- A private internal dataset of Bengali speech transcripts, used with the data
  owner's permission for training and distributing the resulting model files.
  The dataset itself is not redistributed.
- Synthetic Banglish sentences: Bengali-script sentences from the Ben-10 and
  private internal training records, written in Latin letters by OpenAI
  gpt-6-luna.

The training data for `bn-bpe-28k` also includes:

- Global Voices Bengali articles by their credited authors and translators,
  https://bn.globalvoices.org/. Global Voices original prose is CC BY 3.0 under
  its attribution policy:
  https://globalvoices.org/about/global-voices-attribution-policy/. Partner
  republications, quotations, captions and embeds were excluded.
- Storybooks Bangladesh stories whose individual colophons declare CC BY 3.0
  or CC BY 4.0, including the credited writers and translators,
  https://global-asp.github.io/storybooks-bangladesh/stories/bn/. Source
  snapshot: `global-asp/storybooks-bangladesh@66907f9ec1af273526d70f1e54ffb0f1f9a41d73`.

Changes: source text was NFC- and whitespace-normalized, filtered, deduplicated
and split as described in `data/CORPUS.md` and `docs/MODELS.md`. The models were
then learned with BPE training, space fusion and word-frequency counting.

Everything else in this repository and in the distributions, including the tokenizer software and the hand-authored demo vocabulary, is covered by `LICENSE` (MIT) and `THIRD_PARTY_NOTICES.md`.

## Commercial & Licensing FAQ

> *This summary is provided for convenience and is not legal advice. Have your legal counsel review license obligations for your specific commercial deployment.*

### Why are the bundled `v3` models CC BY-SA 4.0?
The bundled `bn-bpe-58k` and `bn-bpe-28k` vocabularies were trained partly on Bengali Wikipedia (`CC BY-SA 3.0`), so they are distributed under `CC BY-SA 4.0` (ShareAlike) to stay faithful to upstream provenance.

### What is MIT vs. CC BY-SA 4.0?
- **Software & trainer (`MIT` + Go runtime `BSD-3-Clause`):** The Go core, Python wrapper, C-ABI extension, CLI, and `cmd/bntok` trainer are permissively licensed. If you train your own vocabulary on your own permissively licensed corpus, your resulting model file has no ShareAlike obligation from banglatok.
- **Bundled `v3` pretrained files (`CC BY-SA 4.0`):** `bn-bpe-58k.bntok`, `bn-bpe-28k.bntok`, and their Hugging Face exports carry attribution and ShareAlike terms if you modify or redistribute those model files or derivatives of them.

### What if my company needs a permissive (non-ShareAlike) pretrained Bangla/Banglish model?
- **Option 1 (Today):** Train a clean-room vocabulary with `cmd/bntok train` on your own permissive corpus (MIT/Apache-2.0/CC0/CC-BY datasets) and load it via `Tokenizer.from_file(...)`.
- **Option 2 (Planned `v4`):** Clean-room **Apache-2.0** pretrained models (with lossless whitespace preservation and chat special tokens) are tracked in [issue #35](https://github.com/iamaber/banglatok/issues/35). Subscribe or star the repository to follow `v4`.
