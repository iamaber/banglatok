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
- 2 Cents Podcast YouTube automatic captions (Bengali), used with the channel
  owner's permission for training and distributing the resulting model files.
  The captions themselves are not redistributed.
- Synthetic Banglish sentences: Bengali-script sentences from the Ben-10 and
  YouTube caption training records, written in Latin letters by OpenAI
  gpt-6-luna.

`bn-bpe-28k` additionally learned from:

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
then learned with BPE training, space fusion and word-frequency counting. No
viewer comments were used. Five synthetic Banglish sentences were written from
the 2 Cents Podcast channel's video descriptions, under the same permission.

Everything else in this repository and in the distributions, including the tokenizer software and the hand-authored demo vocabulary, is covered by `LICENSE` (MIT) and `THIRD_PARTY_NOTICES.md`.
