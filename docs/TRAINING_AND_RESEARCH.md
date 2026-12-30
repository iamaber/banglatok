# Training and the model format

The Python wheel bundles two pretrained [models](MODELS.md) for tokenization. See the [user guide](USAGE.md) to install and use the package. To train tokenizers or prepare corpora, run the Go `bntok` command from a repository clone. The wheel does not include raw corpora.

## Train without downloading a corpus

[The example corpus](../examples/training-records.jsonl) contains eight hand-written records under the software license. It covers all four language buckets. Use it to check that training works, not to measure tokenizer quality.

```sh
go run ./cmd/bntok train -algorithm bpe -vocab 384 \
  -input examples/training-records.jsonl -out models/toy-bpe.json
banglatok -m models/toy-bpe.json --json 'আমি বাংলা বলি। ami bangla boli. meetingটা কখন?'
```

Use one JSON object per line with `text`, `bucket`, `group`, `source` and `split`. The default sentence weights are 40% Bangla, 25% English, 25% Banglish and 10% code-mixed. `-balanced` assigns 25% to each of those buckets. Use `-mixture auto` to weight the buckets in your input equally or `-mixture b1=w1,b2=w2` to set your own weights. Training stops if a record's bucket has no weight. Set `split: "train"` for training records and retain attribution for external sources. Keep related forms and duplicates in the same group. Keep development and test groups out of training.

## Reproduce the original corpus

Read [CORPUS.md](../data/CORPUS.md) and `data/sources.lock.json` first. Downloading the original sources is a separate operation. The download may be large, and each source has its own rights and privacy limits.

```sh
go build -o bin/bntok ./cmd/bntok
bin/bntok fetch
bin/bntok prepare
bin/bntok audit
bin/bntok train -vocab 32000 -out models/unigram-32000.json
bin/bntok train -algorithm bpe -vocab 32000 -out models/bpe-32000.json
bin/bntok evaluate -model models/unigram-32000.json
make matrix
```

A fresh clone does not contain the downloaded datasets or the vocabularies produced by these commands. Set `GO` to select a local Go executable for `make` commands (for example `GO=/path/to/go make matrix`), or `BNTOK_GO` for Python source builds via `setup.py`. Set `GOCACHE` and `GOMODCACHE` if you need writable cache directories.

To train a version 3 BPE model, pass `-pretok unicode-v1` or `-pretok leadspace`. Set `-stage1-vocab` for two-stage SuperBPE. The bundled `0.6.0` models use `unicode-v1` to separate scripts, digits and punctuation. They use native leading spaces, restrict second-stage merges to words and cache the 64,000 most frequent non-piece chunks. For example:

```sh
bin/bntok train -algorithm bpe -pretok unicode-v1 \
  -stage1-vocab 50000 -vocab 57925 -max-piece-runes 13 \
  -stage2-max-piece-runes 24 -stage2-word-only \
  -input data/processed/train.jsonl -out models/bn-v3-58k.json
bin/bntok compile models/bn-v3-58k.json
```

Use `-stage2-word-punct` instead of `-stage2-word-only` to allow one trailing `।`, `.`, `,`, `?`, or `!` in a learned phrase. Both flags require a v3 BPE pre-tokenizer and a positive `-stage1-vocab` smaller than `-vocab`. Use `-min-char-count N` with `-pretok` to drop rare non-ASCII, non-Bengali base characters below raw count `N` from the v3 BPE alphabet (they still round-trip through UTF-8 byte fallback; default `0` keeps all).

`bntok fuse` and `bntok compile` still support legacy version 2 space-fused models.

## Model contract

Models are JSON objects with `version`, `algorithm`, `normalization` and learned `pieces`. BPE models also store merge information. The supported normalization is `nfc-whitespace-v1`. Piece scores must be finite and nonpositive. Version 2 BPE may store `space_fusion` and training-word caches. Version 3 BPE stores `pre_tokenizer`, which is either `leadspace` or `unicode-v1`, along with leading-space pieces and chunk caches. Two-stage models also store `stage1_merges`. Decoding removes the initial space. Training writes a `.meta.json` file with the parameters, corpus and model hashes, toolchain and duration.

The tokenizer applies NFC normalization, collapses runs of whitespace and trims leading and trailing whitespace. It preserves case, Bengali marks, zero-width joiners and non-joiners, punctuation, digits, emoji and spelling. The Go tokenizer replaces invalid UTF-8 with U+FFFD. The Python interface rejects surrogate code points in the text it reads; with `max_length`, it can stop before the end of a long text. IDs 0 through 3 are control tokens. The tokenizer does not emit them for ordinary text or decode them as ordinary text. IDs 4 through 259 represent raw UTF-8 bytes. Learned pieces start at ID 260, and version 2 fused IDs follow the base vocabulary. Literal text such as `<unk>`, `▁` or `<0x20>` remains ordinary text.

Unigram uses substring seeding, expectation maximization, expected-count pruning and Viterbi decoding. BPE uses ranked merges over Unicode characters. Neither format is a SentencePiece model. Replacing an encoder's tokenizer requires a compatible embedding table and adaptation. Tokenization speed, fertility or smaller vocabularies do not establish embedding quality.
