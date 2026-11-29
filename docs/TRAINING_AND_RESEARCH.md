# Training and the model format

The banglatok Python wheel is an inference library with three bundled pretrained models (see [MODELS.md](MODELS.md)). For installation and using the package, start with the [user guide](USAGE.md); uv is recommended and pip is supported. Training tokenizers and preparing corpora use the Go `bntok` command from a repository clone, not Python API methods. Raw corpora are not bundled.

## Train without downloading a corpus

The eight records in [examples/training-records.jsonl](../examples/training-records.jsonl) are manually authored smoke data under the software license. They cover the four explicit language buckets; do not use the resulting model to claim trained quality.

```sh
go run ./cmd/bntok train -algorithm bpe -vocab 384 \
  -input examples/training-records.jsonl -out models/toy-bpe.json
banglatok -m models/toy-bpe.json --json 'আমি বাংলা বলি। ami bangla boli. meetingটা কখন?'
```

For your own corpus, use one JSON object per line with `text`, `bucket`, `group`, `source` and `split`. Buckets are `bangla`, `english`, `banglish`, and `code-mixed`; training rows use `split: "train"`. Attribution should be retained for external content. The default mixture gives sentence-weight contributions of 40/25/25/10; `-balanced` uses 25/25/25/25. Preserve related forms and duplicates within one group, and keep development/test groups out of training.

## Reproduce the original corpus

Read [CORPUS.md](../data/CORPUS.md) and `data/sources.lock.json` first. Downloading the original sources is a separate, potentially large operation with source-specific rights and privacy limits.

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

A fresh clone does not contain the datasets or trained vocabularies. In restricted environments, `BNTOK_GO` selects a local Go executable, while `GOCACHE`/`GOMODCACHE` can select writable caches.

To add the space-fusion layer the bundled models use, run `benchmarks/build_fused_model.py` on a BPE base, as in [MODELS.md](MODELS.md#how-they-were-built).

## Model contract

Models are versioned JSON with `version`, `algorithm`, `normalization`, learned `pieces`, and BPE merge information where applicable. The supported normalization is `nfc-whitespace-v1`. Piece scores must be finite and nonpositive. Version 2 BPE may include `space_fusion` and training-word caches. Training writes a `.meta.json` sidecar with parameters, corpus/model hashes, toolchain and duration.

NFC and whitespace collapse/trim preserve case, Bengali marks, ZWJ/ZWNJ, punctuation, digits, emoji and spelling. Invalid UTF-8 on the Go side becomes U+FFFD; Python rejects invalid surrogate strings. ID positions `0..3` are reserved for encoder controls and are not emitted or accepted as ordinary decoded text. IDs `4..259` encode raw UTF-8 bytes, learned pieces start at `260`, and version-2 fused IDs follow the base vocabulary. Literal text such as `<unk>`, `▁` or `<0x20>` is never interpreted as an instruction.

Unigram uses substring seeding, EM, expected-count pruning and Viterbi decoding; BPE uses ranked merges over Unicode characters. Neither format is a SentencePiece model. Replacing an encoder's tokenizer requires a compatible embedding table and adaptation. Tokenization speed, fertility or smaller vocabularies do not establish embedding quality.
