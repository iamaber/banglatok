# Linux x86_64 benchmark kit

Help [issue #65](https://github.com/iamaber/banglatok/issues/65) collect
independent CPU results. Run from the repository root on an idle Linux
`x86_64` host. Each run creates a JSON report with raw timings and a Markdown
summary. The default paths are `benchmarks/results/linux-x86_64-<cpu-slug>.json`
and the corresponding `.md`. Existing files are never overwritten. Use a fresh
`--output path/to/run.json` for another run on the same CPU.

## Set up once

Use CPython 3.10+ with a virtual environment, Git, curl and sha256sum. The
following installs the released wheel. To measure this checkout instead,
substitute `python -m pip install .` with Go 1.25+ and a C compiler installed.
The report records the installed package version and checkout commit separately.

```bash
python3 -m venv .venv/bench
source .venv/bench/bin/activate
python -m pip install banglatok
```

For a fast offline check with just the bundled models, run

```bash
python benchmarks/run_linux_x86_64.py --smoke --output "$(mktemp -d)/smoke.json"
```

Download the first 64 MiB of [BanglishRev](https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset)
(`reviews v1.json`, CC BY-NC-SA 4.0). Keep the data outside the repository.

```bash
mkdir -p "$HOME/.cache/banglatok"
reviews="$HOME/.cache/banglatok/reviews-v1-head64m.json"
curl -fL --range 0-67108863 -o "$reviews" \
  'https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset/resolve/main/reviews%20v1.json'
printf '%s  %s\n' 553b8e1eab436e71fb29d7159acf508f0ddc34778f6eab8a9d710ba655497f72 "$reviews" | sha256sum -c -
```

## Run one benchmark

**Native only** measures both bundled models with no extra dependencies.

```bash
python benchmarks/run_linux_x86_64.py --reviews "$reviews" --native-only
```

**Full comparison** also tries both tiktoken encodings, six Transformers
tokenizers, BNLP's SentencePiece model and its Python wrapper. Install the
optional tools and model once. The first comparison can download tokenizer
assets. Missing packages and unavailable models appear under `skipped`.

```bash
python -m pip install -r benchmarks/popular-requirements.txt
curl -fL -o "$HOME/.cache/banglatok/bnlp.model" \
  https://raw.githubusercontent.com/sagorbrur/bnlp/master/model/bn_spm.model
python -m pip install bnlp-toolkit
```

```bash
python benchmarks/run_linux_x86_64.py --reviews "$reviews" --mode full
```

If you already ran native only, use `--output` with the same CPU filename
and a `-full.json` suffix. Use `--bnlp-model FILE` for an existing BNLP
model and repeat `--sentencepiece FILE` for other local models. The BNLP wrapper
loops over texts for its batch measurement.

## Verify the workload

- Full mode uses 10,000 reviews and five timed passes. `--mode quick` uses
  1,000 reviews and three passes. The harness warms up each tokenizer, shuffles
  timing order, and reports median decimal MB/s for single calls and batches
  of 64 with one thread. It sets `TOKENIZERS_PARALLELISM=false` and
  `RAYON_NUM_THREADS=1`. Native batches of 1,024 use all logical CPUs separately.
- `--reviews` accepts the prefix or the original file. The runner checks the
  first 67,108,864 bytes, then uses [load_reviews](compare_popular.py) to parse
  complete records, normalize, filter, deduplicate and shuffle with seed
  `20261110`. The full sample has 1,306,500 UTF-8 bytes. Its
  `corpus.ordered_text_sha256` must be
  `f951d9ade8c55128c8d9436c78773a070e4416fe24fd80a0c17291f670ba5d2b`.
- As in [measure_operations.py](measure_operations.py), the digest covers
  normalized texts in measurement order joined by a single LF, encoded as
  UTF-8 with no trailing LF. Compare only matching digests. The historical
  operations sample (`24267460…`) included reviews from a truncated record
  and differs from the current sample ([#58](https://github.com/iamaber/banglatok/issues/58)).
- For a custom offline check, use `--sample-jsonl sample.jsonl --native-only`.
  Each UTF-8 line must contain an object such as `{"text":"আমি ভালো আছি"}`.
  The source hash covers the entire file. The sample keeps nonempty normalized
  texts in file order up to the mode limit, including duplicates.

## Submit a PR for #65

- [ ] Run directly on bare metal, outside Docker, VMs and CPU-limited jobs.
      Check `environment.container_detected` is false, `cgroup_quota_cpus` is
      null and `affinity_cpus` equals `logical_cpus`. Detection is best effort.
      A quota of 2 on a 16-thread host can skew all-core throughput.
- [ ] Use full mode with the verified prefix. Check both hashes, CPU model,
      package versions and skipped contenders. Include the exact install and
      run commands, power settings and any unusual background load.
- [ ] Review skip messages for local paths or private details. Commit just
      the new CPU-specific JSON and Markdown pair. Leave the existing Apple
      reports untouched and exclude text, model files and caches.
- [ ] Link the PR to [#65](https://github.com/iamaber/banglatok/issues/65)
      and share the summary there, including unexpected results.
