# Contributing

Discuss API changes in an issue before submitting a pull request. Explain any changes to tokenizer behavior, model formats or benchmark claims. Keep token IDs unchanged when improving speed, unless you are releasing a new model version. See [ROADMAP.md](ROADMAP.md) for upcoming milestones.

## Architecture map

| Path | Responsibility |
|---|---|
| `tokenizer/` | Pure-Go core: NFC/whitespace normalization, `unicode-v1` pre-tokenization, BPE/SuperBPE and Unigram trainers, encoders, decoders, and `.bntok` serialization. |
| `corpus/` | Go corpus fetching, preparation, and auditing utilities. |
| `cmd/bntok/` | CLI for `audit`, `fetch`, `prepare`, `train`, `fuse`, `compile`, and `evaluate`. |
| `cmd/bntok-shared/` + `internal/native/` | C-ABI shared library (`_go`) bridge exporting Go tokenizer operations to Python. |
| `src/banglatok/` | Zero-dependency Python wrapper, CLI (`__main__.py`), Hugging Face exporter (`_hf.py`), cp310-abi3 C fast-path (`_fast.c`), and bundled models in `src/banglatok/pretrained/`. |
| `benchmarks/` | Cross-tokenizer comparison harness, SentencePiece baselines, operations benchmarks, and raw JSON results. |
| `site/` | GitHub Pages documentation site and launch article. |

## Fast contribution paths

Pick the lightest workflow that covers your change:

1. **Docs, dialect failure cases, or benchmarks (no Go or C toolchain needed):**
   Edit Markdown, notebooks, examples, or benchmark scripts/reports directly. Run `ruff check examples benchmarks` and `ruff format --check examples benchmarks` if you touch Python files.
2. **Pure Go changes (`tokenizer/`, `corpus/`, `cmd/bntok/`, `internal/`):**
   Needs only Go 1.25+. Run `gofmt -l tokenizer internal cmd corpus tools`, `go vet ./...`, and `go test -race ./...`.
3. **Full Python + Go native changes (`src/banglatok/`, `cmd/bntok-shared/`, `internal/native/`):**
   Needs Python 3.10+, Go 1.25+, and a C compiler. Always reinstall with `uv pip install --reinstall .` after Go or package edits before running Python tests — otherwise tests run against the stale installed shared library.

## Development

Use Python 3.10 or newer and Go 1.25 or newer with a C compiler. On Windows, install MinGW-w64 GCC (for example `mingw-w64-ucrt-x86_64-gcc` via MSYS2) and ensure its `bin` directory is on `PATH` so cgo and `setup.py` can compile `_go.dll` and `_fast`.

The commands below use [uv](https://docs.astral.sh/uv/) for Python:

```sh
uv venv .venv/dev
source .venv/dev/bin/activate
uv pip install build twine ruff==0.15.20 mypy tokenizers numpy
uv pip install .
python -m unittest discover -s tests -v
go test -race ./...
go vet ./...
ruff check src tests tools examples setup.py benchmarks
ruff format --check src tests tools examples setup.py benchmarks
mypy --strict src/banglatok
```

With plain pip, replace `uv venv` with `python -m venv` and `uv pip` with `python -m pip`. Including `numpy` ensures NumPy array encode/decode tests run instead of silently skipping; `ruff==0.15.20` matches [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Optionally install CPU PyTorch to run PyTorch tensor tests locally as well.

The Python tests use the installed Go shared library. Reinstall with `uv pip install --reinstall .` after changing Go or Python package code so the tests use the new build.

Format changed Go files with `gofmt`. Use the standard library and existing APIs before adding dependencies or abstractions. For behavior changes, add a focused regression test that calls the native library.

## Package changes

Follow [the release procedure](docs/RELEASING.md) to build from a source archive, inspect package contents and test installed wheels. Do not add corpora, private text, credentials or research checkpoints to distributions. Bundle only the [documented models](docs/MODELS.md) in `src/banglatok/pretrained/`. Keep their token IDs byte-for-byte identical when improving performance. Set `BNTOK_MODEL` and `BNTOK_CORPUS` and run `go test ./tokenizer -bench Validation` to measure the native implementation.

## Pull requests

Explain the problem, the new behavior and the checks you ran. For native changes, include the operating system, architecture, Python version and Go version. Use a minimal hand-written example without private data. Keep discussion focused on the code and evidence.
