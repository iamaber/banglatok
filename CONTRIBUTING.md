# Contributing

Discuss API changes in an issue before submitting a pull request. Explain any changes to tokenizer behavior, model formats or benchmark claims. Keep token IDs unchanged when improving speed, unless you are releasing a new model version.

## Development

Use Python 3.10+ and Go 1.24.9+ with a C compiler. We recommend [uv](https://docs.astral.sh/uv/) for the Python side:

```sh
uv venv .venv/dev
source .venv/dev/bin/activate
uv pip install build twine ruff mypy tokenizers
uv pip install .
python -m unittest discover -s tests -v
go test -race ./...
go vet ./...
ruff check src tests tools examples setup.py benchmarks
ruff format --check src tests tools examples setup.py benchmarks
mypy --strict src/banglatok
```

With plain pip, replace `uv venv` with `python -m venv` and `uv pip` with `python -m pip`.

`ty check` type-checks the whole checkout, including `tools/` and `benchmarks/`. CI does not run it.

Tests exercise the installed Go shared library. After changing Go or Python package code, reinstall with `uv pip install --reinstall .` before testing. Running against an old wheel can test an obsolete native runtime.

Format changed Go files with `gofmt`. Prefer the standard library and the existing small API over new dependencies or generic abstractions. Add a focused regression test for behavior changes, and test actual native behavior rather than mocked return values.

## Package changes

Follow [the release procedure](docs/RELEASING.md) to build from a source archive, inspect package contents and test installed wheels. Do not add corpora, private text, credentials or research checkpoints to distributions. Bundle only the [documented models](docs/MODELS.md) in `src/banglatok/pretrained/`. Keep their token IDs byte-for-byte identical when improving performance. Set `BNTOK_MODEL` and `BNTOK_CORPUS` and run `go test ./tokenizer -bench Validation` to measure the native implementation.

## Pull requests

Explain the problem, resulting behavior and verification. Include OS/architecture and Python/Go versions for native changes. Use a minimal hand-written reproduction instead of uploading private data. Keep discussion respectful and specific; review the code and evidence rather than the person.
