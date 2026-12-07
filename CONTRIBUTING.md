# Contributing

Discuss API changes in an issue before submitting a pull request. Explain any changes to tokenizer behavior, model formats or benchmark claims. Keep token IDs unchanged when improving speed, unless you are releasing a new model version.

## Development

Use Python 3.10 or newer and Go 1.24.9 or newer with a C compiler. The commands below use [uv](https://docs.astral.sh/uv/) for Python:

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

The Python tests use the installed Go shared library. Reinstall with `uv pip install --reinstall .` after changing Go or Python package code so the tests use the new build.

Format changed Go files with `gofmt`. Use the standard library and existing APIs before adding dependencies or abstractions. For behavior changes, add a focused regression test that calls the native library.

## Package changes

Follow [the release procedure](docs/RELEASING.md) to build from a source archive, inspect package contents and test installed wheels. Do not add corpora, private text, credentials or research checkpoints to distributions. Bundle only the [documented models](docs/MODELS.md) in `src/banglatok/pretrained/`. Keep their token IDs byte-for-byte identical when improving performance. Set `BNTOK_MODEL` and `BNTOK_CORPUS` and run `go test ./tokenizer -bench Validation` to measure the native implementation.

## Pull requests

Explain the problem, the new behavior and the checks you ran. For native changes, include the operating system, architecture, Python version and Go version. Use a minimal hand-written example without private data. Keep discussion focused on the code and evidence.
