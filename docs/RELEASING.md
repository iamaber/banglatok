# Release procedure

Replace `X.Y.Z` with the release version. Run the hosted wheel workflow even if the local build passes. The hosted workflow tests Linux, macOS and Windows wheels.

## 1. Prepare and review the candidate

1. Review the software license, the bundled-model license (`MODEL_LICENSE.md`, `docs/MODELS.md`) and retained native notices. Raw corpora must not ship; only the documented `pretrained/` models do.
2. Update `project.version` in `pyproject.toml` and `CITATION.cff` together.
3. Run CI on the exact commit to release. Review failures rather than changing gates to make them pass.
4. Use a fresh output directory; do not reuse old saved development wheels.

From a clone with Go, a C compiler and Python installed:

```sh
python -m pip install build twine
python -m build --outdir dist/X.Y.Z
python -m twine check --strict dist/X.Y.Z/*
python tools/check_dist.py dist/X.Y.Z --version X.Y.Z
python -m pip install --force-reinstall --no-deps dist/X.Y.Z/*.whl
python -m unittest discover -s tests -v
python examples/quickstart.py
go test -race ./...
go vet ./...
```

`python -m build` builds the wheel from the generated source archive. Use this build for source changes so ignored files in the checkout cannot hide missing archive contents. `tools/check_dist.py` checks the native code, bundled models, demo model, type marker, version and platform tags, and license notices. It rejects excluded data, model and cache paths, as well as unexpected Python runtime dependencies.

Inference wheel tests use `tests/`; source archives intentionally omit `data/` and `models/`.

## 2. Run the hosted wheel workflow without publishing

Packaging pull requests run the build and test jobs without publishing. To run the workflow by hand, it must already exist on the default branch. In GitHub's Actions tab, select **Build and optionally publish release**, then **Run workflow**. Select the reviewed commit or branch and leave `publish` set to `false`.

It builds:

- Linux x86_64 and aarch64 in manylinux_2_28, each on a native runner.
- macOS x86_64 on an Intel runner.
- macOS arm64 on an Apple Silicon runner.
- Windows x86_64 on a Windows runner, with MinGW-w64 GCC from the preinstalled MSYS2 for cgo.

Each wheel has `cp310-abi3` platform tags for the Go shared library and CPython limited-API `_fast` extension. The workflow builds each wheel once with CPython 3.11, then installs and tests it on Python 3.10 through 3.15 on its matching runner. Free-threaded Python, PyPy and Windows on ARM are not validated.

Linux uses the verified setup-go toolchain mounted through cibuildwheel's documented `/host` filesystem. macOS sets a deployment target of 14.0. The filename encodes the minimum platform version. Running on a newer CI OS does not by itself validate every older OS release. Further deployment testing is welcome before broadening support claims.

Download the `release-distributions` artifact and inspect its source archive and five wheels. After the installed wheel tests pass, the final validation job runs Twine and `tools/check_dist.py`. Release those exact files. Do not substitute a local build for a failed artifact.

## 3. Configure owner-controlled publishing

A local build does not configure these account and repository settings:

- Confirm the intended GitHub repository is `iamaber/banglatok`. Review visibility and enable the appropriate issue and security settings.
- Confirm the PyPI project name is available to your account. An absent project page does not reserve the name.
- Enable PyPI account 2FA and configure a pending Trusted Publisher with project `banglatok`, owner `iamaber`, repository `banglatok`, workflow `release.yml`, environment `pypi`.
- Create the GitHub environment `pypi` with required reviewers and tag restrictions. Review any environment restrictions before uploading.
- Retain the pinned action SHAs; Dependabot can propose reviewed updates. No long-lived PyPI API token is required.

See the [PyPA publishing guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/) and [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/).

## 4. Publish the reviewed tag explicitly

After CI and platform tests pass, create and push the exact `vX.Y.Z` tag on the reviewed commit. Publishing requires repository and account authorization. Then dispatch `release.yml` from that tag with `publish=true`, for example with the authenticated GitHub CLI:

```sh
gh workflow run release.yml --ref vX.Y.Z -f publish=true
```

The workflow rejects publishing from a branch or a tag that disagrees with `pyproject.toml`. Ordinary pushes, pull requests and build-only dispatches do not upload to PyPI. Only the final protected publishing job has `id-token: write`.

## 5. Verify the public install

In a clean environment on each claimed platform:

```sh
uv pip install --only-binary=:all: banglatok==X.Y.Z       # and: python -m pip install ...
```

Run `examples/quickstart.py` and `banglatok --list-models` outside the checkout. Verify the published metadata, licenses and files. Update the installation instructions after the release is visible and installable. If the release is broken, follow PyPI's yanking procedure and publish a new version. Do not replace the published files.

After changing encoder code, regenerate the profile-guided optimization input with `go run -trimpath ./tools/pgo_profile -corpus data/processed/train.jsonl -out cmd/bntok-shared/default.pgo src/banglatok/pretrained/*.json`. `-trimpath` keeps local directory names out of the committed profile. A stale profile still builds correctly, but the code is less optimized.

A new or retrained bundled model needs a new minor version, because its IDs change. It also needs a `docs/MODELS.md` entry with its build command, checksums and limitations, a regenerated `.bntok` sidecar (`go run ./tools/compile_model src/banglatok/pretrained/*.json`) and a rerun of `benchmarks/compare_popular.py`.
