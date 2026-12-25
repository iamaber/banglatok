"""Validate native tokenizer release contents before publishing."""

import argparse
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

NAME = "banglatok"
NOTICES = {
    "LICENSE",
    "MODEL_LICENSE.md",
    "THIRD_PARTY_NOTICES.md",
    "third_party/licenses/GO-LICENSE",
    "third_party/licenses/X-TEXT-LICENSE",
    "third_party/licenses/X-TEXT-PATENTS",
}
LICENSE_EXPRESSION = "MIT AND BSD-3-Clause AND CC-BY-SA-4.0"
WHEEL_PACKAGE_DATA = {
    "data/demo-unigram.json",
    "pretrained/bn-bpe-58k.bntok",
    "pretrained/bn-bpe-28k.bntok",
}
SDIST_PACKAGE_DATA = WHEEL_PACKAGE_DATA | {
    "pretrained/bn-bpe-58k.json",
    "pretrained/bn-bpe-28k.json",
}


EXCLUDED_PARTS = {"models", "research", ".git", ".cache", "__pycache__"}
EXCLUDED_SDIST_PARTS = {".audit", ".venv", "dist"}
EXCLUDED_DATA_DIRS = {("data", "raw"), ("data", "processed")}
COMPILED_EXT_SUFFIXES = {".so", ".dylib", ".dll", ".pyd"}


def _has_segment_pair(parts: tuple[str, ...], pair: tuple[str, str]) -> bool:
    return any(parts[i : i + 2] == pair for i in range(len(parts) - 1))


def check_paths(names: set[str], *, sdist: bool = False) -> None:
    excluded = EXCLUDED_PARTS | EXCLUDED_SDIST_PARTS if sdist else EXCLUDED_PARTS
    for name in names:
        path = PurePosixPath(name)
        parts = path.parts
        if (
            path.is_absolute()
            or ".." in parts
            or excluded.intersection(parts)
            or any(p == ".env" or p.startswith(".env.") for p in parts)
            or any(_has_segment_pair(parts, pair) for pair in EXCLUDED_DATA_DIRS)
            or (
                sdist
                and path.name.startswith(("_go.", "_fast."))
                and path.suffix in COMPILED_EXT_SUFFIXES
            )
        ):
            raise ValueError(f"excluded content in distribution: {name}")


def check(directory: Path, version: str) -> None:
    sources = sorted(directory.glob("*.tar.gz"))
    wheels = sorted(directory.glob("*.whl"))
    source = directory / f"{NAME}-{version}.tar.gz"
    if sources != [source] or not wheels:
        raise ValueError("require one matching-version sdist and at least one wheel")
    with tarfile.open(source, "r:gz") as archive:
        prefix = f"{NAME}-{version}/"
        paths = {n.removeprefix(prefix) for n in archive.getnames()}
        check_paths(paths, sdist=True)
        required = {
            "pyproject.toml",
            "setup.py",
            "go.mod",
            "go.sum",
            "tokenizer/model.go",
            "cmd/bntok-shared/main.go",
            "cmd/bntok-shared/default.pgo",
            "internal/atomicfile/atomicfile.go",
            "internal/native/native.go",
            f"src/{NAME}/_fast.c",
            f"src/{NAME}/_fast.pyi",
            *(f"src/{NAME}/{name}" for name in SDIST_PACKAGE_DATA),
            *NOTICES,
        }
        if not required <= paths:
            raise ValueError(f"sdist is missing required files: {sorted(required - paths)}")
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            paths = set(archive.namelist())
            check_paths(paths)
            info = f"{NAME}-{version}.dist-info"
            metadata_name = f"{info}/METADATA"
            if metadata_name not in paths:
                raise ValueError(f"wheel version differs: {wheel.name}")
            metadata = BytesParser().parsebytes(archive.read(metadata_name))
            if metadata["Name"] != NAME or metadata["Version"] != version:
                raise ValueError(f"wheel name/version differs: {wheel.name}")
            if metadata["License-Expression"] != LICENSE_EXPRESSION:
                raise ValueError("wheel license expression does not cover native code and models")
            if metadata.get_all("Requires-Dist"):
                raise ValueError("unexpected Python runtime dependencies")
            if metadata["Requires-Python"] != ">=3.10":
                raise ValueError("unexpected Python support range")
            runtime = {f"{NAME}/_go{s}" for s in (".so", ".dylib", ".dll")}
            if len(runtime.intersection(paths)) != 1:
                raise ValueError("wheel must contain exactly one native runtime")
            fast_ext = {
                p for p in paths if p.startswith(f"{NAME}/_fast.") and p.endswith((".so", ".pyd"))
            }
            if fast_ext not in ({f"{NAME}/_fast.abi3.so"}, {f"{NAME}/_fast.pyd"}):
                raise ValueError("wheel must contain only _fast.abi3.so or _fast.pyd")
            required = {f"{NAME}/{name}" for name in WHEEL_PACKAGE_DATA} | {f"{NAME}/py.typed"}
            required.update(f"{info}/licenses/{n}" for n in NOTICES)
            if not required <= paths:
                raise ValueError(
                    f"wheel is missing models/types/notices: {sorted(required - paths)}"
                )
            raw_json = sorted(
                p for p in paths if p.startswith(f"{NAME}/pretrained/") and p.endswith(".json")
            )
            if raw_json:
                raise ValueError(f"wheel must not include raw pretrained JSON models: {raw_json}")
            wheel_metadata = BytesParser().parsebytes(archive.read(f"{info}/WHEEL"))
            tags = wheel_metadata.get_all("Tag", [])
            if (
                wheel_metadata["Root-Is-Purelib"] != "false"
                or not tags
                or any(not t.startswith("cp310-abi3-") or t.endswith("-any") for t in tags)
            ):
                raise ValueError("native wheel must use cp310-abi3 platform tags")
        print(f"Verified {wheel.name}")
    print(f"Verified {source.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    try:
        check(args.directory, args.version)
    except (ValueError, KeyError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.error(str(error))
