"""Exercise the release gate with actual wheel/sdist archives."""

import importlib.util
import io
import subprocess
import sys
import tarfile
import tempfile
import unittest
import unittest.mock
import zipfile
from pathlib import Path
from types import SimpleNamespace


class DistributionTests(unittest.TestCase):
    def check(
        self,
        *,
        omit_native=False,
        omit_fast=False,
        omit_model=False,
        include_raw_json=False,
        leak=False,
        wrong_version=False,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            notices = [
                "LICENSE",
                "MODEL_LICENSE.md",
                "THIRD_PARTY_NOTICES.md",
                "third_party/licenses/GO-LICENSE",
                "third_party/licenses/X-TEXT-LICENSE",
                "third_party/licenses/X-TEXT-PATENTS",
            ]
            wheel_data = [
                "data/demo-unigram.json",
                "pretrained/bn-bpe-58k.bntok",
                "pretrained/bn-bpe-28k.bntok",
            ]
            sdist_data = [
                *wheel_data,
                "pretrained/bn-bpe-58k.json",
                "pretrained/bn-bpe-28k.json",
            ]
            source = [
                "pyproject.toml",
                "setup.py",
                "go.mod",
                "go.sum",
                "tokenizer/model.go",
                "internal/atomicfile/atomicfile.go",
                "internal/native/native.go",
                "cmd/bntok-shared/main.go",
                "cmd/bntok-shared/default.pgo",
                "src/banglatok/_fast.c",
                "src/banglatok/_fast.pyi",
                *(f"src/banglatok/{name}" for name in sdist_data),
                *notices,
            ]
            with tarfile.open(root / "banglatok-0.1.0a1.tar.gz", "w:gz") as archive:
                for name in source:
                    entry = tarfile.TarInfo(f"banglatok-0.1.0a1/{name}")
                    entry.size = 1
                    archive.addfile(entry, io.BytesIO(b"x"))
            info = "banglatok-0.1.0a1.dist-info"
            with zipfile.ZipFile(
                root / "banglatok-0.1.0a1-cp310-abi3-linux_x86_64.whl", "w"
            ) as archive:
                version = "9.9.9" if wrong_version else "0.1.0a1"
                archive.writestr(
                    f"{info}/METADATA",
                    f"Name: banglatok\nVersion: {version}\n"
                    "License-Expression: MIT AND BSD-3-Clause AND CC-BY-SA-4.0\n"
                    "Requires-Python: >=3.10\n",
                )
                archive.writestr(
                    f"{info}/WHEEL", "Root-Is-Purelib: false\nTag: cp310-abi3-linux_x86_64\n"
                )
                for name in notices:
                    archive.writestr(f"{info}/licenses/{name}", "notice")
                for name in [*wheel_data, "py.typed"]:
                    if not (omit_model and name.startswith("pretrained/")):
                        archive.writestr(f"banglatok/{name}", "fixture")
                if include_raw_json:
                    archive.writestr("banglatok/pretrained/bn-bpe-58k.json", "{}")
                if not omit_native:
                    archive.writestr("banglatok/_go.so", b"native fixture")
                if not omit_fast:
                    archive.writestr("banglatok/_fast.abi3.so", b"fast fixture")
                if leak:
                    archive.writestr("data/raw/private.jsonl", "must not ship")
            return subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parents[1] / "tools/check_dist.py"),
                    str(root),
                    "--version",
                    "0.1.0a1",
                ],
                capture_output=True,
                text=True,
            )

    def test_complete_release_archives_are_accepted(self):
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_native_runtime_is_rejected(self):
        result = self.check(omit_native=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("native runtime", result.stderr)

    def test_missing_fast_extension_is_rejected(self):
        result = self.check(omit_fast=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("_fast", result.stderr)

    def test_missing_bundled_model_is_rejected(self):
        result = self.check(omit_model=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pretrained/bn-bpe-58k.bntok", result.stderr)

    def test_raw_pretrained_json_in_wheel_is_rejected(self):
        result = self.check(include_raw_json=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("raw pretrained JSON", result.stderr)

    def test_raw_corpus_is_rejected(self):
        result = self.check(leak=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("excluded content", result.stderr)

    def test_wrong_release_version_is_rejected(self):
        result = self.check(wrong_version=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("version", result.stderr)

    def test_setup_limited_api_guards(self):
        try:
            has_bdist_wheel = importlib.util.find_spec("setuptools.command.bdist_wheel") is not None
        except ModuleNotFoundError:
            has_bdist_wheel = False
        if not has_bdist_wheel:
            self.skipTest("setuptools.command.bdist_wheel is not installed")
        setup_path = Path(__file__).resolve().parents[1] / "setup.py"
        spec = importlib.util.spec_from_file_location("banglatok_setup_check", setup_path)
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        with unittest.mock.patch("setuptools.setup"):
            spec.loader.exec_module(mod)

        from setuptools.command.bdist_wheel import bdist_wheel

        wheel_cmd = mod.PlatformWheel.__new__(mod.PlatformWheel)
        with (
            unittest.mock.patch.object(
                bdist_wheel, "get_tag", return_value=("cp313", "cp313t", "linux_x86_64")
            ),
            unittest.mock.patch.object(mod.sys, "implementation", SimpleNamespace(name="cpython")),
            unittest.mock.patch.object(mod.sysconfig, "get_config_var", return_value=1),
        ):
            self.assertFalse(mod._use_limited_api())
            self.assertEqual([e.name for e in mod._ext_modules()], ["banglatok._go"])
            self.assertEqual(wheel_cmd.get_tag(), ("py3", "none", "linux_x86_64"))

        with (
            unittest.mock.patch.object(
                bdist_wheel, "get_tag", return_value=("pp310", "pypy310_pp73", "linux_x86_64")
            ),
            unittest.mock.patch.object(mod.sys, "implementation", SimpleNamespace(name="pypy")),
            unittest.mock.patch.object(mod.sysconfig, "get_config_var", return_value=None),
        ):
            self.assertFalse(mod._use_limited_api())
            self.assertEqual([e.name for e in mod._ext_modules()], ["banglatok._go"])
            self.assertEqual(wheel_cmd.get_tag(), ("py3", "none", "linux_x86_64"))

        with (
            unittest.mock.patch.object(
                bdist_wheel, "get_tag", return_value=("cp312", "cp312", "linux_x86_64")
            ),
            unittest.mock.patch.object(mod.sys, "implementation", SimpleNamespace(name="cpython")),
            unittest.mock.patch.object(mod.sysconfig, "get_config_var", return_value=0),
        ):
            self.assertTrue(mod._use_limited_api())
            self.assertEqual(
                [e.name for e in mod._ext_modules()], ["banglatok._go", "banglatok._fast"]
            )
            self.assertEqual(wheel_cmd.get_tag(), ("cp310", "abi3", "linux_x86_64"))


if __name__ == "__main__":
    unittest.main()
