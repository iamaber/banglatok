import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).parent.resolve()


def _use_limited_api() -> bool:
    return (
        sys.implementation.name == "cpython"
        and sys.version_info >= (3, 10)
        and not bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    )


def _ext_modules() -> list[Extension]:
    modules = [Extension("banglatok._go", sources=[])]
    if _use_limited_api():
        modules.append(
            Extension(
                "banglatok._fast",
                sources=["src/banglatok/_fast.c"],
                define_macros=[("Py_LIMITED_API", "0x030A0000")],
                py_limited_api=True,
            )
        )
    return modules


class GoBuildExt(build_ext):
    def get_ext_filename(self, fullname: str) -> str:
        if fullname in ("banglatok._go", "_go"):
            suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
            return os.path.join(*fullname.split(".")) + suffix
        if fullname in ("banglatok._fast", "_fast") and sys.platform != "win32":
            # Python 3.15 names this .abi3-<platform>.so, which older versions cannot import.
            return os.path.join(*fullname.split(".")) + ".abi3.so"
        return super().get_ext_filename(fullname)

    def build_extension(self, ext: Extension) -> None:
        if ext.name != "banglatok._go":
            super().build_extension(ext)
            return
        go = os.environ.get("BNTOK_GO") or shutil.which("go")
        if not go:
            raise RuntimeError(
                "Building from source requires Go 1.24.9+; set BNTOK_GO or install Go."
            )
        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                go,
                "build",
                "-trimpath",
                "-pgo=auto",
                "-buildmode=c-shared",
                "-ldflags=-s -w",
                "-o",
                str(output),
                "./cmd/bntok-shared",
            ],
            cwd=ROOT,
            env={**os.environ, "CGO_ENABLED": "1"},
            check=True,
        )
        output.with_suffix(".h").unlink(missing_ok=True)


class PlatformWheel(bdist_wheel):
    def get_tag(self) -> tuple[str, str, str]:
        _, _, platform = super().get_tag()
        if _use_limited_api():
            return "cp310", "abi3", platform
        return "py3", "none", platform


setup(
    ext_modules=_ext_modules(),
    cmdclass={"build_ext": GoBuildExt, "bdist_wheel": PlatformWheel},
)
