import hashlib
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import banglatok

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "run_linux_x86_64.py"
RESULTS = SCRIPT.parent / "results"


class LinuxBenchmarkKitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", sys.path.copy()):
            cls.kit = runpy.run_path(str(SCRIPT))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "report.json"

    def cli(self, *args, output=None, error=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = [str(SCRIPT), *args, "--output", str(output or self.output)]
        with (
            patch.object(sys, "argv", argv),
            patch.dict(os.environ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            if error:
                with self.assertRaises(SystemExit) as ex:
                    self.kit["main"]()
                self.assertEqual(ex.exception.code, 2)
                self.assertIn(error, stderr.getvalue())
                return
            self.kit["main"]()
        self.assertEqual(
            self.output.with_suffix(".md").read_text(encoding="utf-8"),
            stdout.getvalue(),
        )
        return json.loads(self.output.read_text(encoding="utf-8"))

    def test_smoke_uses_installed_models_and_preserves_reports(self):
        def originals():
            return {p.name: p.read_bytes() for p in RESULTS.glob("*.json")}

        before = originals()
        report = self.cli("--smoke")
        self.assertEqual(report["environment"]["banglatok"], banglatok.__version__)
        self.assertTrue(report["native_only"])
        self.assertEqual(report["mode"], "smoke")
        self.assertEqual(report["skipped"], [])
        for model in banglatok.available_models():
            row = report["candidates"][f"banglatok {model}"]
            self.assertGreater(row["speed"]["single_MB_per_second"], 0)
            self.assertEqual(row["quality"]["all"]["round_trip_percent"], 100)
            with banglatok.Tokenizer.from_pretrained(model) as tok:
                count = sum(len(tok.encode(t)) for t in self.kit["SMOKE"])
            self.assertEqual(row["quality"]["all"]["tokens"], count)
        self.cli("--smoke", error="choose a new --output")
        for name in ("multi-axis-evaluation.json", "operations-comparison.json"):
            copy = self.root / name
            copy.write_bytes(before[name])
            self.cli("--smoke", output=copy, error="choose a new --output")
            self.assertEqual(copy.read_bytes(), before[name])
        self.assertEqual(originals(), before)

    def test_jsonl_hashes_original_bytes_and_ordered_normalized_texts(self):
        path = self.root / "sample.jsonl"
        rows = ["   cafe\u0301\t  বাংলা  ", "এখন\n   English", "   ", "এখন English"]
        raw = "\r\n\r\n".join(json.dumps({"text": t}) for t in rows).encode()
        path.write_bytes(raw)
        report = self.cli("--sample-jsonl", str(path), "--native-only", "--mode", "quick")
        manifest = report["corpus"]
        expected = "café বাংলা\nএখন English\nএখন English".encode()
        self.assertEqual(manifest["source_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(manifest["ordered_text_sha256"], hashlib.sha256(expected).hexdigest())
        self.assertEqual(manifest["records"], 3)
        self.assertEqual(manifest["utf8_bytes"], len(expected) - 2)
        self.assertIn(
            manifest["ordered_text_sha256"], self.output.with_suffix(".md").read_text("utf-8")
        )

    def test_unavailable_contenders_are_reported_offline(self):
        path = self.root / "sample.jsonl"
        path.write_text('{"text":"Hello world"}\n', encoding="utf-8")
        with patch.dict(
            sys.modules, tiktoken=None, transformers=None, sentencepiece=None, bnlp=None
        ):
            result = self.cli("--sample-jsonl", str(path))
        skipped = {item["name"]: item["reason"] for item in result["skipped"]}
        for name in ("tiktoken o200k_base", "Qwen3", "BNLP SentencePiece", "bnlp_toolkit"):
            self.assertTrue(skipped[name])
        self.assertIn(f"banglatok {banglatok.DEFAULT_MODEL}", result["candidates"])
        self.assertIn("Skipped contenders", self.output.with_suffix(".md").read_text("utf-8"))

    def test_rejects_wrong_prefix_and_empty_sample_before_timing(self):
        path = self.root / "bad.json"
        path.write_bytes(b"\n")
        self.cli("--reviews", str(path), error="prefix SHA-256")
        self.cli("--sample-jsonl", str(path), error="no non-empty sample texts")
        self.assertFalse(self.output.exists())

    def test_changed_sample_is_rejected_even_when_source_hash_matches(self):
        path = self.root / "reviews.json"
        raw = b'[{"Reviews":[{"Review Content":"a complete review here"}]}, {"Reviews":['
        path.write_bytes(raw)
        with patch.dict(
            self.kit["sample"].__globals__, PREFIX_SHA256=hashlib.sha256(raw).hexdigest()
        ):
            self.cli("--reviews", str(path), "--native-only", error="ordered sample SHA-256")
        self.assertFalse(self.output.exists())

    def test_linux_filename_and_cpu_metadata(self):
        info = "model name : Intel(R) Xeon / Gold @ 2.0GHz\nphysical id : 0\ncore id : "
        cpuinfo = "\n\n".join(info + core for core in ("0", "0", "1", "1"))
        with (
            patch("platform.system", return_value="Linux"),
            patch("platform.machine", return_value="x86_64"),
            patch.dict(
                self.kit["environment"].__globals__,
                read_text=lambda path: cpuinfo if path.name == "cpuinfo" else "",
            ),
        ):
            env = self.kit["environment"]()
        self.assertEqual(env["physical_cpus"], 2)
        self.assertEqual(self.kit["filename"](env), "linux-x86_64-intel-r-xeon-gold-2-0ghz.json")

    def test_nested_cgroup_quota_and_unlimited(self):
        quota = self.kit["cpu_quota"]
        (self.root / "cpu.max").write_text("max 100000")
        self.assertIsNone(quota("0::/", self.root))
        parent = self.root / "user.slice"
        child = parent / "session.scope"
        child.mkdir(parents=True)
        (parent / "cpu.max").write_text("150000 100000")
        (child / "cpu.max").write_text("400000 100000")
        self.assertEqual(quota("0::/user.slice/session.scope", self.root), 1.5)
        cpu = self.root / "cpu,cpuacct" / "job"
        cpu.mkdir(parents=True)
        (cpu / "cpu.cfs_quota_us").write_text("50000")
        (cpu / "cpu.cfs_period_us").write_text("100000")
        self.assertEqual(quota("3:cpu,cpuacct:/job", self.root), 0.5)
