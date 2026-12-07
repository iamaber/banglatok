"""Check the evaluator's exit code and the reports it leaves behind."""

import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import banglatok
from banglatok import DEFAULT_MODEL, Tokenizer

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "evaluate_axes.py"
BASELINE = f"banglatok {DEFAULT_MODEL}"
TEXT = "ab ab ab ab ab ab ab ab ab ab"
HAS_TOKENIZERS = find_spec("tokenizers") is not None


class EvaluateAxesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.corpus = self.root / "test.jsonl"
        self.corpus.write_text(json.dumps({"bucket": "en", "text": TEXT}) + "\n")
        self.output = self.root / "report.json"
        self.model = self.root / f"{DEFAULT_MODEL}.json"
        self.model.write_text(
            json.dumps(
                {
                    "version": 1,
                    "algorithm": "bpe",
                    "normalization": "nfc-whitespace-v1",
                    "pieces": [{"text": s, "score": 0} for s in ["a", "b", "ab"]],
                    "merges": [{"left": 0, "right": 1, "result": 2}],
                }
            )
        )

    def cli(self, *args, memory=False):
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = [
            str(SCRIPT),
            "--test-jsonl",
            str(self.corpus),
            "--review-limit",
            "0",
            "--output",
            str(self.output),
            "--batch-size",
            "2",
            "--native-only",
            "--repeats",
            "1",
            *args,
        ]
        with ExitStack() as stack:
            if not memory:
                argv.append("--skip-memory")
                stack.enter_context(
                    patch.object(
                        Tokenizer, "from_pretrained", side_effect=lambda _: Tokenizer(self.model)
                    )
                )
            stack.enter_context(
                patch.dict(os.environ, TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1")
            )
            stack.enter_context(patch.object(sys, "path", sys.path.copy()))
            stack.enter_context(patch.object(sys, "argv", argv))
            with (
                redirect_stdout(stdout),
                redirect_stderr(stderr),
                self.assertRaises(SystemExit) as exit_,
            ):
                runpy.run_path(str(SCRIPT), run_name="__main__")
        return exit_.exception.code, stdout.getvalue(), stderr.getvalue()

    def test_same_basename_and_unavailable_parity(self):
        # Use a real bundled model and a different candidate with the same basename.
        with patch.dict(sys.modules, tokenizers=None):
            code, markdown, _ = self.cli("--model", str(self.model), memory=os.name == "posix")
        self.assertNotEqual(code, 0)
        report = json.loads(self.output.read_text())
        (candidate,) = [k for k, v in report["candidates"].items() if v["kind"] == "banglatok_path"]
        keys = {f"banglatok {name}" for name in banglatok.available_models()} | {candidate}
        for axis in ["candidates", "speed", "compression", "retrieval", "hf_parity"]:
            self.assertEqual(set(report[axis]), keys, axis)
        if os.name == "posix":
            self.assertEqual(set(report["memory"]), keys)
            self.assertNotEqual(
                report["candidates"][BASELINE]["vocab_size"],
                report["candidates"][candidate]["vocab_size"],
            )
        self.assertEqual(report["candidates"][candidate]["target"], str(self.model.resolve()))
        self.assertEqual(report["candidates"][BASELINE]["target"], DEFAULT_MODEL)
        with Tokenizer(self.model) as tok:
            self.assertEqual(
                report["compression"][candidate]["en"]["tokens"], len(tok.encode(TEXT))
            )
        self.assertIn("short_batch2_MB_per_s", report["speed"][candidate])
        self.assertIn("Short batch-2", markdown)
        self.assertEqual(report["hf_parity_status"], "not_checked")
        for p in report["hf_parity"].values():
            self.assertEqual((p["status"], p["checked"], p["mismatches"]), ("not_checked", 0, None))
        self.assertIn("parity gate: not checked", markdown)
        self.assertIn("tokenizers unavailable", markdown)
        self.assertEqual(report["external_contenders"], [])
        self.assertEqual(report["external_wins"], [])
        self.assertIn("No external tokenizers were compared", markdown)
        self.assertNotIn("No external tokenizer beat", markdown)

    def test_duplicate_result_keys_are_rejected_before_timing(self):
        other = self.root / "other" / self.model.name
        other.parent.mkdir()
        other.write_bytes(self.model.read_bytes())
        with patch("time.perf_counter", side_effect=AssertionError("timed duplicate models")):
            code, _, stderr = self.cli("--model", str(self.model), "--model", str(other))
        self.assertEqual(code, 2)
        self.assertIn("duplicate candidate result keys", stderr)
        self.assertIn(self.model.stem, stderr)
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(HAS_TOKENIZERS, "requires tokenizers")
    def test_native_only_passes_without_external_contenders(self):
        code, markdown, _ = self.cli()
        self.assertEqual(code, 0, markdown)
        report = json.loads(self.output.read_text())
        self.assertEqual(report["hf_parity_status"], "passed")
        self.assertEqual(report["hf_parity"][BASELINE]["mismatches"], 0)
        self.assertIn("No external tokenizers were compared", markdown)

    @unittest.skipUnless(HAS_TOKENIZERS, "requires tokenizers")
    def test_unexportable_model_fails_without_counting_unchecked_samples(self):
        path = self.root / "unigram.json"
        model = json.loads(self.model.read_text())
        model["algorithm"] = "unigram"
        del model["merges"]
        path.write_text(json.dumps(model))
        code, markdown, _ = self.cli("--model", str(path))
        self.assertNotEqual(code, 0)
        report = json.loads(self.output.read_text())
        self.assertEqual(report["hf_parity_status"], "failed")
        self.assertEqual(report["hf_parity"][BASELINE]["status"], "passed")
        (p,) = [
            report["hf_parity"][k]
            for k, v in report["candidates"].items()
            if v["kind"] == "banglatok_path"
        ]
        self.assertEqual(
            (p["status"], p["exportable"], p["checked"], p["mismatches"]),
            ("failed", False, 0, None),
        )
        self.assertIn(p["error"], markdown)

    @unittest.skipUnless(HAS_TOKENIZERS, "requires tokenizers")
    def test_mismatched_export_fails_with_an_example(self):
        model = json.loads(self.model.read_text())
        model["merges"] = []
        model["pieces"].pop()
        other = self.root / "unmerged.json"
        other.write_text(json.dumps(model))
        with (
            Tokenizer(other) as alternate,
            patch.object(Tokenizer, "save_huggingface", alternate.save_huggingface),
        ):
            code, markdown, _ = self.cli()
        self.assertNotEqual(code, 0)
        report = json.loads(self.output.read_text())
        self.assertEqual(report["hf_parity_status"], "failed")
        p = report["hf_parity"][BASELINE]
        self.assertTrue(p["exportable"])
        self.assertGreater(p["mismatches"], 0)
        self.assertEqual(p["first_mismatch"]["text_preview"], TEXT)
        self.assertIn(TEXT, markdown)
