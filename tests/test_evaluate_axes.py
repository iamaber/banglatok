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
from types import SimpleNamespace
from unittest.mock import patch

import banglatok
from banglatok import DEFAULT_MODEL, Tokenizer

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "evaluate_axes.py"
BASELINE = f"banglatok {DEFAULT_MODEL}"
TEXT = "ab ab ab ab ab ab ab ab ab ab"
HAS_TOKENIZERS = find_spec("tokenizers") is not None


def load_evaluator():
    with patch.object(sys, "path", sys.path.copy()):
        return runpy.run_path(str(SCRIPT))


class EvaluateAxesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.corpus = self.root / "test.jsonl"
        self.corpus.write_text(json.dumps({"bucket": "en", "text": TEXT}) + "\n")
        self.output = self.root / "report.json"
        self.same_basename_model = self.root / f"{DEFAULT_MODEL}.json"
        self.same_basename_model.write_text(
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
                        Tokenizer,
                        "from_pretrained",
                        side_effect=lambda _: Tokenizer(self.same_basename_model),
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
        with patch.dict(sys.modules, tokenizers=None):
            code, markdown, _ = self.cli(
                "--model", str(self.same_basename_model), memory=os.name == "posix"
            )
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
        self.assertEqual(report["candidates"][candidate]["target"], self.same_basename_model.name)
        self.assertEqual(report["candidates"][BASELINE]["target"], DEFAULT_MODEL)
        with Tokenizer(self.same_basename_model) as tok:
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
        other = self.root / "other" / self.same_basename_model.name
        other.parent.mkdir()
        other.write_bytes(self.same_basename_model.read_bytes())
        with patch("time.perf_counter", side_effect=AssertionError("timed duplicate models")):
            code, _, stderr = self.cli(
                "--model", str(self.same_basename_model), "--model", str(other)
            )
        self.assertEqual(code, 2)
        self.assertIn("duplicate candidate result keys", stderr)
        self.assertIn(self.same_basename_model.name, stderr)
        self.assertFalse(self.output.exists())

    @unittest.skipIf(os.name == "nt", "'|' is not allowed in Windows file names")
    def test_json_and_bntok_candidates_with_markdown_unsafe_names(self):
        json_path = self.root / "p|q.json"
        bntok_path = self.root / "p|q.bntok"
        json_path.write_bytes(self.same_basename_model.read_bytes())
        bundled = Path(banglatok.__file__).parent / "pretrained" / f"{DEFAULT_MODEL}.bntok"
        bntok_path.write_bytes(bundled.read_bytes())
        with patch.dict(sys.modules, tokenizers=None):
            _, markdown, _ = self.cli("--model", str(json_path), "--model", str(bntok_path))
        report = json.loads(self.output.read_text())
        for path in (json_path, bntok_path):
            meta = report["candidates"][f"banglatok candidate: {path.name}"]
            self.assertEqual(meta["target"], path.name)
            self.assertIn(f"| banglatok candidate: p\\|q{path.suffix} |", markdown)
        self.assertNotIn("p|q", markdown)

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
        model = json.loads(self.same_basename_model.read_text())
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
        model = json.loads(self.same_basename_model.read_text())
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


class EvaluatorUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = load_evaluator()

    def test_tied_target_scores_expected_rank(self):
        engine = SimpleNamespace(batch=lambda texts: [t.split() for t in texts])
        docs = ["x y", "x y", "z w"]
        case = self.ev["RetrievalCase"](query=" x", target_idx=0)
        metrics = self.ev["_bm25_eval"](engine, docs, [case])
        self.assertEqual(metrics["mrr_at_10"], 0.75)
        self.assertEqual(metrics["recall_at_1"], 0.5)
        self.assertEqual(metrics["recall_at_10"], 1.0)

    def test_query_keeps_mid_document_leading_space(self):
        text = "one two three four five six seven eight nine ten."
        _, (case,) = self.ev["_build_passage_retrieval_cases"]([text])
        self.assertEqual(case.query, " seven eight nine ten")

    def test_display_path_never_absolute(self):
        display = self.ev["_display_path"]
        inside = self.ev["REPO_ROOT"] / "src" / "banglatok" / "m.json"
        self.assertEqual(display(inside), "src/banglatok/m.json")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(display(Path(tmp) / "m.bntok"), "m.bntok")

    def test_bundled_candidates_report_byte_fallback_ids(self):
        engines = self.ev["load_candidates_resilient"](Path("."), [], [], native_only=True)
        self.assertTrue(engines)
        for engine in engines:
            self.assertEqual(engine.byte_fallback_ids, range(4, 260), engine.name)

    def test_skipped_contenders_are_recorded(self):
        skipped: list[dict[str, str]] = []
        with patch.dict(sys.modules, sentencepiece=None, tiktoken=None, transformers=None):
            self.ev["load_candidates_resilient"](
                Path("."), [Path("missing.model")], [], native_only=False, skipped=skipped
            )
        names = {item["name"] for item in skipped}
        self.assertIn("missing.model", names)
        self.assertIn("tiktoken o200k_base", names)
        self.assertIn("Qwen3", names)

    def test_cpu_model_flag_and_skipped_field_in_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "test.jsonl"
            corpus.write_text("\n" + json.dumps({"bucket": "en", "text": TEXT}) + "\n\n")
            output = root / "out.json"
            argv = [
                str(SCRIPT),
                "--test-jsonl",
                str(corpus),
                "--review-limit",
                "0",
                "--output",
                str(output),
                "--native-only",
                "--skip-memory",
                "--repeats",
                "1",
                "--cpu-model",
                "Test CPU X",
            ]
            with (
                patch.dict(os.environ, TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1"),
                patch.dict(sys.modules, tokenizers=None),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys, "argv", argv),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                runpy.run_path(str(SCRIPT), run_name="__main__")
            report = json.loads(output.read_text())
            self.assertEqual(report["cpu_model"], "Test CPU X")
            self.assertEqual(report["skipped"], [])

    def test_load_validation_skips_blank_lines_and_reviews_uses_json_decoder(self):
        cp = runpy.run_path(str(SCRIPT.parent / "compare_popular.py"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl = root / "val.jsonl"
            jsonl.write_text(
                "\n" + json.dumps({"bucket": "en", "text": "hello world"}) + "\n   \n",
                encoding="utf-8",
            )
            self.assertEqual(cp["load_validation"](jsonl), [("en", "hello world")])

            reviews = root / "reviews.json"
            reviews.write_text(
                '[{"Reviews": [{"Review Content": "ami bangla bhalo bashi onek"}]}, {"Reviews": [',
                encoding="utf-8",
            )
            with redirect_stderr(io.StringIO()):
                got = cp["load_reviews"](reviews, 10)
            self.assertEqual(got, [("latin script", "ami bangla bhalo bashi onek")])

    def test_quality_by_bucket_encodes_once(self):
        cp = runpy.run_path(str(SCRIPT.parent / "compare_popular.py"))
        calls = 0

        def batch(texts):
            nonlocal calls
            calls += 1
            return [[1, 2] for _ in texts]

        cand = cp["Candidate"](
            "fake", "fake", 10, lambda _: [1, 2], batch, lambda _: "a b", 0, "test"
        )
        res = cp["quality_by_bucket"](cand, [("en", "a b"), ("bn", "a b")])
        self.assertEqual(calls, 1)
        self.assertEqual(res["all"]["tokens"], 4)
        self.assertEqual(res["en"]["tokens"], 2)
        self.assertEqual(res["bn"]["tokens"], 2)
