import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import unittest.mock
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, cast

from banglatok import (
    BOS_ID,
    DEFAULT_MODEL,
    EOS_ID,
    PAD_ID,
    Tokenizer,
    available_models,
    normalize,
)
from banglatok import __main__ as cli
from banglatok.__main__ import main

STRESS = [
    "আমি বাংলায় গান গাই।",
    "ami banglay gaan gai!",
    "meetingটা ১০টায়, don't be late 🙂",
    "cafe\u0301 ＡＢＣ ①",
    "বাংলা\u200dভাষা বাংলা\u200cভাষা",
    "👩🏽‍💻 🫠 🚀",
    "<unk> <s> </s> <pad> ▁ <0x20>",
    "a\x00b",
    "  বাংলা\tEnglish\nBanglish  ",
    "",
    "中文 العربية हिन्दी",
    "কো ক\u09c7\u09be ড়া",
    "বাংলা" * 400,
]


class PretrainedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = {name: Tokenizer.from_pretrained(name) for name in available_models()}

    @classmethod
    def tearDownClass(cls) -> None:
        for tokenizer in cls.models.values():
            tokenizer.close()

    def test_bundled_models(self) -> None:
        self.assertEqual(available_models(), ["bn-bpe-28k", "bn-bpe-58k"])
        self.assertEqual(Tokenizer.from_pretrained().vocab_size, 57925)
        self.assertEqual(DEFAULT_MODEL, "bn-bpe-58k")
        self.assertEqual(self.models["bn-bpe-28k"].vocab_size, 27760)
        with self.assertRaisesRegex(ValueError, "unknown model 'missing'.*bn-bpe-58k"):
            Tokenizer.from_pretrained("missing")

    def test_lossless_without_unknowns(self) -> None:
        for name, tok in self.models.items():
            batch = tok.encode_batch(STRESS)
            for text, ids in zip(STRESS, batch, strict=True):
                with self.subTest(model=name, text=text[:20]):
                    self.assertEqual(ids, tok.encode(text))
                    self.assertEqual(tok.count_tokens(text), len(ids))
                    self.assertEqual(tok.decode(ids), normalize(text))
                    self.assertTrue(all(i > EOS_ID for i in ids))

    def test_output_buffer_growth_across_threads(self) -> None:
        tok = self.models["bn-bpe-28k"]
        texts = ["\U00010000" * n for n in (1, 300, 3000, 10)]
        expected = tok.encode_batch(texts)
        self.assertGreater(len(expected[2]), 4096)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in range(5):
                self.assertEqual(list(pool.map(tok.encode, texts)), expected)

    def test_concurrent_vocabulary_initialization(self) -> None:
        expected_tokens = self.models["bn-bpe-28k"].tokenize("আমি বাংলায় গান গাই।")
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            space_id = tok.token_to_id(" ")
            self.assertIsNotNone(space_id)
            assert space_id is not None

            def worker(_: int) -> tuple[list[str], int | None, str]:
                return (
                    tok.tokenize("আমি বাংলায় গান গাই।"),
                    tok.token_to_id("আমি"),
                    tok.id_to_token(space_id),
                )

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(worker, range(32)))
            for pieces, ami_id, space in results:
                self.assertEqual(pieces, expected_tokens)
                self.assertIsNotNone(ami_id)
                self.assertEqual(space, " ")

    def test_token_strings_and_vocabulary(self) -> None:
        tok = self.models[DEFAULT_MODEL]
        vocab = tok.get_vocab()
        self.assertEqual(len(vocab), tok.vocab_size)
        self.assertEqual(sorted(vocab.values()), list(range(tok.vocab_size)))
        for token, token_id in vocab.items():
            self.assertEqual(tok.id_to_token(token_id), token)
            self.assertEqual(tok.token_to_id(token), token_id)
        text = "আমি বাংলায় গান গাই। ami banglay gaan gai"
        self.assertEqual("".join(tok.tokenize(text)).removeprefix(" "), text)
        self.assertEqual(tok.tokenize("\U00010000"), [" ", "<0xF0>", "<0x90>", "<0x80>", "<0x80>"])
        self.assertEqual(tok.id_to_token(PAD_ID), "<pad>")
        space_id = tok.token_to_id(" ")
        self.assertIsNotNone(space_id)
        assert space_id is not None
        self.assertEqual(tok.id_to_token(space_id), " ")
        self.assertIsNone(tok.token_to_id("no such token here"))
        with self.assertRaises(ValueError):
            tok.id_to_token(tok.vocab_size)
        with self.assertRaises(TypeError):
            tok.id_to_token(True)

    def test_encoder_inputs(self) -> None:
        tok = self.models[DEFAULT_MODEL]
        texts = ["আমি ভালো আছি, তুমি কেমন আছো?", "hi"]
        ids = tok.encode_batch(texts)
        batch = tok(texts, max_length=5, padding=True)
        self.assertEqual(batch["input_ids"][0], [BOS_ID, *ids[0][:3], EOS_ID])
        width = len(batch["input_ids"][0])
        self.assertEqual(
            batch["input_ids"][1], [BOS_ID, *ids[1], EOS_ID] + [PAD_ID] * (width - len(ids[1]) - 2)
        )
        self.assertEqual(
            batch["attention_mask"][1], [1] * (len(ids[1]) + 2) + [0] * (width - len(ids[1]) - 2)
        )
        fixed = tok(texts, max_length=12, padding="max_length")
        self.assertEqual({len(row) for row in fixed["input_ids"]}, {12})
        single = tok("hi", add_special_tokens=False)
        self.assertEqual(single, {"input_ids": ids[1], "attention_mask": [1] * len(ids[1])})
        self.assertEqual(tok.decode(batch["input_ids"][1], skip_special_tokens=True), "hi")
        self.assertEqual(tok.decode_batch(fixed["input_ids"], skip_special_tokens=True)[1], "hi")
        with self.assertRaises(ValueError):
            tok.decode(batch["input_ids"][1])
        with self.assertRaises(ValueError):
            tok(texts, padding="max_length")
        with self.assertRaises(ValueError):
            tok(texts, max_length=1)
        with self.assertRaises(ValueError):
            tok(texts, padding=cast(Any, "sideways"))


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "tokenizers is not installed")
class HuggingFaceExportTests(unittest.TestCase):
    def test_exported_tokenizer_matches_native_ids(self) -> None:
        from tokenizers import Tokenizer as HFTokenizer

        texts = [
            *STRESS,
            " a\u00a0\u2003b\u3000c\n",
            "x\u2028y\u2029z",
            "ami 🙂 বাংলা",
            "\U00020041\u0301",
            "\U000209c7\u09be",
            "ভাল" + "\u09be" * 31,
            "ক" + "\u09cd" * 30 + "\u09bc",
            "a\u0b57\u0308",
            "e\u09d7\u0329\u0302",
        ]
        for name in available_models():
            with (
                self.subTest(model=name),
                Tokenizer.from_pretrained(name) as tok,
                tempfile.TemporaryDirectory() as directory,
            ):
                tok.save_huggingface(directory)
                hf = HFTokenizer.from_file(str(Path(directory) / "tokenizer.json"))
                hf.encode_special_tokens = True
                self.assertEqual(hf.get_vocab_size(), tok.vocab_size)
                for text in texts:
                    ids = tok.encode(text)
                    self.assertEqual(hf.encode(text, add_special_tokens=False).ids, ids)
                    self.assertEqual(hf.decode(ids), normalize(text))
                    self.assertEqual(hf.encode(text).ids, tok(text)["input_ids"])
                    norm = normalize(text)
                    hf_enc = hf.encode(norm, add_special_tokens=True)
                    our_enc = tok(text, return_offsets_mapping=True)
                    self.assertEqual(our_enc["offset_mapping"], hf_enc.offsets)
                hf_pair = hf.encode("আমি বাংলা বলি", "ami bangla boli")
                our_pair = tok("আমি বাংলা বলি", "ami bangla boli", return_offsets_mapping=True)
                self.assertEqual(our_pair["input_ids"], hf_pair.ids)
                self.assertEqual(our_pair["offset_mapping"], hf_pair.offsets)

    def test_pair_truncation_matches_longest_first(self) -> None:
        from tokenizers import Tokenizer as HFTokenizer

        with Tokenizer.from_pretrained() as tok, tempfile.TemporaryDirectory() as directory:
            tok.save_huggingface(directory)
            hf = HFTokenizer.from_file(str(Path(directory) / "tokenizer.json"))
            texts = [" ".join("abcdef"[:n]) for n in range(7)]
            pairs = [(a, b) for a in texts for b in texts]
            for max_length in range(5, 17):
                hf.enable_truncation(max_length=max_length, strategy="longest_first")
                want = [encoding.ids for encoding in hf.encode_batch(pairs)]
                got = tok([a for a, _ in pairs], [b for _, b in pairs], max_length=max_length)
                self.assertEqual(got["input_ids"], want, max_length)

    def test_unigram_export_is_rejected(self) -> None:
        demo = files("banglatok").joinpath("data/demo-unigram.json")
        with as_file(demo) as path, Tokenizer(path) as tok, tempfile.TemporaryDirectory() as out:
            with self.assertRaisesRegex(ValueError, "BPE models only"):
                tok.save_huggingface(out)


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *argv: str) -> str:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(list(argv)), 0)
        return output.getvalue()

    def test_outputs(self) -> None:
        with Tokenizer.from_pretrained() as tok:
            ids = tok.encode("আমি বাংলা বলি")
        self.assertEqual(self.run_cli("--count", "আমি", "বাংলা", "বলি"), f"{len(ids)}\n")
        self.assertEqual(self.run_cli("--ids", "আমি বাংলা বলি"), " ".join(map(str, ids)) + "\n")
        self.assertEqual(
            self.run_cli("--decode", " ".join(map(str, ids))),
            "আমি বাংলা বলি\n",
        )
        self.assertEqual(
            self.run_cli(
                "--decode",
                "--skip-special-tokens",
                f"{BOS_ID} {' '.join(map(str, ids))} {EOS_ID}",
            ),
            "আমি বাংলা বলি\n",
        )
        record = json.loads(self.run_cli("--json", "-m", "bn-bpe-28k", "ami"))
        self.assertEqual("".join(record["tokens"]).removeprefix(" "), "ami")
        self.assertEqual(self.run_cli("--list-models"), "bn-bpe-28k\nbn-bpe-58k\n")
        lines = ["আমি বাংলা বলি", "ami bangla boli"]
        stdin_text = "\n".join(lines) + "\n"
        out = io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            unittest.mock.patch("sys.stdin", io.StringIO(stdin_text)),
        ):
            self.assertEqual(main(["--count"]), 0)
        self.assertEqual(out.getvalue(), "".join(self.run_cli("--count", line) for line in lines))
        for invalid_id in ("notanint", "-1", str(BOS_ID)):
            with self.subTest(invalid_id=invalid_id):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertEqual(main(["--decode", invalid_id]), 2)
                self.assertIn("banglatok: cannot decode:", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--skip-special-tokens", "আমি"])

    def test_compare_bundled_models(self) -> None:
        for text in ("আমি বাংলা বলি", "", "a\nবাংলা🙂", "compare", "-option", "a\0b"):
            with self.subTest(text=text):
                output = self.run_cli("compare", "--no-tiktoken", "--", text)
                lines = output.splitlines()
                self.assertEqual(lines[0], "Tokenizer\tTokens\tPieces")
                self.assertEqual(len(lines), 3)
                for row, model in zip(lines[1:], ("bn-bpe-58k", "bn-bpe-28k"), strict=True):
                    name, count, pieces = row.split("\t")
                    with Tokenizer.from_pretrained(model) as tokenizer:
                        expected = tokenizer.tokenize(text)
                    self.assertEqual(name, f"banglatok {model}")
                    self.assertEqual(int(count), len(expected))
                    self.assertEqual(json.loads(pieces), expected)
        with Tokenizer.from_pretrained() as tokenizer:
            expected = " | ".join(tokenizer.tokenize("compare")) + "\n"
        self.assertEqual(self.run_cli("--", "compare"), expected)

    def test_compare_optional_tokenizers(self) -> None:
        encoding = types.SimpleNamespace(
            encode_ordinary=lambda text: [1, 2],
            decode_single_token_bytes={1: b"hi", 2: b"\xf0"}.__getitem__,
        )
        get_encoding = unittest.mock.Mock(side_effect=[encoding, ValueError("unavailable")])
        hf = types.SimpleNamespace(
            encode=unittest.mock.Mock(return_value=[4]),
            convert_ids_to_tokens=unittest.mock.Mock(return_value=["[piece]"]),
        )
        from_pretrained = unittest.mock.Mock(side_effect=[hf, OSError("offline")])
        modules = {
            "tiktoken": types.SimpleNamespace(get_encoding=get_encoding),
            "transformers": types.SimpleNamespace(
                AutoTokenizer=types.SimpleNamespace(from_pretrained=from_pretrained)
            ),
        }
        err = io.StringIO()
        with unittest.mock.patch.dict(sys.modules, modules), contextlib.redirect_stderr(err):
            out = self.run_cli("compare", "--hf-model", "test", "--hf-model", "bad", "hi")
        lines = out.splitlines()
        self.assertEqual(len(lines), 5)
        self.assertEqual(lines[3].split("\t")[:2], ["tiktoken o200k_base", "2"])
        self.assertEqual(json.loads(lines[3].split("\t")[2]), ["hi", r"\xf0"])
        self.assertEqual(lines[4].split("\t")[:2], ["transformers test", "1"])
        self.assertEqual(json.loads(lines[4].split("\t")[2]), ["[piece]"])
        self.assertIn("skipped tiktoken cl100k_base", err.getvalue())
        self.assertIn("skipped transformers bad", err.getvalue())
        hf.encode.assert_called_once_with("hi", add_special_tokens=False)
        from_pretrained.assert_any_call("test", trust_remote_code=False)

    def test_compare_missing_optional_tokenizers_and_help(self) -> None:
        with (
            unittest.mock.patch.dict(sys.modules, {"tiktoken": None, "transformers": None}),
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            output = self.run_cli("compare", "--hf-model", "test", "বাংলা")
        self.assertEqual(len(output.splitlines()), 3)
        self.assertIn("transformers not installed", err.getvalue())
        for argv, code in ((["compare", "--help"], 0), (["compare"], 2)):
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as exc,
            ):
                main(argv)
            self.assertEqual(exc.exception.code, code)

    def test_failures_print_one_line(self) -> None:
        for argv, stdin, message in (
            (["-m", "bn-bpe-59k", "ami"], b"", b"cannot load model 'bn-bpe-59k'"),
            (["--ids"], b"\xff\n", b"utf-8"),
        ):
            with self.subTest(argv=argv):
                result = subprocess.run(
                    [sys.executable, "-m", "banglatok", *argv], input=stdin, capture_output=True
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertEqual(result.stderr.count(b"\n"), 1)

    @unittest.skipIf(os.name == "nt", "Windows reports closed pipes differently")
    def test_closed_pipe_is_silent(self) -> None:
        for option in ("--list-models", "--help", "--ids"):
            with self.subTest(option=option):
                read_end, write_end = os.pipe()
                os.close(read_end)
                try:
                    result = subprocess.run(
                        [sys.executable, "-m", "banglatok", option],
                        input=b"ami\n",
                        stdout=write_end,
                        stderr=subprocess.PIPE,
                    )
                finally:
                    os.close(write_end)
                self.assertEqual((result.returncode, result.stderr), (1, b""))

    def test_stdin_answers_each_line_before_eof(self) -> None:
        lines = ["আমি বাংলা বলি", "ami bangla boli"]
        with subprocess.Popen(
            [sys.executable, "-m", "banglatok", "--count"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc:
            assert proc.stdin is not None and proc.stdout is not None
            timer = threading.Timer(60, proc.kill)
            timer.start()
            try:
                for line in lines:
                    proc.stdin.write((line + "\r\n").encode("utf-8"))
                    proc.stdin.flush()
                    count = proc.stdout.readline().decode("utf-8").replace("\r\n", "\n")
                    self.assertEqual(count, self.run_cli("--count", line))
                proc.stdin.close()
                self.assertEqual(proc.wait(), 0)
            finally:
                timer.cancel()

    def test_stdin_cr_lines_and_partial_decode_error(self) -> None:
        cr_res = subprocess.run(
            [sys.executable, "-m", "banglatok", "--ids"],
            input="ami\rvalo\r",
            encoding="utf-8",
            capture_output=True,
            check=True,
        )
        with Tokenizer.from_pretrained() as tok:
            want_ids = (
                f"{' '.join(map(str, tok.encode('ami')))}\n"
                f"{' '.join(map(str, tok.encode('valo')))}\n"
            )
            ami_id = tok.encode("ami")[0]
        self.assertEqual(cr_res.stdout, want_ids)
        for bad_line in ("notanint", "0"):
            with self.subTest(bad_line=bad_line):
                dec = subprocess.run(
                    [sys.executable, "-m", "banglatok", "--decode"],
                    input=f"{ami_id}\n{bad_line}\n",
                    encoding="utf-8",
                    capture_output=True,
                )
                self.assertEqual(dec.returncode, 2)
                self.assertEqual(dec.stdout, "ami\n")
                self.assertIn("banglatok: cannot decode:", dec.stderr)

    def test_stdin_line_splitting_across_reads(self) -> None:
        payload = "আমি\r\nvalo\rachi\n\r\r\nlast".encode() + b"\r\n\rx\r"
        want = [line.decode() for line in payload.splitlines()]

        def split(stdin: object) -> list[str]:
            with unittest.mock.patch("sys.stdin", stdin):
                return [line for chunk in cli._stdin_lines_by_read() for line in chunk]

        for size in (1, 2, 3, 5, 7, len(payload)):
            with self.subTest(size=size):
                stream = io.BytesIO(payload)
                buffer = types.SimpleNamespace(read1=lambda _, s=stream, n=size: s.read(n))
                self.assertEqual(split(types.SimpleNamespace(buffer=buffer)), want)
        self.assertEqual(split(io.StringIO(payload.decode())), want)

    def test_stdin_scans_a_long_line_once(self) -> None:
        searched = []

        class Counted(bytearray):
            def rfind(self, sub: Any, start: Any = 0, end: Any = None) -> int:
                searched.append(end - start)
                return super().rfind(sub, start, end)

        stream = io.BytesIO(b"a" * 100_000 + b"\r\nb\r")
        buffer = types.SimpleNamespace(read1=lambda _: stream.read(64))
        with (
            unittest.mock.patch("sys.stdin", types.SimpleNamespace(buffer=buffer)),
            unittest.mock.patch.object(cli, "bytearray", Counted, create=True),
        ):
            lines = [line for chunk in cli._stdin_lines_by_read() for line in chunk]
        self.assertEqual(lines, ["a" * 100_000, "b"])
        # Two searches, for "\n" and "\r", over each byte; rescanning would be about 160M.
        self.assertLess(sum(searched), 3 * 100_000)

    def test_cli_defers_version_import(self) -> None:
        script = (
            "import contextlib, io, sys\n"
            "from banglatok.__main__ import main\n"
            "out = io.StringIO()\n"
            "with contextlib.redirect_stdout(out):\n"
            "    rc = main(['--count', 'ami'])\n"
            "assert rc == 0\n"
            "assert 'importlib.metadata' not in sys.modules, 'version loaded eagerly'\n"
            "print('OK')\n"
        )
        res = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.stdout.strip(), "OK")
        ver = subprocess.run(
            [sys.executable, "-m", "banglatok", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertRegex(ver.stdout.strip(), r"^banglatok \d+\.\d+\.\d+")


if __name__ == "__main__":
    unittest.main()
