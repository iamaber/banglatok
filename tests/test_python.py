"""Integration tests exercise the actual installed Go library, without mocks."""

import gc
import importlib.util
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import unittest
import weakref
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, cast

from banglatok import BOS_ID, EOS_ID, PAD_ID, Tokenizer, _native, normalize


@contextmanager
def environment(name: str, value: str) -> Iterator[None]:
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            del os.environ[name]
        else:
            os.environ[name] = previous


def reference_call(
    tok: Tokenizer, texts: list[str], special: bool, max_length: int | None, padding: object
) -> dict[str, list[list[int]]]:
    """The original list implementation of Tokenizer.__call__ for one batch."""
    batch = [tok.encode(text) for text in texts]
    reserve = 2 if special else 0
    if max_length is not None:
        batch = [ids[: max_length - reserve] for ids in batch]
    if special:
        batch = [[BOS_ID, *ids, EOS_ID] for ids in batch]
    width = 0
    if padding == "max_length":
        width = max_length or 0
    elif padding:
        width = max(map(len, batch), default=0)
    return {
        "input_ids": [ids + [PAD_ID] * (width - len(ids)) for ids in batch],
        "attention_mask": [[1] * len(ids) + [0] * (width - len(ids)) for ids in batch],
    }


def _use_in_forked_child(tok: Tokenizer) -> None:
    attempts = [
        lambda: tok.encode("ami"),
        lambda: tok.encode(cast(Any, None)),
        lambda: tok.count_tokens("ami"),
        lambda: tok.encode_batch(["ami"]),
        lambda: tok(["ami"], padding=True),
        lambda: Tokenizer.from_pretrained(),
    ]
    for attempt in attempts:
        try:
            attempt()
        except RuntimeError as error:
            if "forkserver" not in str(error):
                os._exit(2)
        else:
            os._exit(1)
    os._exit(0)


MIXED = ["", "a", "আমি ভালো আছি।", "ami valo asi 🙂", "a\0b", "বাংলা " * 400] * 40


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "model.json"
        cls.path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "algorithm": "unigram",
                    "normalization": "nfc-whitespace-v1",
                    "pieces": [{"text": "আমি", "score": -1}, {"text": "hello", "score": -2}],
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.directory.cleanup()

    def test_bundled_demo_round_trip(self) -> None:
        demo = files("banglatok").joinpath("data/demo-unigram.json")
        self.assertTrue(demo.is_file(), "installed package is missing the offline demo model")
        texts = ["  আমি বাংলা বলি। ", "ami bangla boli", "I speak Bangla", "meetingটা 🙂"]
        with as_file(demo) as path, Tokenizer(path) as tokenizer:
            batch = tokenizer.encode_batch(texts)
            self.assertEqual(
                [tokenizer.decode(ids) for ids in batch],
                ["আমি বাংলা বলি।", "ami bangla boli", "I speak Bangla", "meetingটা 🙂"],
            )

    def test_round_trip_and_batch(self) -> None:
        texts = [
            "",
            " আমি\tভালো আছি। ",
            "ami aaj valo asi",
            "meetingটা 🙂",
            "ক্\u200dষ ক্\u200cষ",
            "e\u0301",
            "<unk> ▁ <0x20>",
            "a\0b",
        ]
        with Tokenizer(self.path) as tok:
            self.assertEqual(tok.vocab_size, 262)
            batch = tok.encode_batch(texts)
            self.assertEqual(batch, [tok.encode(text) for text in texts])
            self.assertEqual([tok.decode(ids) for ids in batch], [normalize(s) for s in texts])
            self.assertEqual(tok.encode_batch([]), [])
            self.assertEqual(tok.decode([]), "")

    def test_normalization_contract(self) -> None:
        self.assertEqual(normalize("  e\u0301\tHello\n"), "é Hello")

    def test_text_validation_order(self) -> None:
        with Tokenizer(self.path) as tok:
            with self.assertRaises(UnicodeEncodeError):
                tok.encode_batch(cast(Any, ["\ud800", None]))
            with self.assertRaises(TypeError):
                tok.encode_batch(cast(Any, [None, "\ud800"]))
            with self.assertRaises(TypeError):
                tok.encode(cast(Any, 123))
        with self.assertRaises(UnicodeEncodeError):
            normalize("\ud800")

    def test_close_and_errors(self) -> None:
        tok = Tokenizer(self.path)
        with self.assertRaises(ValueError):
            tok.decode([0])
        with self.assertRaises(ValueError):
            tok.decode([259])  # Invalid standalone UTF-8 byte.
        with self.assertRaises(TypeError):
            tok.decode([True])
        with self.assertRaises(TypeError):
            tok.encode_batch("not a batch")
        with self.assertRaises(UnicodeEncodeError):
            tok.encode("\ud800")
        tok.close()
        tok.close()
        self.assertTrue(tok.closed)
        with self.assertRaises(RuntimeError):
            tok.encode("closed")
        with self.assertRaises(ValueError):
            Tokenizer(self.path.parent / "missing.json")

    def test_concurrent_encoding(self) -> None:
        with Tokenizer(self.path) as tok:
            text = "আমি hello ami valo 🙂"
            expected = tok.encode(text)
            with ThreadPoolExecutor(max_workers=8) as pool:
                self.assertEqual(list(pool.map(tok.encode, [text] * 200)), [expected] * 200)

    def test_num_threads(self) -> None:
        texts = [("আমি hello 🙂 a\0b " * (i % 50)) for i in range(2000)]
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            expected = [tok.encode(text) for text in texts]
            for threads in (None, 1, 2, 3, 10, 5000):
                self.assertEqual(tok.encode_batch(texts, num_threads=threads), expected)
            with environment("BANGLATOK_NUM_THREADS", "3"):
                self.assertEqual(tok.encode_batch(texts), expected)
            for bad in (0, -1, 1.0, True, "2"):
                with self.assertRaisesRegex(ValueError, "num_threads"):
                    tok.encode_batch(texts, num_threads=cast(Any, bad))
            for setting in ("0", "x", "-2"):
                with environment("BANGLATOK_NUM_THREADS", setting):
                    with self.assertRaisesRegex(ValueError, "BANGLATOK_NUM_THREADS"):
                        tok.encode_batch(texts)
            with environment("BANGLATOK_NUM_THREADS", " "):
                self.assertEqual(tok.encode_batch(texts[:3]), expected[:3])

    def test_call_matches_reference(self) -> None:
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            for texts in (MIXED, [], [""], MIXED[:5]):
                for special in (True, False):
                    for max_length in (None, 2, 7, 600):
                        for padding in (False, True, "longest", "max_length"):
                            if padding == "max_length" and max_length is None:
                                continue
                            want = reference_call(tok, texts, special, max_length, padding)
                            for threads in (1, 4):
                                got = tok(
                                    texts,
                                    add_special_tokens=special,
                                    max_length=max_length,
                                    padding=padding,
                                    num_threads=threads,
                                )
                                self.assertEqual(got, want)
                                self.assertIs(type(got["input_ids"]), list)
            single = tok("আমি ভালো", max_length=8, padding="max_length")
            self.assertEqual(
                single,
                {
                    k: v[0]
                    for k, v in reference_call(tok, ["আমি ভালো"], True, 8, "max_length").items()
                },
            )
            beyond_batch_buffer = tok(MIXED[:6] * 100, max_length=2000, padding="max_length")
            self.assertEqual(
                beyond_batch_buffer,
                reference_call(tok, MIXED[:6] * 100, True, 2000, "max_length"),
            )
            self.assertEqual(tok(["a"]), reference_call(tok, ["a"], True, None, False))
            with self.assertRaisesRegex(ValueError, "return_tensors"):
                tok("a", return_tensors=cast(Any, "pt"))

    def test_call_huge_max_length(self) -> None:
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            for max_length in (2**31, 2**63, 2**64 + 5):
                for padding in (False, True):
                    self.assertEqual(
                        tok(MIXED, max_length=max_length, padding=padding),
                        tok(MIXED, padding=padding),
                    )
                with self.assertRaisesRegex(MemoryError, "encoded batch is too large"):
                    tok(MIXED, max_length=max_length, padding="max_length")
                self.assertEqual(tok([], max_length=max_length, padding="max_length"), tok([]))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is not installed")
    def test_call_numpy(self) -> None:
        import numpy

        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            for padding, max_length in ((True, None), ("longest", 9), ("max_length", 600)):
                want = tok(MIXED, padding=padding, max_length=max_length)
                got = tok(MIXED, padding=padding, max_length=max_length, return_tensors="np")
                for name in ("input_ids", "attention_mask"):
                    self.assertEqual(got[name].dtype, numpy.int64)
                    self.assertEqual(got[name].tolist(), want[name])
            single = tok("আমি ভালো", return_tensors="np")
            self.assertEqual(single["input_ids"].tolist(), [tok("আমি ভালো")["input_ids"]])
            same = tok(["ab", "ab"], return_tensors="np")
            self.assertEqual(same["attention_mask"].shape, (2, len(tok("ab")["input_ids"])))
            empty = tok([], padding=True, return_tensors="np")
            self.assertEqual(empty["input_ids"].shape, (0, 0))
            with self.assertRaisesRegex(ValueError, "needs padding"):
                tok(["a", "আমি ভালো আছি"], return_tensors="np")

    def test_call_numpy_missing(self) -> None:
        saved = sys.modules.get("numpy")
        sys.modules["numpy"] = cast(Any, None)
        try:
            with Tokenizer(self.path) as tok, self.assertRaisesRegex(ImportError, "requires NumPy"):
                tok("a", return_tensors="np")
        finally:
            if saved is None:
                del sys.modules["numpy"]
            else:
                sys.modules["numpy"] = saved

    def test_import_and_load_skip_slow_stdlib_modules(self) -> None:
        script = (
            "import sys\n"
            "import banglatok\n"
            "with banglatok.Tokenizer.from_pretrained() as tok:\n"
            "    tok.encode('আমি ভালো আছি')\n"
            "slow = ('importlib.metadata', 'importlib.resources', 'pathlib')\n"
            "print(sorted(name for name in slow if name in sys.modules))\n"
            "print(banglatok.__version__)\n"
        )
        result = subprocess.run(
            [sys.executable, "-I", "-c", script], capture_output=True, text=True, check=True
        )
        loaded, version = result.stdout.splitlines()
        self.assertEqual(loaded, "[]")
        self.assertTrue(version)

    @unittest.skipUnless(hasattr(os, "fork"), "fork is not available")
    def test_forked_child_hot_paths_fail_fast(self) -> None:
        with Tokenizer(self.path) as tok:
            tok.encode("loaded in the parent")
            child = multiprocessing.get_context("fork").Process(
                target=_use_in_forked_child, args=(tok,)
            )
            child.start()
            child.join(timeout=60)
            if child.is_alive():
                child.kill()
                child.join()
                self.fail("a forked child hung in the Go runtime")
            self.assertEqual(child.exitcode, 0)

    @unittest.skipUnless(os.environ.get("BANGLATOK_TEST_HUGE"), "needs about 10 GB of memory")
    def test_input_over_2_gib(self) -> None:
        huge = "a" * 2**31
        with Tokenizer(self.path) as tok:
            for action in (
                lambda: tok.encode(huge),
                lambda: tok.count_tokens(huge),
                lambda: tok.encode_batch([huge]),
                lambda: tok.encode_batch(["a" * 2**30, "a" * (2**30 - 4)]),
                lambda: tok(huge),
            ):
                with self.assertRaisesRegex(ValueError, "exceeds 2 GiB"):
                    action()

    def test_bpe_model(self) -> None:
        path = Path(self.directory.name) / "bpe.json"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "algorithm": "bpe",
                    "normalization": "nfc-whitespace-v1",
                    "pieces": [{"text": text, "score": 0} for text in ["a", "b", "ab"]],
                    "merges": [{"left": 0, "right": 1, "result": 2}],
                }
            ),
            encoding="utf-8",
        )
        with Tokenizer(path) as tok:
            self.assertEqual(tok.encode("ab"), [262])
            texts = ["ab", "আবার ab 🙂", "", "ab\0ab"]
            self.assertEqual(tok.encode_batch(texts), [tok.encode(s) for s in texts])
            self.assertEqual([tok.decode(ids) for ids in tok.encode_batch(texts)], texts)

    def test_corrupt_model(self) -> None:
        path = Path(self.directory.name) / "corrupt.json"
        path.write_text('{"version": 999}', encoding="utf-8")
        with self.assertRaises(ValueError):
            Tokenizer(path)

    def test_fused_model_and_training_cache(self) -> None:
        path = Path(self.directory.name) / "fused.json"
        path.write_text(
            json.dumps(
                {
                    "version": 2,
                    "algorithm": "bpe",
                    "normalization": "nfc-whitespace-v1",
                    "pieces": [{"text": "a", "score": 0}],
                    "space_fusion": [260],
                    "cache_words": ["aa"],
                }
            ),
            encoding="utf-8",
        )
        with Tokenizer(path) as tok:
            self.assertEqual(tok.vocab_size, 262)
            self.assertEqual(tok.encode("aa aa"), [260, 260, 261, 260])
            texts = ["aa aa", "🙂 aa বাংলা", "", "a\0a aa"]
            batch = tok.encode_batch(texts)
            self.assertEqual(batch, [tok.encode(text) for text in texts])
            self.assertEqual([tok.decode(ids) for ids in batch], texts)

    def test_context_manager_releases_handle_on_error(self) -> None:
        tok = Tokenizer(self.path)
        with self.assertRaisesRegex(RuntimeError, "user code"):
            with tok:
                raise RuntimeError("user code")
        self.assertTrue(tok.closed)

    def test_closed_validation_precedence(self) -> None:
        tok = Tokenizer(self.path)
        tok.close()
        self.assertEqual(tok.vocab_size, 262)
        for action in (
            lambda: tok.encode(cast(Any, None)),
            lambda: tok.encode_batch("not a batch"),
            lambda: tok.decode([True]),
            lambda: tok.__enter__(),
        ):
            with self.assertRaisesRegex(RuntimeError, "tokenizer is closed"):
                action()

    def test_forgotten_handle_is_released(self) -> None:
        native = _native.NativeHandle(str(self.path))
        handle = native._handle
        reference = weakref.ref(native)
        cast(Any, native).cycle = native
        del native
        gc.collect()
        self.assertIsNone(reference())
        with self.assertRaisesRegex(ValueError, "unknown or closed tokenizer handle"):
            _native.call(_native.library(), {"op": "decode", "handle": handle, "ids": []})


if __name__ == "__main__":
    unittest.main()
