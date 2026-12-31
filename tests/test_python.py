import copy
import gc
import importlib.util
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
import weakref
from array import array
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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


@contextmanager
def gil_release_counter() -> Iterator[Callable[[Callable[[], object]], int]]:
    """Yield a function that counts how often another thread ran during a call.

    That thread always waits for the GIL, and the switch interval stops the interpreter
    from handing it over, so it runs only if the call releases the GIL.
    """
    ticks = 0
    stop = False

    def spin() -> None:
        nonlocal ticks
        while not stop:
            ticks += 1
            time.sleep(0)

    def count(call: Callable[[], object]) -> int:
        before = ticks
        call()
        return ticks - before

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1000)
    thread = threading.Thread(target=spin)
    try:
        thread.start()
        while not ticks:
            time.sleep(0.001)
        yield count
    finally:
        stop = True
        thread.join()
        sys.setswitchinterval(interval)


def _use_in_forked_child(tok: Tokenizer) -> None:
    attempts = [
        lambda: tok.encode("ami"),
        lambda: tok.encode(cast(Any, None)),
        lambda: tok.count_tokens("ami"),
        lambda: tok.count_tokens_batch(["ami"]),
        lambda: tok.encode_batch(["ami"]),
        lambda: tok.decode([36]),
        lambda: tok.decode_batch([[36]]),
        lambda: tok(["ami"], padding=True),
        lambda: tok("ami"),
        lambda: normalize("ami"),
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
        cases = {
            "": "",
            "a\0b": "a\0b",
            "<&>\u2028x": "<&> x",
            "\u09dc" * 2000: "\u09a1\u09bc" * 2000,  # output outgrows the input and the buffer
            "ami " * 2000: " ".join(["ami"] * 2000),
        }
        saved_fast = _native._FAST
        try:
            for fast in (saved_fast, None):
                _native._FAST = fast
                for text, want in cases.items():
                    with self.subTest(fast=fast is not None, text=text[:8]):
                        self.assertEqual(normalize(text), want)
                with self.assertRaises(UnicodeEncodeError):
                    normalize("\ud800")
                with self.assertRaises(TypeError):
                    normalize(cast(Any, b"ami"))
        finally:
            _native._FAST = saved_fast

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
            tok.decode([259])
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
                tok("a", return_tensors=cast(Any, "tf"))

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
            left_np = tok(
                ["আমি ভালো আছি", "hi"],
                padding=True,
                padding_side="left",
                return_tensors="np",
                return_offsets_mapping=True,
            )
            self.assertEqual(left_np["input_ids"].dtype, numpy.int64)
            self.assertEqual(left_np["offset_mapping"].shape, (*left_np["input_ids"].shape, 2))
            self.assertEqual(left_np["attention_mask"][1, 0], 0)
            pair_np = tok(
                ["আমি ভালো", "hi"],
                ["তুমি কেমন আছো?", "bye"],
                padding=True,
                padding_side="left",
                return_tensors="np",
                return_offsets_mapping=True,
            )
            self.assertEqual(pair_np["offset_mapping"].shape, (*pair_np["input_ids"].shape, 2))
            for pair in (None, ["", ""]):
                blank = tok(
                    ["", ""],
                    pair,
                    add_special_tokens=False,
                    return_tensors="np",
                    return_offsets_mapping=True,
                )
                self.assertEqual(blank["offset_mapping"].shape, (2, 0, 2))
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

    def test_call_pytorch_missing(self) -> None:
        saved = sys.modules.get("torch")
        sys.modules["torch"] = cast(Any, None)
        try:
            with (
                Tokenizer(self.path) as tok,
                self.assertRaisesRegex(ImportError, "requires PyTorch"),
            ):
                tok("a", return_tensors="pt")
        finally:
            if saved is None:
                del sys.modules["torch"]
            else:
                sys.modules["torch"] = saved

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_call_pytorch_real(self) -> None:
        import torch

        texts = ["আমি ভালো আছি", "hi"]
        pairs = ["তুমি কেমন আছো?", "bye"]
        keys = ("input_ids", "attention_mask", "offset_mapping")
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            for second in (None, pairs):
                for side in ("right", "left"):
                    want = tok(
                        texts,
                        second,
                        max_length=12,
                        padding=True,
                        padding_side=side,
                        return_offsets_mapping=True,
                    )
                    got = tok(
                        texts,
                        second,
                        max_length=12,
                        padding=True,
                        padding_side=side,
                        return_tensors="pt",
                        return_offsets_mapping=True,
                    )
                    for key in keys:
                        self.assertEqual(got[key].dtype, torch.int64)
                        self.assertEqual(got[key].device.type, "cpu")
                    self.assertEqual(got["input_ids"].tolist(), want["input_ids"])
                    self.assertEqual(got["attention_mask"].tolist(), want["attention_mask"])
                    self.assertEqual(
                        [list(map(tuple, row)) for row in got["offset_mapping"].tolist()],
                        want["offset_mapping"],
                    )

            single = tok("আমি ভালো", return_tensors="pt")
            self.assertEqual(single["input_ids"].tolist(), [tok("আমি ভালো")["input_ids"]])
            empty = tok([], padding=True, return_tensors="pt", return_offsets_mapping=True)
            self.assertEqual(empty["input_ids"].shape, (0, 0))
            self.assertEqual(empty["offset_mapping"].shape, (0, 0, 2))
            blank = tok(
                ["", ""],
                add_special_tokens=False,
                return_tensors="pt",
                return_offsets_mapping=True,
            )
            self.assertEqual(blank["input_ids"].shape, (2, 0))
            self.assertEqual(blank["offset_mapping"].shape, (2, 0, 2))
            with self.assertRaisesRegex(ValueError, "'pt' needs padding"):
                tok(["a", "আমি ভালো আছি"], return_tensors="pt")
            # A default accelerator must not receive the buffers native code writes.
            with torch.device("meta"):
                on_cpu = tok(texts, padding=True, return_tensors="pt", return_offsets_mapping=True)
            self.assertEqual({on_cpu[key].device.type for key in keys}, {"cpu"})

            out = tok(texts, padding=True, return_tensors="pt")
            decoded = [normalize(t) for t in texts]
            for dtype in (torch.int64, torch.int32, torch.uint16, torch.uint32, torch.uint64):
                with self.subTest(dtype=dtype):
                    batch = out["input_ids"].to(dtype)
                    self.assertEqual(tok.decode_batch(batch, skip_special_tokens=True), decoded)
                    self.assertEqual(tok.decode(batch[0], skip_special_tokens=True), decoded[0])
                    self.assertEqual(
                        tok.decode_batch(list(batch), skip_special_tokens=True), decoded
                    )
            self.assertEqual(tok.decode(torch.tensor([], dtype=torch.uint32)), "")
            for bad in (
                torch.tensor([2**32], dtype=torch.uint64),
                torch.tensor([2**63 + 1], dtype=torch.uint64),
                torch.tensor([2**31], dtype=torch.uint32),
                torch.tensor([-1], dtype=torch.int64),
            ):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "token ID"):
                    tok.decode(bad)
            for bad in (torch.tensor([True, False]), torch.tensor([1.0, 2.0])):
                with self.subTest(bad=bad), self.assertRaises(TypeError):
                    tok.decode(bad)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is not installed")
    def test_decode_numpy_and_buffer_fast_paths(self) -> None:
        from array import array

        import numpy

        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            texts = ["আমি ভালো আছি।", "ami valo asi 🙂", "", "meetingটা"]
            expected = [normalize(t) for t in texts]
            batch_np = tok(texts, padding=True, return_tensors="np")["input_ids"]
            self.assertEqual(
                tok.decode_batch(batch_np, skip_special_tokens=True),
                expected,
            )
            self.assertEqual(
                tok.decode_batch(batch_np.astype(numpy.uint32), skip_special_tokens=True),
                expected,
            )
            self.assertEqual(
                tok.decode_batch(batch_np.astype(numpy.int32), skip_special_tokens=True),
                expected,
            )
            rev = batch_np[::-1]
            self.assertEqual(
                tok.decode_batch(rev, skip_special_tokens=True),
                list(reversed(expected)),
            )
            ro = batch_np.copy()
            ro.flags.writeable = False
            self.assertEqual(tok.decode_batch(ro, skip_special_tokens=True), expected)
            self.assertEqual(tok.decode(ro[0], skip_special_tokens=True), expected[0])

            ids0 = tok.encode(texts[0])
            for arr_in in (
                numpy.asarray(ids0, dtype=numpy.int64),
                numpy.asarray(ids0, dtype=numpy.uint32),
                numpy.asarray(ids0, dtype=numpy.int32),
                numpy.asarray(ids0, dtype=numpy.uint64),
                numpy.asarray(ids0, dtype=numpy.int64)[::1],
                array("I", ids0),
                array("q", ids0),
                [numpy.int64(i) for i in ids0],
                [numpy.uint32(i) for i in ids0],
            ):
                self.assertEqual(tok.decode(cast(Any, arr_in)), expected[0])

            rows_mixed = [
                numpy.asarray(tok.encode(texts[0]), dtype=numpy.int64),
                array("I", tok.encode(texts[1])),
                tuple(tok.encode(texts[2])),
                tok.encode(texts[3]),
            ]
            self.assertEqual(tok.decode_batch(cast(Any, rows_mixed)), expected)

            self.assertEqual(tok.decode_batch(numpy.empty((0, 5), dtype=numpy.int64)), [])
            self.assertEqual(tok.decode_batch(numpy.empty((3, 0), dtype=numpy.int64)), ["", "", ""])

            for bad_1d in (
                [True],
                [False],
                [-1, True],
                [1.0],
                ["1"],
                "abc",
                b"abc",
                numpy.array([True, False]),
                numpy.array([1.0, 2.0]),
                numpy.array(["a"]),
                numpy.array([[260]]),
                array("d", [260.0]),
            ):
                with self.assertRaises(TypeError):
                    tok.decode(cast(Any, bad_1d))
            for bad_skip_1d in ([True], [False], [BOS_ID, True, EOS_ID]):
                with self.assertRaises(TypeError):
                    tok.decode(bad_skip_1d, skip_special_tokens=True)
            for bad_batch in (
                [[True]],
                [[False]],
                [[259], [True]],
                [[True], [-1]],
                [b"abc"],
                numpy.array([[True]]),
                numpy.array([[1.0]]),
                numpy.array([260]),
            ):
                with self.assertRaises(TypeError):
                    tok.decode_batch(cast(Any, bad_batch))
            with self.assertRaises(TypeError):
                tok.decode_batch([[False]], skip_special_tokens=True)
            for overflow_1d in (
                [-1],
                [1 << 40],
                numpy.array([-1], dtype=numpy.int64),
                numpy.array([1 << 40], dtype=numpy.int64),
                numpy.array([1 << 40], dtype=numpy.uint64),
                array("q", [-1]),
            ):
                with self.assertRaises(ValueError):
                    tok.decode(cast(Any, overflow_1d))
            for overflow_2d in (
                numpy.array([[260, -1]], dtype=numpy.int64),
                numpy.array([[260, 1 << 40]], dtype=numpy.int64),
            ):
                with self.assertRaises(ValueError):
                    tok.decode_batch(overflow_2d)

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
        from array import array

        tok = Tokenizer(self.path)
        self.assertIn("আমি", tok.get_vocab())
        self.assertIsNotNone(tok.token_to_id("আমি"))
        self.assertEqual(tok.id_to_token(0), "<pad>")
        tok.close()
        self.assertEqual(tok.vocab_size, 262)
        for action in (
            lambda: tok.encode(cast(Any, None)),
            lambda: tok.encode("ami"),
            lambda: tok.count_tokens(cast(Any, None)),
            lambda: tok("ami"),
            lambda: tok.encode_batch("not a batch"),
            lambda: tok.decode([True]),
            lambda: tok.decode_batch([[36]]),
            lambda: tok.token_to_id("আমি"),
            lambda: tok.get_vocab(),
            lambda: tok.id_to_token(0),
            lambda: tok.tokenize("আমি"),
            lambda: tok._native.encode_rows(b"", array("I"), 1, lambda _v, _p, _r: None),
            lambda: tok._native.encode_pair_rows(
                b"", array("I"), b"", array("I"), 1, lambda _v, _p, _a, _b: None
            ),
            lambda: tok.__enter__(),
        ):
            with self.assertRaisesRegex(RuntimeError, "tokenizer is closed"):
                action()
        lib = _native.library()
        self.assertIsNotNone(lib.bntok_encode_into.argtypes)
        self.assertIsNotNone(lib.bntok_encode_one.argtypes)

    def test_bytearray_validation_consistency(self) -> None:
        saved_fast = _native._FAST
        try:
            with Tokenizer(self.path) as tok:
                for fast in (saved_fast, None):
                    _native._FAST = fast
                    for action in (
                        lambda: tok.encode_batch(cast(Any, bytearray(b""))),
                        lambda: tok.count_tokens_batch(cast(Any, bytearray(b""))),
                        lambda: tok(cast(Any, bytearray(b""))),
                        lambda: tok(cast(Any, bytearray(b"")), cast(Any, bytearray(b""))),
                        lambda: tok(["a"], cast(Any, bytearray(b""))),
                        lambda: tok(cast(Any, bytearray(b"")), ["a"]),
                    ):
                        with self.assertRaises(TypeError):
                            action()
        finally:
            _native._FAST = saved_fast

    def test_fast_decode_reentrant_index_mutation_does_not_crash(self) -> None:
        self.assertIsNotNone(_native._FAST, "expected banglatok._fast extension to load")
        script = f"""
import banglatok
from banglatok import Tokenizer

class GoodIdx:
    def __init__(self, value):
        self.value = value
    def __index__(self):
        return self.value

class MutateOnIndex:
    def __init__(self, fn, value=36):
        self.fn = fn
        self.value = value
    def __index__(self):
        self.fn()
        return self.value

def assert_runtime_error(fn, label):
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError: " + label)

with Tokenizer({str(self.path)!r}) as tok:
    assert tok.decode([GoodIdx(260)]) == "আমি"
    assert tok.decode_batch([[GoodIdx(260)], [GoodIdx(261)]]) == ["আমি", "hello"]

    ids = []
    ids.extend([MutateOnIndex(ids.clear), 36])
    assert_runtime_error(lambda: tok.decode(ids), "ids cleared")

    ids_one = []
    ids_one.append(MutateOnIndex(ids_one.clear))
    assert_runtime_error(lambda: tok.decode(ids_one), "single-element ids cleared")

    row2 = [36]
    batch_extend = [[MutateOnIndex(lambda: row2.extend([36] * 4096))], row2]
    assert_runtime_error(lambda: tok.decode_batch(batch_extend), "row2 extended")

    row2_t = [36]
    tuple_batch = ([MutateOnIndex(lambda: row2_t.extend([36] * 4096))], row2_t)
    assert_runtime_error(lambda: tok.decode_batch(tuple_batch), "tuple batch row2 extended")

    batch_pop = []
    batch_pop.extend([[MutateOnIndex(batch_pop.pop)], [36]])
    assert_runtime_error(lambda: tok.decode_batch(batch_pop), "batch[1] popped")

    batch_replace = []
    def _replace():
        batch_replace[1] = 12345
    batch_replace.extend([[MutateOnIndex(_replace)], [36]])
    assert_runtime_error(lambda: tok.decode_batch(batch_replace), "batch[1] replaced with int")

print("OK")
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"subprocess crashed or failed (rc={result.returncode}):\n"
            f"stdout={result.stdout}\nstderr={result.stderr}",
        )
        self.assertEqual(result.stdout.strip(), "OK")

    def test_fast_init_error_includes_os_detail(self) -> None:
        self.assertIsNotNone(_native._FAST, "expected banglatok._fast extension to load")
        script = (
            "from banglatok import _fast\n"
            "missing = '/nonexistent/banglatok_missing_native_lib.so'\n"
            "try:\n"
            "    _fast.init(missing)\n"
            "except OSError as exc:\n"
            "    msg = str(exc)\n"
            "    assert missing in msg, msg\n"
            "    assert len(msg) > len('failed to load native library: ' + missing), msg\n"
            "    print('OK')\n"
            "else:\n"
            "    raise AssertionError('expected OSError')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "OK")

    def test_single_string_call_matches_batch(self) -> None:
        texts = ["", "a", "আমি ভালো আছি।", "a\0b 🙂", "\u09dc" * 700, "বাংলা " * 900]
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            for text in texts:
                for special in (True, False):
                    want = reference_call(tok, [text], special, None, False)
                    got = tok(text, add_special_tokens=special)
                    self.assertEqual(got, {key: rows[0] for key, rows in want.items()})
                    self.assertEqual(list(got), ["input_ids", "attention_mask"])
            with self.assertRaisesRegex(ValueError, "num_threads"):
                tok("a", num_threads=0)
            with environment("BANGLATOK_NUM_THREADS", "x"):
                with self.assertRaisesRegex(ValueError, "BANGLATOK_NUM_THREADS"):
                    tok("a")
            with self.assertRaises(UnicodeEncodeError):
                tok("\ud800")
            with self.assertRaisesRegex(ValueError, "padding_side"):
                tok("a", padding_side=cast(Any, "up"))

    def test_padding_must_be_a_bool_or_strategy(self) -> None:
        with Tokenizer(self.path) as tok:
            for bad in (0, 1, 0.0, None, "True"):
                for texts in ("a", ["a"]):
                    with self.subTest(padding=bad), self.assertRaisesRegex(ValueError, "padding"):
                        tok(texts, padding=cast(Any, bad), max_length=8)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is not installed")
    def test_numpy_integers_are_accepted(self) -> None:
        import numpy

        texts = ["আমি ভালো আছি", "hi"]
        with Tokenizer(self.path) as tok:
            for kind in (numpy.int64, numpy.int32, numpy.uint8):
                self.assertEqual(
                    tok(texts, max_length=kind(8), padding="max_length", num_threads=kind(2)),
                    tok(texts, max_length=8, padding="max_length", num_threads=2),
                )
                self.assertEqual(
                    tok.encode_batch(texts, num_threads=kind(3)), tok.encode_batch(texts)
                )
                self.assertEqual(
                    tok.count_tokens_batch(texts, num_threads=kind(1)),
                    tok.count_tokens_batch(texts),
                )
                self.assertEqual(tok.id_to_token(kind(0)), "<pad>")
            for bad in (True, numpy.True_, numpy.float64(8), "8"):
                with self.subTest(bad=bad):
                    with self.assertRaisesRegex(ValueError, "max_length"):
                        tok(texts, max_length=cast(Any, bad))
                    with self.assertRaisesRegex(ValueError, "num_threads"):
                        tok.encode_batch(texts, num_threads=cast(Any, bad))
                    with self.assertRaisesRegex(TypeError, "token ID"):
                        tok.id_to_token(cast(Any, bad))

    def test_as_index_custom_and_bool_dtypes(self) -> None:
        from enum import IntEnum

        class MyBool:
            dtype = "bool"

            def __index__(self) -> int:
                return 1

        class MyTorchBool:
            dtype = "torch.bool"

            def __index__(self) -> int:
                return 1

        class FakeNumpyBool:
            __module__ = "numpy"
            dtype = "bool"

            def __index__(self) -> int:
                return 1

        class MyInt:
            def __index__(self) -> int:
                return 5

        class MyEnum(IntEnum):
            ZERO = 0

        self.assertEqual(_native.as_index(42), 42)
        self.assertEqual(_native.as_index(MyInt()), 5)
        self.assertEqual(_native.as_index(MyEnum.ZERO), 0)
        for bad in (True, False, MyBool(), MyTorchBool(), FakeNumpyBool(), 1.5, "0", None):
            with self.subTest(bad=bad):
                self.assertIsNone(_native.as_index(bad))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is not installed")
    def test_as_index_numpy_and_decode_error_paths(self) -> None:
        from collections import deque

        import numpy

        class MyNumpyBool:
            dtype = numpy.dtype("bool")

            def __index__(self) -> int:
                return 1

        class SubInt64(numpy.int64):
            dtype = "bool"

        for kind in (
            numpy.int8,
            numpy.int16,
            numpy.int32,
            numpy.int64,
            numpy.uint8,
            numpy.uint16,
            numpy.uint32,
            numpy.uint64,
        ):
            with self.subTest(kind=kind):
                self.assertEqual(_native.as_index(kind(7)), 7)
                self.assertIs(type(_native.as_index(kind(7))), int)
        for bad in (numpy.bool_(True), numpy.bool_(False), MyNumpyBool(), SubInt64(1)):
            with self.subTest(bad=bad):
                self.assertIsNone(_native.as_index(bad))
        self.assertEqual(_native.as_index(numpy.array(42)), 42)
        self.assertIsNone(_native.as_index(numpy.array(True)))
        self.assertIsNone(_native.as_index(numpy.array([42])))
        self.assertIsNone(_native.as_index(numpy.array([42, 43])))

        with Tokenizer(self.path) as tok:
            oob = numpy.int64(tok.vocab_size + 10)
            neg = numpy.int64(-1)
            ok = numpy.int64(260)
            obj_oob = numpy.array([ok, oob], dtype=object)
            obj_bool = numpy.array([ok, oob, numpy.bool_(True)], dtype=object)
            for ids in (iter([ok, oob]), deque([ok, oob]), obj_oob, iter([ok, neg])):
                with self.subTest(ids=type(ids).__name__), self.assertRaises(ValueError):
                    tok.decode(cast(Any, ids))
            for ids in (
                iter([ok, oob, numpy.bool_(True)]),
                deque([ok, oob, numpy.bool_(False)]),
                obj_bool,
                iter([ok, oob, True]),
                iter([ok, oob, MyNumpyBool()]),
            ):
                with self.subTest(bad_ids=type(ids).__name__), self.assertRaises(TypeError):
                    tok.decode(cast(Any, ids))
            with self.assertRaises(ValueError):
                tok.decode_batch(cast(Any, [[ok, oob], numpy.array([ok], dtype=numpy.int64)]))
            with self.assertRaises(TypeError):
                tok.decode_batch(
                    cast(Any, [[ok, oob, numpy.bool_(True)], numpy.array([ok], dtype=numpy.int64)])
                )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_as_index_torch_never_caches_shared_tensor_class(self) -> None:
        import torch

        class SubTensor(torch.Tensor):
            pass

        with Tokenizer(self.path) as tok:
            # Interleave integer and bool tensors sharing class torch.Tensor.
            self.assertEqual(_native.as_index(torch.tensor(0, dtype=torch.int64)), 0)
            self.assertIsNone(_native.as_index(torch.tensor(True)))
            self.assertEqual(_native.as_index(torch.tensor(5, dtype=torch.int32)), 5)
            self.assertIsNone(_native.as_index(torch.tensor(False)))
            self.assertEqual(_native.as_index(torch.tensor(3, dtype=torch.uint8)), 3)
            self.assertEqual(_native.as_index(torch.tensor([4])), 4)
            self.assertIsNone(_native.as_index(torch.tensor([4, 5])))
            self.assertIsNone(_native.as_index(torch.tensor(1.5)))
            self.assertIsNone(_native.as_index(torch.tensor(True).as_subclass(SubTensor)))
            self.assertEqual(
                tok.id_to_token(cast(Any, torch.tensor(0, dtype=torch.int64))), "<pad>"
            )
            with self.assertRaises(TypeError):
                tok.id_to_token(cast(Any, torch.tensor(True)))
            oob = torch.tensor(tok.vocab_size + 10, dtype=torch.int64)
            ok = torch.tensor(260, dtype=torch.int64)
            with self.assertRaises(ValueError):
                tok.decode(cast(Any, iter([ok, oob])))
            with self.assertRaises(TypeError):
                tok.decode(cast(Any, iter([ok, oob, torch.tensor(True)])))

    def test_decode_error_types_match_without_extension(self) -> None:
        # A non-integer ID anywhere raises TypeError, even after an out-of-range one.
        huge = 2**100
        singles: list[tuple[Any, type[Exception]]] = [
            ([huge, "x"], TypeError),
            ([-1, "x"], TypeError),
            ([-1, True], TypeError),
            ([-1, 1.5], TypeError),
            ([260, -1, None], TypeError),
            ((huge, b"x"), TypeError),
            ([0, True], TypeError),
            ([True], TypeError),
            ([99999, False], TypeError),
            ([-1], ValueError),
            ([huge], ValueError),
        ]
        batches: list[tuple[Any, type[Exception]]] = [
            ([[-1], [True]], TypeError),
            ([[-1], ["bad"]], TypeError),
            ([[huge], [1.0]], TypeError),
            ([(-1,), ["bad"]], TypeError),
            ([[-1], ("bad",)], TypeError),
            ([array("q", [-1]), [None]], TypeError),
            ([[-1], array("d", [1.0])], TypeError),
            ([[-1], 5], TypeError),
            ([[99999], [True]], TypeError),
            ([[260], [-1]], ValueError),
            ([[99999], [260]], ValueError),
        ]
        saved_fast = _native._FAST
        try:
            with Tokenizer(self.path) as tok:
                for fast in (saved_fast, None):
                    _native._FAST = fast
                    with self.subTest(fast=fast is not None):
                        for ids, error in singles:
                            with self.subTest(ids=ids):
                                self.assertRaises(error, tok.decode, ids)
                                self.assertRaises(error, tok.decode, iter(ids))
                        for batch, error in batches:
                            with self.subTest(batch=batch):
                                self.assertRaises(error, tok.decode_batch, batch)
                        self.assertRaises(TypeError, tok.decode_batch, [iter([-1]), iter(["x"])])
                        rows = iter([iter([260]), [261]])
                        self.assertEqual(tok.decode_batch(rows), ["আমি", "hello"])
        finally:
            _native._FAST = saved_fast

    def test_pickle_and_copy(self) -> None:
        with Tokenizer(self.path) as tok:
            for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
                with pickle.loads(pickle.dumps(tok, protocol)) as clone:
                    self.assertEqual(clone.encode("আমি hello"), tok.encode("আমি hello"))
                self.assertFalse(tok.closed)
            previous = os.getcwd()
            os.chdir(self.directory.name)
            try:
                relative = Tokenizer("model.json")
            finally:
                os.chdir(previous)
            with relative, copy.deepcopy(relative) as clone:
                self.assertIsNot(clone, relative)
                self.assertEqual(clone.encode("hello"), tok.encode("hello"))
        for name in ("bn-bpe-28k", "bn-bpe-58k"):
            with Tokenizer.from_pretrained(name) as tok:
                payload = pickle.dumps(tok)
                self.assertNotIn(os.path.dirname(_native.__file__).encode(), payload)
                with pickle.loads(payload) as clone:
                    self.assertEqual(clone.vocab_size, tok.vocab_size)
        with Tokenizer(self.path) as tok:
            shared = copy.copy(tok)
            self.assertIs(shared._native, tok._native)
        self.assertTrue(shared.closed)
        with self.assertRaisesRegex(RuntimeError, "tokenizer is closed"):
            pickle.dumps(tok)

    def test_spawned_worker_receives_tokenizer(self) -> None:
        context = multiprocessing.get_context("spawn")
        with Tokenizer(self.path) as tok, ProcessPoolExecutor(1, mp_context=context) as pool:
            self.assertEqual(
                pool.submit(Tokenizer.encode, tok, "আমি hello").result(timeout=120),
                tok.encode("আমি hello"),
            )

    def test_count_and_decode_batch(self) -> None:
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            expected_ids = tok.encode_batch(MIXED)
            self.assertEqual(tok.count_tokens_batch(MIXED), [len(ids) for ids in expected_ids])
            self.assertEqual(
                tok.count_tokens_batch(MIXED, num_threads=2), [len(ids) for ids in expected_ids]
            )
            self.assertEqual(tok.count_tokens_batch([]), [])
            decoded = tok.decode_batch(expected_ids, num_threads=2)
            self.assertEqual(decoded, [normalize(t) for t in MIXED])
            with_special = [[BOS_ID, *ids, EOS_ID, PAD_ID] for ids in expected_ids]
            self.assertEqual(
                tok.decode_batch(with_special, skip_special_tokens=True, num_threads=2),
                [normalize(t) for t in MIXED],
            )
            self.assertEqual(tok.decode_batch([]), [])
            with self.assertRaises(ValueError):
                tok.decode([-1])
            with self.assertRaises(ValueError):
                tok.decode([1 << 40])
            with self.assertRaises(TypeError):
                tok.decode_batch(cast(Any, "not a batch"))

    def test_decode_locks_the_array_size(self) -> None:
        with Tokenizer(self.path) as tok:
            ids = array("I", tok.encode("ami"))
            native_decode = tok._native.decode_rows

            def decode_rows(*args: Any, **kwargs: Any) -> list[str]:
                with self.assertRaises(BufferError):
                    ids.append(0)
                return native_decode(*args, **kwargs)

            with unittest.mock.patch.object(tok._native, "decode_rows", decode_rows):
                self.assertEqual(tok.decode(ids), "ami")
            ids.append(0)

    def test_left_padding_pairs_and_offsets(self) -> None:
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            texts = ["আমি ভালো আছি, তুমি কেমন আছো?", "hi"]
            right = tok(texts, padding=True)
            left = tok(texts, padding=True, padding_side="left")
            width = len(right["input_ids"][0])
            pad_n = width - len(tok("hi")["input_ids"])
            self.assertEqual(left["input_ids"][0], right["input_ids"][0])
            self.assertEqual(left["input_ids"][1], [PAD_ID] * pad_n + tok("hi")["input_ids"])
            self.assertEqual(left["attention_mask"][1], [0] * pad_n + [1] * (width - pad_n))
            with self.assertRaisesRegex(ValueError, "padding_side"):
                tok(texts, padding=True, padding_side=cast(Any, "center"))
            pair = tok("আমি ভালো", "ami valo", return_offsets_mapping=True)
            a_ids = tok.encode("আমি ভালো")
            b_ids = tok.encode("ami valo")
            self.assertEqual(pair["input_ids"], [BOS_ID, *a_ids, EOS_ID, EOS_ID, *b_ids, EOS_ID])
            self.assertEqual(pair["offset_mapping"][0], (0, 0))
            self.assertEqual(pair["offset_mapping"][-1], (0, 0))
            trunc_pair = tok("আমি ভালো আছি অনেক", "ami valo achi onek", max_length=6)
            self.assertEqual(len(trunc_pair["input_ids"]), 6)
            self.assertEqual(trunc_pair["input_ids"][0], BOS_ID)
            self.assertEqual(trunc_pair["input_ids"][2:4], [EOS_ID, EOS_ID])
            self.assertEqual(trunc_pair["input_ids"][-1], EOS_ID)
            batch_pairs = tok(
                ["আমি ভালো", "hi"],
                ["তুমি কেমন আছো?", "bye"],
                padding=True,
                padding_side="left",
                return_offsets_mapping=True,
            )
            self.assertEqual(len(batch_pairs["input_ids"]), 2)
            self.assertEqual(len(batch_pairs["input_ids"][0]), len(batch_pairs["input_ids"][1]))
            self.assertEqual(batch_pairs["input_ids"][1][0], PAD_ID)
            self.assertEqual(batch_pairs["offset_mapping"][1][0], (0, 0))
            fallback = tok("\U00010000", add_special_tokens=False, return_offsets_mapping=True)
            self.assertEqual(fallback["offset_mapping"], [(0, 1)] * len(fallback["input_ids"]))
            self.assertGreaterEqual(len(fallback["input_ids"]), 4)
            with self.assertRaises(TypeError):
                tok("a", cast(Any, ["b"]))
            with self.assertRaises(ValueError):
                tok(["a", "b"], ["c"])
            with self.assertRaisesRegex(ValueError, "num_threads"):
                tok([], [], num_threads=0)
            with self.assertRaisesRegex(MemoryError, "encoded batch is too large"):
                tok(["a"], ["b"], max_length=2**31, padding="max_length")
            zero_budget = tok("আমি ভালো " * 200, "ami valo " * 200, max_length=4)
            self.assertEqual(zero_budget["input_ids"], [BOS_ID, EOS_ID, EOS_ID, EOS_ID])
            with self.assertRaises(TypeError):
                tok(cast(Any, [None]), ["b"], max_length=4)
            bounded_pair = tok("আমি ভালো " * 200, "ami valo " * 200, max_length=12)
            self.assertEqual(len(bounded_pair["input_ids"]), 12)
            self.assertEqual(bounded_pair["input_ids"][0], BOS_ID)
            self.assertEqual(bounded_pair["input_ids"][-1], EOS_ID)
            a_eq = tok.encode("আমি ভালো আছি")
            b_eq = tok.encode("আমি ভালো আছি")
            self.assertEqual(len(a_eq), len(b_eq))
            if len(a_eq) >= 2:
                odd_budget = 2 * len(a_eq) - 1
                tie = tok(
                    "আমি ভালো আছি",
                    "আমি ভালো আছি",
                    add_special_tokens=False,
                    max_length=odd_budget,
                    return_offsets_mapping=True,
                )
                self.assertEqual(tie["input_ids"], a_eq[: len(a_eq) - 1] + b_eq)
                self.assertEqual(len(tie["offset_mapping"]), odd_budget)
            pa = ["আমি ভালো আছি।", "hi", "", "বাংলা বলি " * 20] * 30
            pb = ["ami valo asi", "bye", "ok", "bangla boli " * 20] * 30
            for pad_mode, left in (
                (False, "right"),
                (True, "right"),
                (True, "left"),
                ("max_length", "left"),
            ):
                kw: dict[str, Any] = {
                    "max_length": 24,
                    "padding": pad_mode,
                    "padding_side": left,
                    "return_offsets_mapping": True,
                }
                self.assertEqual(tok(pa, pb, num_threads=1, **kw), tok(pa, pb, num_threads=4, **kw))

    def test_encode_one_caps_buffer_and_handles_nfc_expansion(self) -> None:
        with Tokenizer(self.path) as tok:
            # U+09DC (3 UTF-8 bytes) expands under NFC to U+09A1 U+09BC (6 UTF-8 bytes),
            # yielding more byte-fallback IDs than input UTF-8 bytes.
            expanding = "\u09dc" * 600
            ids = tok.encode(expanding)
            self.assertEqual(len(ids), 6 * 600)
            self.assertEqual(tok.decode(ids), normalize(expanding))
            self.assertEqual(tok.encode_batch([expanding]), [ids])
            huge = "\U00010000" * ((_native._MAX_KEPT_IDS // 4) + 128)
            huge_ids = tok.encode(huge)
            self.assertEqual(len(huge_ids), 4 * ((_native._MAX_KEPT_IDS // 4) + 128))
            buf = tok._native._buffers.one
            self.assertIsNotNone(buf)
            assert buf is not None
            self.assertLessEqual(buf.size, _native._MAX_KEPT_IDS)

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

    def test_fast_extension_parity_with_ctypes_fallback(self) -> None:
        self.assertIsNotNone(_native._FAST, "expected banglatok._fast Stable ABI extension to load")
        saved_fast = _native._FAST
        texts = [
            "",
            "আমি ভালো আছি।",
            "ami valo asi 🙂",
            "  a\t\nবাংলা  ",
            *("\x00" * (size - 1) for size in (1023, 1024, 1025)),
            "long " * 400,
            *("x" * size for size in (2047, 2048, 2049)),
            ("আমি বাংলায় গান গাই। Hello world 1234! " * 260),
        ]
        try:
            with Tokenizer.from_pretrained("bn-bpe-58k") as tok:
                fast_single = [tok.encode(t) for t in texts]
                fast_batch = tok.encode_batch(texts)
                fast_counts = [tok.count_tokens(t) for t in texts]
                fast_count_batch = tok.count_tokens_batch(texts)
                fast_dec_single = [tok.decode(r) for r in fast_batch]
                fast_dec_batch = tok.decode_batch(fast_batch)
                fast_call = tok(texts, padding=True, return_offsets_mapping=True)
                pair_options: dict[str, Any] = {
                    "max_length": 64,
                    "padding": True,
                    "padding_side": "left",
                    "return_offsets_mapping": True,
                }
                fast_pairs = tok(texts, texts[::-1], **pair_options)
                fast_ragged = tok(texts, return_offsets_mapping=True)
                sized = [fast_single[-1][:n] for n in (511, 512, 513)]
                fast_sized = [tok.decode(r) for r in sized]
                huge_text = "x " * 140000
                fast_huge_count = tok.count_tokens_batch([huge_text])
                self.assertGreater(fast_huge_count[0], 65536)

                _native._FAST = None
                ct_single = [tok.encode(t) for t in texts]
                ct_batch = tok.encode_batch(texts)
                ct_counts = [tok.count_tokens(t) for t in texts]
                ct_count_batch = tok.count_tokens_batch(texts)
                ct_dec_single = [tok.decode(r) for r in ct_batch]
                ct_dec_batch = tok.decode_batch(ct_batch)
                ct_call = tok(texts, padding=True, return_offsets_mapping=True)
                ct_pairs = tok(texts, texts[::-1], **pair_options)
                ct_ragged = tok(texts, return_offsets_mapping=True)
                ct_sized = [tok.decode(r) for r in sized]
                ct_huge_count = tok.count_tokens_batch([huge_text])

                self.assertEqual(fast_single, ct_single)
                self.assertEqual(fast_batch, ct_batch)
                self.assertEqual(fast_counts, ct_counts)
                self.assertEqual(fast_count_batch, ct_count_batch)
                self.assertEqual(fast_dec_single, ct_dec_single)
                self.assertEqual(fast_dec_batch, ct_dec_batch)
                self.assertEqual(fast_call, ct_call)
                self.assertEqual(fast_pairs, ct_pairs)
                self.assertEqual(fast_ragged, ct_ragged)
                self.assertEqual(fast_sized, ct_sized)
                self.assertEqual(fast_huge_count, ct_huge_count)
                self.assertEqual(fast_huge_count, [tok.count_tokens(huge_text)])
        finally:
            _native._FAST = saved_fast

    def test_small_batches_keep_the_gil_and_large_ones_release_it(self) -> None:
        small = ["\u09a1\u09bc \u09c7\u09be"] * 60  # unnormalized text is slow for its size
        large = ["আমি ভালো আছি। " * 40] * 400
        gc.collect()  # closing a forgotten tokenizer would release the GIL
        saved_fast = _native._FAST
        try:
            with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
                tok(["a"], return_offsets_mapping=True)  # the first call builds a table
                ids = tok.encode_batch(small)
                large_ids = tok.encode_batch(large)
                keep: dict[str, Callable[[], object]] = {
                    "encode": lambda: tok.encode_batch(small),
                    "count": lambda: tok.count_tokens_batch(small),
                    "decode": lambda: tok.decode_batch(ids[:20]),
                    "pad": lambda: tok(small, padding=True, return_offsets_mapping=True),
                    "pair": lambda: tok(small[:30], small[30:], padding=True, max_length=16),
                }
                release: dict[str, Callable[[], object]] = {
                    "encode": lambda: tok.encode_batch(large),
                    "count": lambda: tok.count_tokens_batch(large),
                    "decode": lambda: tok.decode_batch(large_ids),
                    "pad": lambda: tok(large, padding=True),
                    "pair": lambda: tok(large, large, max_length=64),
                    "empty rows": lambda: tok.count_tokens_batch([""] * 200_000),
                    "wide": lambda: tok(["a"], padding="max_length", max_length=1 << 22),
                }
                for fast in (saved_fast, None):
                    _native._FAST = fast
                    with gil_release_counter() as count:
                        for name, call in keep.items():
                            with self.subTest(fast=fast is not None, keep=name):
                                self.assertEqual(sum(count(call) for _ in range(50)), 0)
                        for name, call in release.items():
                            with self.subTest(fast=fast is not None, release=name):
                                self.assertTrue(any(count(call) for _ in range(50)))
                        # Go can make a small call wait for a large one: it must not hold the GIL.
                        _native._large_calls(1)
                        try:
                            for name, call in keep.items():
                                with self.subTest(fast=fast is not None, beside_large=name):
                                    self.assertTrue(any(count(call) for _ in range(5000)))
                        finally:
                            _native._large_calls(-1)
        finally:
            _native._FAST = saved_fast

    def test_large_call_count_returns_to_zero(self) -> None:
        saved_fast = _native._FAST
        try:
            for fast in (saved_fast, None):
                _native._FAST = fast
                tok = Tokenizer(self.path)
                large = ["ami valo " * 50] * 20
                tok.encode("ami " * 2000)
                tok.count_tokens("ami " * 2000)
                normalize("ami  " * 2000)
                tok.count_tokens_batch(large)
                tok(large, padding=True, return_offsets_mapping=True)
                tok.decode_batch(tok.encode_batch(large))
                with self.assertRaises(ValueError):
                    tok.decode_batch([[99999] * 1000])
                with self.assertRaises(MemoryError):
                    tok(["a"], padding="max_length", max_length=2**31)
                tok.close()
                self.assertEqual(_native._large_calls(0), 0)
        finally:
            _native._FAST = saved_fast

    def test_results_match_on_both_sides_of_the_gil_limits(self) -> None:
        saved_fast = _native._FAST
        try:
            with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
                for size in (2047, 2048, 2049):
                    texts = ["x" * 200] * 7 + ["y" * (size - 8 * 4 - 7 * 200)]
                    want = [tok.encode(text) for text in texts]
                    for fast in (saved_fast, None):
                        _native._FAST = fast
                        with self.subTest(fast=fast is not None, size=size):
                            self.assertEqual(tok.encode_batch(texts), want)
                            self.assertEqual(tok.count_tokens_batch(texts), [*map(len, want)])
                            self.assertEqual(tok.decode_batch(want), texts)
                    _native._FAST = saved_fast
                for width in (8191, 8192, 8193):
                    self.assertEqual(
                        tok(["ami"], max_length=width, padding="max_length"),
                        reference_call(tok, ["ami"], True, width, "max_length"),
                    )
        finally:
            _native._FAST = saved_fast

    def test_large_call_survives_interrupt_at_every_opcode(self) -> None:
        # Raising KeyboardInterrupt between incrementing the counter and entering
        # try/finally used to leave _large_calls raised for the rest of the process.
        def sweep(fn: Callable[[], object], code: Any, max_lasti: int | None = None) -> int:
            monitoring = getattr(sys, "monitoring", None)
            if monitoring is not None:
                tool = 3
                offsets: list[int] = []
                monitoring.use_tool_id(tool, "banglatok_gil_test")
                try:
                    event = monitoring.events.INSTRUCTION

                    def collect(_code: Any, offset: int) -> None:
                        if max_lasti is None or offset < max_lasti:
                            offsets.append(offset)

                    monitoring.register_callback(tool, event, collect)
                    monitoring.set_local_events(tool, code, event)
                    try:
                        fn()
                    finally:
                        monitoring.set_local_events(tool, code, 0)

                    for target in offsets:

                        def raise_at(_code: Any, offset: int, stop: int = target) -> None:
                            if offset == stop:
                                raise KeyboardInterrupt

                        monitoring.register_callback(tool, event, raise_at)
                        monitoring.set_local_events(tool, code, event)
                        try:
                            fn()
                        except KeyboardInterrupt:
                            pass
                        finally:
                            monitoring.set_local_events(tool, code, 0)
                        self.assertEqual(
                            _native._large_calls(0), 0, f"offset {target} leaked _large_calls"
                        )
                        self.assertEqual(
                            len(_native._large), 0, f"offset {target} leaked _native._large"
                        )
                    return len(offsets)
                finally:
                    monitoring.free_tool_id(tool)

            fired = 0
            for step in range(200):
                seen = 0
                hit = False

                def tracer(frame: Any, event: str, _arg: object, target_step: int = step) -> Any:
                    nonlocal seen, hit
                    if frame.f_code is code:
                        frame.f_trace_opcodes = True
                        if event == "opcode" and (max_lasti is None or frame.f_lasti < max_lasti):
                            if seen == target_step:
                                hit = True
                                raise KeyboardInterrupt
                            seen += 1
                    return tracer

                sys.settrace(tracer)
                try:
                    fn()
                except KeyboardInterrupt:
                    pass
                finally:
                    sys.settrace(None)
                if not hit:
                    break
                fired += 1
                self.assertEqual(_native._large_calls(0), 0, f"step {step} leaked _large_calls")
                self.assertEqual(len(_native._large), 0, f"step {step} leaked _native._large")
            return fired

        invoke = _native._native_call("bntok_count_batch")
        with Tokenizer(self.path) as tok:
            count = sweep(
                lambda: invoke(
                    _native._GIL_BYTES + 1,
                    tok._native._handle,
                    b"",
                    0,
                    None,
                    0,
                    1,
                ),
                invoke.__code__,
            )
            self.assertGreater(count, 0)
            count = sweep(
                lambda: _native.call(
                    _native.library(), {"op": "pieces", "handle": tok._native._handle}
                ),
                _native.call.__code__,
            )
            self.assertGreater(count, 0)

        # Every opcode in _call_large_fallback before finally must clean up its token.
        fallback = _native._call_large_fallback
        finally_offset: int | None = None
        if hasattr(fallback.__code__, "co_lines"):
            lines = list(fallback.__code__.co_lines())
            finally_line = max((line for _, _, line in lines if line is not None), default=0)
            finally_starts = [start for start, _, line in lines if line == finally_line]
            finally_offset = min(finally_starts) if finally_starts else None
        count = sweep(lambda: fallback(lambda: None), fallback.__code__, max_lasti=finally_offset)
        self.assertGreater(count, 0)

        def boom() -> None:
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            _native._call_large(boom)
        self.assertEqual(_native._large_calls(0), 0)
        self.assertEqual(len(_native._large), 0)

    def test_large_call_fallback_is_thread_safe(self) -> None:
        entered = threading.Barrier(4)
        checked = threading.Barrier(4)
        saw_active: list[int] = []
        errors: list[BaseException] = []

        def work(idx: int) -> None:
            try:

                def inner() -> None:
                    entered.wait(timeout=5)
                    saw_active.append(len(_native._large))
                    checked.wait(timeout=5)
                    if idx % 2:
                        raise RuntimeError("boom")

                try:
                    _native._call_large_fallback(inner)
                except RuntimeError:
                    pass
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(len(saw_active), 4)
        self.assertTrue(all(n >= 4 for n in saw_active), saw_active)
        self.assertEqual(len(_native._large), 0)

    def test_padded_size_worst_case_releases_follow_up_calls(self) -> None:
        # U+1D160 (4 UTF-8 bytes) expands 3x under NFC to 12 bytes, the maximum across Unicode.
        # At count=16, len(data)=1984 (work=2048, count*work=32768), bn-bpe-28k hits the exact
        # mathematical single-row upper bound of 16 * (3*1984 + 3) = 95,280 padded IDs.
        # encode_rows uses the 1 ID/byte estimate, but follow-up widen_into and offsets_into see
        # the real ID count and must release the GIL.
        expanding = "\U0001d160"
        rows = [expanding * 496] + [""] * 15
        pair_a = [expanding * 480] + [""] * 15
        pair_b = [""] * 16
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            out = tok(rows, padding=True)
            total_ids = len(out["input_ids"]) * len(out["input_ids"][0])
            self.assertEqual(total_ids, 95280)
            pair_out = tok(pair_a, pair_b, padding=True)
            pair_ids = len(pair_out["input_ids"]) * len(pair_out["input_ids"][0])
            self.assertLessEqual(pair_ids, 92256)

            tok(["a"], return_offsets_mapping=True)  # warm offset table
            with gil_release_counter() as count:
                self.assertTrue(
                    any(
                        count(lambda: tok(rows, padding=True, return_offsets_mapping=True))
                        for _ in range(10)
                    )
                )

    def test_small_single_calls_release_gil_beside_large_call(self) -> None:
        self.assertIsNotNone(_native._FAST)
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            small_text = "আমি ভালো আছি।"
            small_ids = tok.encode(small_text)
            calls: dict[str, Callable[[], object]] = {
                "encode": lambda: tok.encode(small_text),
                "count_tokens": lambda: tok.count_tokens(small_text),
                "decode": lambda: tok.decode(small_ids),
                "normalize": lambda: normalize(small_text),
            }
            with gil_release_counter() as count:
                _native._large_calls(1)
                try:
                    for name, call in calls.items():
                        with self.subTest(single_beside_large=name):
                            self.assertTrue(any(count(call) for _ in range(5000)))
                finally:
                    _native._large_calls(-1)
            self.assertEqual(_native._large_calls(0), 0)

    def test_closed_precedence_for_save_hf_and_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bpe_path = Path(tmp) / "bpe.json"
            bpe_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "algorithm": "bpe",
                        "normalization": "nfc-whitespace-v1",
                        "pieces": [{"text": "a"}, {"text": "b"}, {"text": "ab"}],
                        "merges": [{"left": 0, "right": 1, "result": 2}],
                    }
                ),
                encoding="utf-8",
            )
            bpe_tok = Tokenizer(bpe_path)
            bpe_tok.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                bpe_tok.save_huggingface(Path(tmp) / "out_bpe")

            uni_tok = Tokenizer(self.path)
            uni_tok.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                uni_tok.save_huggingface(Path(tmp) / "out_uni")

            for kwargs in (
                {"padding": "sideways"},
                {"max_length": 0},
                {"return_tensors": "np"},
            ):
                with self.subTest(kwargs=kwargs), self.assertRaisesRegex(RuntimeError, "closed"):
                    bpe_tok("a", **cast(Any, kwargs))

    def test_save_huggingface_v1_and_v2_space_checks(self) -> None:
        from banglatok._hf import tokenizer_json

        base_tokens = ["<pad>", "<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
        for version in (1, 2):
            with self.subTest(version=version, kind="space_piece"):
                with self.assertRaisesRegex(ValueError, "space"):
                    tokenizer_json(
                        [*base_tokens, "a", " b"],
                        [],
                        [],
                        version=version,
                    )
            with self.subTest(version=version, kind="space_merge"):
                with self.assertRaisesRegex(ValueError, "space"):
                    tokenizer_json(
                        [*base_tokens, "a", " b", "a b"],
                        [(0, 1)],
                        [],
                        version=version,
                    )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_v1 = root / "bad_v1.json"
            bad_v1.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "algorithm": "bpe",
                        "normalization": "nfc-whitespace-v1",
                        "pieces": [{"text": " "}, {"text": "a"}, {"text": " a"}],
                        "merges": [{"left": 0, "right": 1, "result": 2}],
                    }
                ),
                encoding="utf-8",
            )
            with Tokenizer(bad_v1) as tok:
                with self.assertRaises(ValueError):
                    tok.save_huggingface(root / "hf_bad_v1")

            clean_v1 = root / "clean_v1.json"
            clean_v1.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "algorithm": "bpe",
                        "normalization": "nfc-whitespace-v1",
                        "pieces": [{"text": "a"}, {"text": "b"}, {"text": "ab"}],
                        "merges": [{"left": 0, "right": 1, "result": 2}],
                    }
                ),
                encoding="utf-8",
            )
            with Tokenizer(clean_v1) as tok:
                out_v1 = root / "hf_clean_v1"
                tok.save_huggingface(out_v1)
                self.assertTrue((out_v1 / "tokenizer.json").is_file())

            fused_v2 = root / "fused_v2.json"
            fused_v2.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "algorithm": "bpe",
                        "normalization": "nfc-whitespace-v1",
                        "pieces": [{"text": "a"}, {"text": "b"}, {"text": "ab"}],
                        "merges": [{"left": 0, "right": 1, "result": 2}],
                        "space_fusion": [260],
                    }
                ),
                encoding="utf-8",
            )
            with Tokenizer(fused_v2) as tok:
                out_v2 = root / "hf_fused_v2"
                tok.save_huggingface(out_v2)
                self.assertTrue((out_v2 / "tokenizer.json").is_file())

    def test_decode_batch_empty_2d_dtype_check(self) -> None:
        with Tokenizer(self.path) as tok:
            if importlib.util.find_spec("numpy") is not None:
                import numpy

                self.assertEqual(tok.decode_batch(numpy.empty((0, 5), dtype=numpy.int64)), [])
                for bad_dtype in (numpy.bool_, numpy.float64):
                    with self.subTest(numpy_dtype=bad_dtype), self.assertRaises(TypeError):
                        tok.decode_batch(numpy.empty((0, 5), dtype=bad_dtype))
            if importlib.util.find_spec("torch") is not None:
                import torch

                self.assertEqual(tok.decode_batch(torch.empty((0, 5), dtype=torch.int64)), [])
                for bad_dtype in (torch.bool, torch.float32):
                    with self.subTest(torch_dtype=bad_dtype), self.assertRaises(TypeError):
                        tok.decode_batch(torch.empty((0, 5), dtype=bad_dtype))


if __name__ == "__main__":
    unittest.main()
