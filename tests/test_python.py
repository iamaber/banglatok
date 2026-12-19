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
        lambda: tok.count_tokens_batch(["ami"]),
        lambda: tok.encode_batch(["ami"]),
        lambda: tok.decode([36]),
        lambda: tok.decode_batch([[36]]),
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

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is not installed")
    def test_call_pytorch_contract_with_mock_module(self) -> None:
        import types

        import numpy

        class _FakeTensor:
            __module__ = "torch"

            def __init__(self, arr: Any) -> None:
                self._arr = numpy.ascontiguousarray(arr)
                self.dtype = (
                    "torch.bool"
                    if self._arr.dtype == numpy.bool_
                    else f"torch.{self._arr.dtype.name}"
                )
                self.ndim = self._arr.ndim
                self.shape = self._arr.shape

            def numel(self) -> int:
                return int(self._arr.size)

            def is_floating_point(self) -> bool:
                return bool(self._arr.dtype.kind == "f")

            def is_complex(self) -> bool:
                return bool(self._arr.dtype.kind == "c")

            def detach(self) -> "_FakeTensor":
                return self

            def cpu(self) -> "_FakeTensor":
                return self

            def contiguous(self) -> "_FakeTensor":
                return _FakeTensor(numpy.ascontiguousarray(self._arr))

            def data_ptr(self) -> int:
                return int(self._arr.ctypes.data)

            def reshape(self, *shape: int) -> "_FakeTensor":
                return _FakeTensor(self._arr.reshape(*shape))

            def to(self, dtype: str) -> "_FakeTensor":
                np_dtype = getattr(numpy, dtype.removeprefix("torch."))
                return _FakeTensor(self._arr.astype(np_dtype))

            def min(self) -> "_FakeTensor":
                return _FakeTensor(numpy.asarray(self._arr.min()))

            def max(self) -> "_FakeTensor":
                return _FakeTensor(numpy.asarray(self._arr.max()))

            def item(self) -> Any:
                return self._arr.item()

            def tolist(self) -> Any:
                return self._arr.tolist()

            def __getitem__(self, idx: Any) -> "_FakeTensor":
                return _FakeTensor(self._arr[idx])

            def __lt__(self, other: Any) -> "_FakeTensor":
                rhs = other._arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self._arr < rhs)

            def __ge__(self, other: Any) -> "_FakeTensor":
                rhs = other._arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self._arr >= rhs)

            def __rsub__(self, other: Any) -> "_FakeTensor":
                return _FakeTensor(other - self._arr)

        fake_torch = types.ModuleType("torch")
        cast(Any, fake_torch).int32 = "torch.int32"
        cast(Any, fake_torch).int64 = "torch.int64"
        cast(Any, fake_torch).empty = lambda shape, dtype: _FakeTensor(
            numpy.empty(shape, dtype=getattr(numpy, dtype.removeprefix("torch.")))
        )
        cast(Any, fake_torch).frombuffer = lambda buf, dtype: _FakeTensor(
            numpy.frombuffer(buf, dtype=getattr(numpy, dtype.removeprefix("torch."))).copy()
        )
        cast(Any, fake_torch).arange = lambda n, dtype: _FakeTensor(
            numpy.arange(n, dtype=getattr(numpy, dtype.removeprefix("torch.")))
        )

        saved = sys.modules.get("torch")
        sys.modules["torch"] = fake_torch
        try:
            with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
                texts = ["আমি ভালো আছি", "hi"]
                want_np = tok(
                    texts,
                    padding=True,
                    padding_side="left",
                    return_tensors="np",
                    return_offsets_mapping=True,
                )
                got_pt = tok(
                    texts,
                    padding=True,
                    padding_side="left",
                    return_tensors="pt",
                    return_offsets_mapping=True,
                )
                for key in ("input_ids", "attention_mask", "offset_mapping"):
                    self.assertEqual(got_pt[key].dtype, "torch.int64")
                    self.assertEqual(got_pt[key].tolist(), want_np[key].tolist())

                single_pt = tok("আমি ভালো", return_tensors="pt", return_offsets_mapping=True)
                self.assertEqual(single_pt["input_ids"].shape[0], 1)
                self.assertEqual(single_pt["input_ids"].tolist(), [tok("আমি ভালো")["input_ids"]])

                pair_pt = tok(
                    ["আমি ভালো", "hi"],
                    ["তুমি কেমন আছো?", "bye"],
                    max_length=12,
                    padding=True,
                    return_tensors="pt",
                    return_offsets_mapping=True,
                )
                pair_np = tok(
                    ["আমি ভালো", "hi"],
                    ["তুমি কেমন আছো?", "bye"],
                    max_length=12,
                    padding=True,
                    return_tensors="np",
                    return_offsets_mapping=True,
                )
                for key in ("input_ids", "attention_mask", "offset_mapping"):
                    self.assertEqual(pair_pt[key].tolist(), pair_np[key].tolist())

                empty_pt = tok([], padding=True, return_tensors="pt", return_offsets_mapping=True)
                self.assertEqual(empty_pt["input_ids"].shape, (0, 0))
                self.assertEqual(empty_pt["offset_mapping"].shape, (0, 0, 2))

                blank_pt = tok(
                    ["", ""],
                    add_special_tokens=False,
                    return_tensors="pt",
                    return_offsets_mapping=True,
                )
                self.assertEqual(blank_pt["input_ids"].shape, (2, 0))
                self.assertEqual(blank_pt["offset_mapping"].shape, (2, 0, 2))

                with self.assertRaisesRegex(ValueError, "needs padding"):
                    tok(["a", "আমি ভালো আছি"], return_tensors="pt")

                self.assertEqual(
                    tok.decode_batch(got_pt["input_ids"], skip_special_tokens=True),
                    [normalize(t) for t in texts],
                )
                self.assertEqual(
                    tok.decode(got_pt["input_ids"][0], skip_special_tokens=True),
                    normalize(texts[0]),
                )
                with self.assertRaises(TypeError):
                    tok.decode(_FakeTensor(numpy.array([True, False])))
                with self.assertRaises(TypeError):
                    tok.decode(_FakeTensor(numpy.array([1.0, 2.0])))
                with self.assertRaises(ValueError):
                    tok.decode(_FakeTensor(numpy.array([-1, 5], dtype=numpy.int64)))
        finally:
            if saved is None:
                del sys.modules["torch"]
            else:
                sys.modules["torch"] = saved

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_call_pytorch_real(self) -> None:
        import torch

        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            texts = ["আমি ভালো আছি", "hi"]
            out = tok(
                texts,
                padding=True,
                return_tensors="pt",
                return_offsets_mapping=True,
            )
            self.assertEqual(out["input_ids"].dtype, torch.int64)
            self.assertEqual(out["attention_mask"].dtype, torch.int64)
            self.assertEqual(out["offset_mapping"].dtype, torch.int64)
            self.assertEqual(
                tok.decode_batch(out["input_ids"], skip_special_tokens=True),
                [normalize(t) for t in texts],
            )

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
        # Warm both _tokens and _ids caches before closing.
        self.assertIn("আমি", tok.get_vocab())
        self.assertIsNotNone(tok.token_to_id("আমি"))
        self.assertEqual(tok.id_to_token(0), "<pad>")
        tok.close()
        self.assertEqual(tok.vocab_size, 262)
        for action in (
            lambda: tok.encode(cast(Any, None)),
            lambda: tok.encode_batch("not a batch"),
            lambda: tok.decode([True]),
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

with Tokenizer({str(self.path)!r}) as tok:
    assert tok.decode([GoodIdx(260)]) == "আমি"
    assert tok.decode_batch([[GoodIdx(260)], [GoodIdx(261)]]) == ["আমি", "hello"]

    # Case 1: clearing ids during decode()
    ids = []
    ids.extend([MutateOnIndex(ids.clear), 36])
    try:
        tok.decode(ids)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError when ids is cleared")

    # Case 1b: clearing ids on final element
    ids_one = []
    ids_one.append(MutateOnIndex(ids_one.clear))
    try:
        tok.decode(ids_one)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError when single-element ids is cleared")

    # Case 2: extending row2 during decode_batch()
    row2 = [36]
    batch_extend = [[MutateOnIndex(lambda: row2.extend([36] * 4096))], row2]
    try:
        tok.decode_batch(batch_extend)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError when row2 is extended")

    # Case 2b: tuple outer batch with mutable row2 extended
    row2_t = [36]
    tuple_batch = ([MutateOnIndex(lambda: row2_t.extend([36] * 4096))], row2_t)
    try:
        tok.decode_batch(tuple_batch)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError when tuple batch row2 is extended")

    # Case 3: popping batch[1] during decode_batch()
    batch_pop = []
    batch_pop.extend([[MutateOnIndex(batch_pop.pop)], [36]])
    try:
        tok.decode_batch(batch_pop)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError when batch[1] is popped")

    # Case 4: replacing batch[1] with 12345 during decode_batch()
    batch_replace = []
    def _replace():
        batch_replace[1] = 12345
    batch_replace.extend([[MutateOnIndex(_replace)], [36]])
    try:
        tok.decode_batch(batch_replace)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError when batch[1] is replaced with int")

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
                # Exercise build_int_list above the 65,536 int-cache limit.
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
                ct_huge_count = tok.count_tokens_batch([huge_text])

                self.assertEqual(fast_single, ct_single)
                self.assertEqual(fast_batch, ct_batch)
                self.assertEqual(fast_counts, ct_counts)
                self.assertEqual(fast_count_batch, ct_count_batch)
                self.assertEqual(fast_dec_single, ct_dec_single)
                self.assertEqual(fast_dec_batch, ct_dec_batch)
                self.assertEqual(fast_call, ct_call)
                self.assertEqual(fast_huge_count, ct_huge_count)
                self.assertEqual(fast_huge_count, [tok.count_tokens(huge_text)])
        finally:
            _native._FAST = saved_fast


if __name__ == "__main__":
    unittest.main()
