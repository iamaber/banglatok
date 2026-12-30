import concurrent.futures
import json
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from banglatok import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    DecodeStream,
    Tokenizer,
    normalize,
)

_BYTE_OFFSET = 4


def _stream_decode(tok: Tokenizer, ids: list[Any], *, skip_special_tokens: bool = False) -> str:
    stream = tok.decode_stream(skip_special_tokens=skip_special_tokens)
    parts = [stream.step(i) for i in ids]
    tail = stream.flush()
    if tail:
        parts.append(tail)
    return "".join(parts)


class _IndexLike:
    def __init__(self, value: int) -> None:
        self._value = value

    def __index__(self) -> int:
        return self._value


class DecodeStreamTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_model(self, name: str, spec: dict[str, Any]) -> Path:
        path = Path(self._tmp.name) / name
        path.write_text(json.dumps(spec), encoding="utf-8")
        return path

    def _assert_matches_decode(
        self,
        tok: Tokenizer,
        ids: list[Any],
        *,
        skip_special_tokens: bool = False,
    ) -> None:
        ref_err: type[BaseException] | None = None
        ref: str | None = None
        try:
            ref = tok.decode(ids, skip_special_tokens=skip_special_tokens)
        except Exception as exc:
            ref_err = type(exc)

        got_err: type[BaseException] | None = None
        got: str | None = None
        try:
            got = _stream_decode(tok, ids, skip_special_tokens=skip_special_tokens)
        except Exception as exc:
            got_err = type(exc)

        self.assertEqual(
            got_err, ref_err, f"error mismatch for ids={ids!r}, skip={skip_special_tokens}"
        )
        self.assertEqual(got, ref, f"text mismatch for ids={ids!r}, skip={skip_special_tokens}")

    def test_v3_pretrained_edge_cases(self) -> None:
        for name in ("bn-bpe-58k", "bn-bpe-28k"):
            with self.subTest(model=name), Tokenizer.from_pretrained(name) as tok:
                ami = tok.encode("ami")
                hi = tok.encode("hi")
                cases: list[tuple[list[int], bool]] = [
                    ([], False),
                    ([], True),
                    (tok.encode("আমি বাংলায় গান গাই। meetingটা ১০টায় 🙂🔥"), False),
                    ([_BYTE_OFFSET + 0x20], False),
                    ([_BYTE_OFFSET + 0x20, *ami], False),
                    ([_BYTE_OFFSET + 0x20, *tok.encode(" ami")], False),
                    ([BOS_ID, EOS_ID, PAD_ID, UNK_ID], True),
                    ([BOS_ID, *ami, EOS_ID, PAD_ID], True),
                    ([BOS_ID, _BYTE_OFFSET + 0x20, *ami, EOS_ID], True),
                    ([BOS_ID, *ami], False),
                    ([PAD_ID], False),
                    ([UNK_ID], False),
                    ([EOS_ID], False),
                    ([_BYTE_OFFSET + 0xC3, _BYTE_OFFSET + 0xA9], False),
                    ([_BYTE_OFFSET + 0xE0, _BYTE_OFFSET + 0xA6, _BYTE_OFFSET + 0x95], False),
                    (
                        [
                            _BYTE_OFFSET + 0xF0,
                            _BYTE_OFFSET + 0x9F,
                            _BYTE_OFFSET + 0x99,
                            _BYTE_OFFSET + 0x82,
                        ],
                        False,
                    ),
                    (
                        [
                            _BYTE_OFFSET + 0x20,
                            _BYTE_OFFSET + 0xF0,
                            _BYTE_OFFSET + 0x9F,
                            _BYTE_OFFSET + 0x99,
                            _BYTE_OFFSET + 0x82,
                        ],
                        False,
                    ),
                    (
                        [
                            BOS_ID,
                            _BYTE_OFFSET + 0xF0,
                            _BYTE_OFFSET + 0x9F,
                            PAD_ID,
                            _BYTE_OFFSET + 0x99,
                            _BYTE_OFFSET + 0x82,
                            *hi,
                            EOS_ID,
                        ],
                        True,
                    ),
                    ([_BYTE_OFFSET + 0xFF], False),
                    ([_BYTE_OFFSET + 0x80], False),
                    ([_BYTE_OFFSET + 0xC0, _BYTE_OFFSET + 0xAF], False),
                    ([_BYTE_OFFSET + 0xED, _BYTE_OFFSET + 0xA0, _BYTE_OFFSET + 0x80], False),
                    (
                        [
                            _BYTE_OFFSET + 0xF4,
                            _BYTE_OFFSET + 0x90,
                            _BYTE_OFFSET + 0x80,
                            _BYTE_OFFSET + 0x80,
                        ],
                        False,
                    ),
                    ([_BYTE_OFFSET + 0xF0, _BYTE_OFFSET + 0x9F], False),
                    ([_BYTE_OFFSET + 0xF0, _BYTE_OFFSET + 0x41], False),
                    ([_BYTE_OFFSET + 0xF0, _BYTE_OFFSET + 0xF0], False),
                    ([_BYTE_OFFSET + 0xF0, hi[0]], False),
                    ([_BYTE_OFFSET + 0xF0, BOS_ID, hi[0]], True),
                ]
                for ids, skip in cases:
                    with self.subTest(ids=ids, skip=skip):
                        self._assert_matches_decode(tok, ids, skip_special_tokens=skip)

                # Verify incremental buffering yields empty string until UTF-8 completes.
                stream = DecodeStream(tok, skip_special_tokens=True)
                self.assertEqual(stream.step(BOS_ID), "")
                self.assertEqual(stream.step(_BYTE_OFFSET + 0xF0), "")
                self.assertEqual(stream.step(_BYTE_OFFSET + 0x9F), "")
                self.assertEqual(stream.step(PAD_ID), "")
                self.assertEqual(stream.step(_BYTE_OFFSET + 0x99), "")
                self.assertEqual(stream.step(_BYTE_OFFSET + 0x82), "🙂")
                self.assertEqual(stream.flush(), "")

    def test_v3_double_leading_space_and_literal_space_piece(self) -> None:
        path = self._write_model(
            "v3_spaces.json",
            {
                "version": 3,
                "algorithm": "bpe",
                "normalization": "nfc-whitespace-v1",
                "pre_tokenizer": "leadspace",
                "stage1_merges": 0,
                "pieces": [
                    {"text": " ", "score": 0.0},
                    {"text": "a", "score": 0.0},
                    {"text": "b", "score": 0.0},
                    {"text": "  ", "score": 0.0},
                    {"text": "  a", "score": 0.0},
                    {"text": " b", "score": 0.0},
                ],
                "merges": [
                    {"left": 0, "right": 0, "result": 3},
                    {"left": 3, "right": 1, "result": 4},
                    {"left": 0, "right": 2, "result": 5},
                ],
            },
        )
        with Tokenizer(path) as tok:
            # Byte token 4 + 0x20 is named "<0x20>" in _vocabulary() when " " is a piece,
            # so streaming must decode it directly as " ".
            self.assertEqual(tok.id_to_token(_BYTE_OFFSET + 0x20), "<0x20>")
            for ids in (
                [260],
                [264],
                [264, 265],
                [_BYTE_OFFSET + 0x20, 265],
                [265, _BYTE_OFFSET + 0x20, 260],
                [BOS_ID, 264, 265],
            ):
                self._assert_matches_decode(tok, ids, skip_special_tokens=True)
            self.assertEqual(_stream_decode(tok, [264]), " a")
            self.assertEqual(_stream_decode(tok, [_BYTE_OFFSET + 0x20, 265]), " b")

    def test_v1_bpe_and_unigram_do_not_strip_leading_space(self) -> None:
        bpe_path = self._write_model(
            "v1_bpe.json",
            {
                "version": 1,
                "algorithm": "bpe",
                "normalization": "nfc-whitespace-v1",
                "pieces": [
                    {"text": " ", "score": 0.0},
                    {"text": "a", "score": 0.0},
                    {"text": "m", "score": 0.0},
                    {"text": "i", "score": 0.0},
                    {"text": "b", "score": 0.0},
                    {"text": "n", "score": 0.0},
                    {"text": " a", "score": 0.0},
                    {"text": " am", "score": 0.0},
                    {"text": " ami", "score": 0.0},
                    {"text": " b", "score": 0.0},
                    {"text": " ba", "score": 0.0},
                    {"text": " ban", "score": 0.0},
                ],
                "merges": [
                    {"left": 0, "right": 1, "result": 6},
                    {"left": 6, "right": 2, "result": 7},
                    {"left": 7, "right": 3, "result": 8},
                    {"left": 0, "right": 4, "result": 9},
                    {"left": 9, "right": 1, "result": 10},
                    {"left": 10, "right": 5, "result": 11},
                ],
            },
        )
        unigram_path = self._write_model(
            "v1_unigram.json",
            {
                "version": 1,
                "algorithm": "unigram",
                "normalization": "nfc-whitespace-v1",
                "pieces": [
                    {"text": " ▁ami", "score": -1.0},
                    {"text": "▁বাংলা", "score": -1.0},
                ],
            },
        )
        with Tokenizer(bpe_path) as bpe:
            self._assert_matches_decode(bpe, [268, 271])
            self.assertEqual(_stream_decode(bpe, [268, 271]), " ami ban")
            self._assert_matches_decode(bpe, [BOS_ID, 268], skip_special_tokens=True)
        with Tokenizer(unigram_path) as uni:
            self._assert_matches_decode(uni, [260, 261])
            self.assertEqual(_stream_decode(uni, [260, 261]), " ▁ami▁বাংলা")
            self._assert_matches_decode(uni, [_BYTE_OFFSET + 0x20, 261], skip_special_tokens=True)

    def test_v2_space_fusion_pieces_and_bytes(self) -> None:
        path = self._write_model(
            "v2_fused.json",
            {
                "version": 2,
                "algorithm": "bpe",
                "normalization": "nfc-whitespace-v1",
                "pieces": [
                    {"text": "a", "score": 0.0},
                    {"text": "m", "score": 0.0},
                    {"text": "i", "score": 0.0},
                    {"text": "am", "score": 0.0},
                    {"text": "ami", "score": 0.0},
                ],
                "merges": [
                    {"left": 0, "right": 1, "result": 3},
                    {"left": 3, "right": 2, "result": 4},
                ],
                "space_fusion": [
                    264,  # fused("ami") -> ID 265
                    _BYTE_OFFSET + 0x41,  # fused('A') -> ID 266
                    _BYTE_OFFSET + 0xF0,  # fused(0xF0) -> ID 267
                ],
            },
        )
        with Tokenizer(path) as tok:
            cases: list[tuple[list[int], bool]] = [
                ([265], False),
                ([265, 264], False),
                ([266], False),
                ([266, 265], False),
                (
                    [267, _BYTE_OFFSET + 0x9F, _BYTE_OFFSET + 0x99, _BYTE_OFFSET + 0x82],
                    False,
                ),
                (
                    [
                        267,
                        _BYTE_OFFSET + 0x9F,
                        BOS_ID,
                        _BYTE_OFFSET + 0x99,
                        _BYTE_OFFSET + 0x82,
                    ],
                    True,
                ),
                ([267], False),
                ([267, _BYTE_OFFSET + 0x41], False),
                ([_BYTE_OFFSET + 0xF0, 265], False),
                ([_BYTE_OFFSET + 0xF0, 266], False),
                ([_BYTE_OFFSET + 0xF0, 267], False),
            ]
            for ids, skip in cases:
                with self.subTest(ids=ids, skip=skip):
                    self._assert_matches_decode(tok, ids, skip_special_tokens=skip)

            stream = tok.decode_stream(skip_special_tokens=True)
            self.assertEqual(stream.step(267), " ")
            self.assertEqual(stream.step(_BYTE_OFFSET + 0x9F), "")
            self.assertEqual(stream.step(PAD_ID), "")
            self.assertEqual(stream.step(_BYTE_OFFSET + 0x99), "")
            self.assertEqual(stream.step(_BYTE_OFFSET + 0x82), "🙂")
            self.assertEqual(stream.flush(), "")

    def test_v2_space_fusion_invalid_utf8_lead_byte(self) -> None:
        path = self._write_model(
            "v2_fused_bad.json",
            {
                "version": 2,
                "algorithm": "bpe",
                "normalization": "nfc-whitespace-v1",
                "pieces": [{"text": "a", "score": 0.0}],
                "space_fusion": [_BYTE_OFFSET + 0xFF],
            },
        )
        with Tokenizer(path) as tok:
            self._assert_matches_decode(tok, [261])

    def test_reset_and_error_state(self) -> None:
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            ami = tok.encode("ami")
            stream = tok.decode_stream(skip_special_tokens=True)

            # Leading space stripped on first run and again after reset.
            self.assertEqual("".join(stream.step(i) for i in ami) + stream.flush(), "ami")
            stream.reset()
            self.assertEqual("".join(stream.step(i) for i in ami) + stream.flush(), "ami")

            # Standalone invalid byte does not leave dirty state.
            stream.reset()
            with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
                stream.step(_BYTE_OFFSET + 0xFF)
            self.assertEqual(stream.flush(), "")
            self.assertEqual("".join(stream.step(i) for i in ami), "ami")

            # Truncated sequence followed by bad byte leaves truncated buffer until reset.
            stream.reset()
            self.assertEqual(stream.step(_BYTE_OFFSET + 0xF0), "")
            with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
                stream.step(_BYTE_OFFSET + 0x41)
            with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
                stream.flush()
            stream.reset()
            self.assertEqual(stream.flush(), "")

    def test_invalid_ids_types_and_index_scalars(self) -> None:
        with Tokenizer.from_pretrained("bn-bpe-28k") as tok:
            stream = tok.decode_stream()
            for bad_id in (-1, tok.vocab_size, 2**100):
                with self.assertRaisesRegex(ValueError, "invalid or reserved token ID"):
                    stream.step(bad_id)
            for bad_type in (True, False, 300.0, "300", None, b"a"):
                with self.assertRaisesRegex(TypeError, "token IDs must be integers"):
                    stream.step(cast(Any, bad_type))

            ids = tok.encode("আমি বাংলা")
            self.assertEqual(
                "".join(stream.step(_IndexLike(i)) for i in ids) + stream.flush(),
                normalize("আমি বাংলা"),
            )

            try:
                import numpy as np
            except ImportError:
                np = None
            if np is not None:
                for dtype in (np.int64, np.int32, np.uint32, np.uint64):
                    stream.reset()
                    got = "".join(stream.step(dtype(i)) for i in ids) + stream.flush()
                    self.assertEqual(got, normalize("আমি বাংলা"))
                with self.assertRaisesRegex(TypeError, "token IDs must be integers"):
                    stream.step(cast(Any, np.bool_(True)))

    def test_closed_tokenizer_and_concurrent_init(self) -> None:
        tok = Tokenizer.from_pretrained("bn-bpe-28k")
        ids = tok.encode("আমি ভালো আছি")
        stream = tok.decode_stream()
        tok.close()
        with self.assertRaisesRegex(RuntimeError, "tokenizer is closed"):
            tok.decode_stream()
        with self.assertRaisesRegex(RuntimeError, "tokenizer is closed"):
            DecodeStream(tok)
        # Already-constructed stream uses its own vocab snapshot.
        self.assertEqual(
            "".join(stream.step(i) for i in ids) + stream.flush(),
            normalize("আমি ভালো আছি"),
        )

        with Tokenizer.from_pretrained("bn-bpe-28k") as shared:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(_stream_decode, shared, ids) for _ in range(8)]
                for future in futures:
                    self.assertEqual(future.result(), normalize("আমি ভালো আছি"))

    def test_randomized_equivalence_with_decode(self) -> None:
        rng = random.Random(20261230)
        for name in ("bn-bpe-58k", "bn-bpe-28k"):
            with self.subTest(model=name), Tokenizer.from_pretrained(name) as tok:
                vocab_size = tok.vocab_size
                for _ in range(250):
                    length = rng.randint(0, 24)
                    ids: list[int] = []
                    for _ in range(length):
                        kind = rng.random()
                        if kind < 0.15:
                            ids.append(rng.randint(0, 3))
                        elif kind < 0.45:
                            ids.append(_BYTE_OFFSET + rng.randint(0, 255))
                        else:
                            ids.append(rng.randint(260, vocab_size - 1))
                    for skip in (False, True):
                        self._assert_matches_decode(tok, ids, skip_special_tokens=skip)


if __name__ == "__main__":
    unittest.main()
