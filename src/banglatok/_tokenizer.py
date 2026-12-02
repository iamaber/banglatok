"""Small, typed Python interface; all text processing stays in Go."""

import importlib
import os
import threading
from array import array
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal, cast, overload

from ._hf import _PIECE_OFFSET, tokenizer_config, tokenizer_json
from ._native import _MAX_PAYLOAD, NativeHandle
from ._native import normalize as _normalize
from ._native import threads as _threads

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SPECIAL_TOKENS = {PAD_ID: "<pad>", UNK_ID: "<unk>", BOS_ID: "<s>", EOS_ID: "</s>"}

_BYTE_OFFSET = 4
_SPACE_ID = _BYTE_OFFSET + 0x20

DEFAULT_MODEL = "bn-bpe-58k"
_PRETRAINED = os.path.join(os.path.dirname(__file__), "pretrained")


def _pack_ids(ids: Sequence[int]) -> "array[int]":
    values = ids if type(ids) is list else list(ids)
    if any(type(value) is not int for value in values):
        raise TypeError("token IDs must be integers")
    try:
        return array("I", values)
    except OverflowError:
        raise ValueError("invalid or reserved token ID") from None


def _text(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("text must be a string")
    return value


def _utf8(texts: Iterable[str]) -> tuple[bytes, "array[int]"]:
    """One UTF-8 payload for a batch, with each text's byte length."""
    items = cast(list[str], texts) if type(texts) is list else list(texts)
    try:
        encoded = list(map(str.encode, items))
    except (TypeError, UnicodeEncodeError):
        encoded = None
    if encoded is None:
        # Raise for the first invalid text, exactly as encoding one by one does.
        for text in items:
            _text(text).encode("utf-8")
        raise TypeError("texts must be strings")
    data = b"".join(encoded)
    return data, array("I", map(len, encoded))


def _padded_lists(
    ids: memoryview, rows: "array[int]", *, left_pad: bool = False
) -> tuple[list[list[int]], list[list[int]]]:
    width = len(ids) // len(rows) if rows else 0
    if not width:
        return [[] for _ in rows], [[] for _ in rows]
    if left_pad:
        pattern = [0] * width + [1] * width
        mask = [pattern[n : width + n] for n in rows]
    else:
        pattern = [1] * width + [0] * width
        mask = [pattern[width - n : 2 * width - n] for n in rows]
    return cast(list[list[int]], ids.cast("B").cast("I", (len(rows), width)).tolist()), mask


def _padded_lists_left(
    ids: memoryview, rows: "array[int]"
) -> tuple[list[list[int]], list[list[int]]]:
    return _padded_lists(ids, rows, left_pad=True)


def _id_lists(ids: memoryview, rows: "array[int]") -> list[list[int]]:
    flat = ids.tolist()
    batch = []
    start = 0
    for n in rows:
        end = start + n
        batch.append(flat[start:end])
        start = end
    return batch


def _ragged_lists(ids: memoryview, rows: "array[int]") -> tuple[list[list[int]], list[list[int]]]:
    return _id_lists(ids, rows), [[1] * n for n in rows]


def _arrays(
    np: Any, padded: bool, left_pad: bool = False
) -> Callable[[memoryview, "array[int]"], tuple[Any, Any]]:
    def build(ids: memoryview, rows: "array[int]") -> tuple[Any, Any]:
        lengths = np.frombuffer(rows, dtype=np.uint32)
        if not padded and len(rows) and lengths.min() != lengths.max():
            raise ValueError("return_tensors='np' needs padding when sequence lengths differ")
        width = len(ids) // len(rows) if rows else 0
        values = np.frombuffer(ids, dtype=np.uint32).reshape(len(rows), width)
        if left_pad:
            mask = np.arange(width, dtype=np.uint32) >= (width - lengths[:, None])
        else:
            mask = np.arange(width, dtype=np.uint32) < lengths[:, None]
        return values.astype(np.int64), mask.astype(np.int64)

    return build


def _utf8_seq_len(lead: int) -> int:
    if lead < 0x80:
        return 1
    if lead < 0xE0:
        return 2
    if lead < 0xF0:
        return 3
    return 4


def _sequence_offsets(
    ids: Sequence[int],
    tokens: list[str],
    base: int,
    fusion: list[int],
    *,
    strip_leading_space: bool = False,
) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    pos = 0
    pending_count = 0
    pending_expected = 0
    pending_space_start: int | None = None
    first_text_seen = False

    def flush_pending() -> None:
        nonlocal pos, pending_count, pending_expected, pending_space_start
        if pending_count:
            if pending_space_start is not None:
                offsets.append((pending_space_start, pos + 1))
                offsets.extend([(pos, pos + 1)] * (pending_count - 1))
                pending_space_start = None
            else:
                offsets.extend([(pos, pos + 1)] * pending_count)
            pos += 1
            pending_count = 0
            pending_expected = 0

    for idx, token_id in enumerate(ids):
        if token_id < _BYTE_OFFSET:
            flush_pending()
            offsets.append((0, 0))
            continue
        if token_id < _PIECE_OFFSET:
            byte = token_id - _BYTE_OFFSET
            if not first_text_seen:
                first_text_seen = True
                if strip_leading_space and byte == 0x20:
                    has_next = any(tid >= _BYTE_OFFSET for tid in ids[idx + 1 :])
                    offsets.append((0, 1) if has_next else (0, 0))
                    continue
            if byte < 0x80:
                flush_pending()
                offsets.append((pos, pos + 1))
                pos += 1
            elif pending_count == 0 or (byte & 0xC0) != 0x80:
                flush_pending()
                pending_count = 1
                pending_expected = _utf8_seq_len(byte)
                if pending_count >= pending_expected:
                    flush_pending()
            else:
                pending_count += 1
                if pending_count >= pending_expected:
                    flush_pending()
            continue
        flush_pending()
        if token_id < base:
            tok_text = tokens[token_id]
            span = len(tok_text)
            if not first_text_seen and span > 0:
                first_text_seen = True
                if strip_leading_space and tok_text[0] == " ":
                    span -= 1
                    if span == 0:
                        has_next = any(tid >= _BYTE_OFFSET for tid in ids[idx + 1 :])
                        offsets.append((0, 1) if has_next else (0, 0))
                        continue
            offsets.append((pos, pos + span))
            pos += span
            continue
        first_text_seen = True
        fused_base = fusion[token_id - base]
        if fused_base >= _PIECE_OFFSET:
            span = len(tokens[token_id])
            offsets.append((pos, pos + span))
            pos += span
        else:
            byte = fused_base - _BYTE_OFFSET
            if byte < 0x80:
                offsets.append((pos, pos + 2))
                pos += 2
            else:
                pending_space_start = pos
                pos += 1
                pending_count = 1
                pending_expected = _utf8_seq_len(byte)
                if pending_count >= pending_expected:
                    flush_pending()
    flush_pending()
    return offsets


def _truncate_pair(a: list[int], b: list[int], budget: int) -> tuple[list[int], list[int]]:
    excess = len(a) + len(b) - budget
    if excess <= 0:
        return a, b
    la, lb = len(a), len(b)
    if la > lb:
        take = min(excess, la - lb)
        la -= take
        excess -= take
    elif lb > la:
        take = min(excess, lb - la)
        lb -= take
        excess -= take
    if excess > 0:
        half = excess // 2
        la -= half + (excess & 1)
        lb -= half
    return a[:la], b[:lb]


def normalize(text: str) -> str:
    """Apply the model's NFC and whitespace normalization in Go."""
    return _normalize(_text(text))


def available_models() -> list[str]:
    """Names accepted by :meth:`Tokenizer.from_pretrained`, bundled in the wheel."""
    names: set[str] = set()
    for name in os.listdir(_PRETRAINED):
        if name.endswith(".json"):
            names.add(name.removesuffix(".json"))
        elif name.endswith(".bntok"):
            names.add(name.removesuffix(".bntok"))
    return sorted(names)


class Tokenizer:
    """Load a Go JSON model once; reuse it for single or batch encoding.

    Concurrent encode/decode calls are supported. Close only after concurrent
    work has finished. Prefer a context manager for deterministic native cleanup.
    """

    def __init__(self, model_path: str | os.PathLike[str]) -> None:
        path = os.fspath(model_path)
        if not isinstance(path, str) or "\0" in path:
            raise ValueError("model_path must be a string path without NUL characters")
        self._native = NativeHandle(path)
        self._vocab_lock = threading.Lock()
        self._tokens: list[str] | None = None
        self._fusion: list[int] | None = None
        self._ids: dict[str, int] | None = None

    @classmethod
    def from_pretrained(cls, name: str = DEFAULT_MODEL) -> "Tokenizer":
        """Load a model bundled with the package; no network access is used."""
        names = available_models()
        if name not in names:
            raise ValueError(f"unknown model {name!r}; available: {', '.join(names)}")
        # A JSON model uses its .bntok sidecar only when the sidecar matches it.
        source = os.path.join(_PRETRAINED, f"{name}.json")
        if os.path.isfile(source):
            return cls(source)
        return cls(os.path.join(_PRETRAINED, f"{name}.bntok"))

    @property
    def vocab_size(self) -> int:
        """Total ID space: reserved controls, byte fallback, pieces and fused IDs."""
        return self._native.vocab_size

    @property
    def algorithm(self) -> str:
        """``"bpe"`` or ``"unigram"``."""
        return self._native.algorithm

    @property
    def closed(self) -> bool:
        return self._native.closed

    def encode(self, text: str) -> list[int]:
        """Encode one text into token IDs, without control IDs."""
        return self._native.encode_one(text)

    def encode_batch(
        self, texts: Sequence[str], *, num_threads: int | None = None
    ) -> list[list[int]]:
        """Encode a batch in one native call, preserving input order.

        Large batches are split across ``num_threads`` workers; the default is
        ``BANGLATOK_NUM_THREADS`` or every CPU. IDs never depend on it.
        """
        return self._native.encode_rows(*self._batch(texts, num_threads), _id_lists)

    def _batch(
        self, texts: Sequence[str], num_threads: int | None
    ) -> tuple[bytes, "array[int]", int]:
        """Validate a batch and return its UTF-8 payload, row lengths and worker count."""
        self._native.check_open()
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not a single string")
        threads = _threads(num_threads)
        data, lengths = _utf8(texts)
        return data, lengths, threads

    def count_tokens(self, text: str) -> int:
        """Return ``len(encode(text))`` without building the ID list."""
        return self._native.count(text)

    def count_tokens_batch(
        self, texts: Sequence[str], *, num_threads: int | None = None
    ) -> list[int]:
        """Count tokens for a batch in one native call, without materializing IDs."""
        return self._native.count_rows(*self._batch(texts, num_threads))

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decode IDs to normalized text. Control IDs raise unless skipped."""
        self._native.check_open()
        packed = _pack_ids(ids)
        return self._native.decode_rows(
            packed,
            array("I", [len(packed)]),
            skip_special=bool(skip_special_tokens),
            threads=1,
        )[0]

    def decode_batch(
        self,
        batch: Sequence[Sequence[int]],
        *,
        skip_special_tokens: bool = False,
        num_threads: int | None = None,
    ) -> list[str]:
        """Decode a batch of ID sequences in one native call, preserving input order."""
        self._native.check_open()
        if isinstance(batch, (str, bytes)):
            raise TypeError("batch must be a sequence of token ID sequences")
        threads = _threads(num_threads)
        flat = array("I")
        lengths = array("I")
        for row in batch:
            packed = _pack_ids(row)
            flat.extend(packed)
            lengths.append(len(packed))
        if not lengths:
            return []
        return self._native.decode_rows(
            flat,
            lengths,
            skip_special=bool(skip_special_tokens),
            threads=threads,
        )

    def tokenize(self, text: str) -> list[str]:
        """Return token strings for ``encode(text)``; see :meth:`id_to_token`."""
        tokens = self._vocabulary()
        return [tokens[i] for i in self.encode(text)]

    def id_to_token(self, token_id: int) -> str:
        """Token text for an ID.

        Learned pieces are their text, fused IDs are ``" "`` plus their piece,
        the space byte is ``" "``, other fallback bytes are ``"<0xNN>"`` and
        control IDs are ``<pad>``, ``<unk>``, ``<s>`` and ``</s>``.
        """
        if type(token_id) is not int:
            raise TypeError("token ID must be an integer")
        tokens = self._vocabulary()
        if not 0 <= token_id < len(tokens):
            raise ValueError(f"token ID {token_id} is outside 0..{len(tokens) - 1}")
        return tokens[token_id]

    def token_to_id(self, token: str) -> int | None:
        """Inverse of :meth:`id_to_token`; learned pieces win over byte names."""
        return self._token_ids().get(_text(token))

    def get_vocab(self) -> dict[str, int]:
        """Mapping from token text to ID for every ID."""
        return dict(self._token_ids())

    def save_huggingface(self, directory: str | os.PathLike[str]) -> None:
        """Write ``tokenizer.json`` and ``tokenizer_config.json`` for Hugging Face.

        Load the directory with ``transformers.AutoTokenizer.from_pretrained`` or
        ``tokenizers.Tokenizer.from_file``; IDs and decoded text match this
        tokenizer. Only BPE models can be exported. With ``tokenizers`` alone, set
        ``encode_special_tokens = True`` so literal ``<s>`` text is not a control
        token; ``transformers`` does this from the saved configuration.
        """
        from pathlib import Path

        if self.algorithm != "bpe":
            raise ValueError("Hugging Face export supports BPE models only")
        _, fusion = self._native.vocabulary()
        document = tokenizer_json(
            self._vocabulary(),
            self._native.merges(),
            fusion,
            version=self._native.version,
            pre_tokenizer=self._native.pre_tokenizer,
            stage1_merges=self._native.stage1_merges,
        )
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / "tokenizer.json").write_text(document, encoding="utf-8")
        (target / "tokenizer_config.json").write_text(tokenizer_config(), encoding="utf-8")

    # str is itself a Sequence[str]; this overload wins because it is listed first,
    # matching the runtime isinstance(texts, str) check.
    @overload
    def __call__(  # type: ignore[overload-overlap]
        self,
        texts: str,
        text_pair: str | None = None,
        *,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        padding: bool | Literal["longest", "max_length"] = False,
        padding_side: Literal["right", "left"] = "right",
        num_threads: int | None = None,
        return_tensors: None = None,
        return_offsets_mapping: Literal[False] = False,
    ) -> dict[str, list[int]]: ...

    @overload
    def __call__(
        self,
        texts: Sequence[str],
        text_pair: Sequence[str] | None = None,
        *,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        padding: bool | Literal["longest", "max_length"] = False,
        padding_side: Literal["right", "left"] = "right",
        num_threads: int | None = None,
        return_tensors: None = None,
        return_offsets_mapping: Literal[False] = False,
    ) -> dict[str, list[list[int]]]: ...

    @overload
    def __call__(
        self,
        texts: str | Sequence[str],
        text_pair: str | Sequence[str] | None = None,
        *,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        padding: bool | Literal["longest", "max_length"] = False,
        padding_side: Literal["right", "left"] = "right",
        num_threads: int | None = None,
        return_tensors: Literal["np"] | None = None,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]: ...

    def __call__(
        self,
        texts: str | Sequence[str],
        text_pair: str | Sequence[str] | None = None,
        *,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        padding: bool | Literal["longest", "max_length"] = False,
        padding_side: Literal["right", "left"] = "right",
        num_threads: int | None = None,
        return_tensors: Literal["np"] | None = None,
        return_offsets_mapping: bool = False,
    ) -> dict[str, list[int]] | dict[str, list[list[int]]] | dict[str, Any]:
        """Prepare encoder/decoder inputs: ``input_ids``, ``attention_mask``, and optional
        ``offset_mapping``.

        ``text_pair`` encodes pairs as ``<s> A </s> </s> B </s>`` when
        ``add_special_tokens`` is true (longest-first truncation when
        ``max_length`` is set). ``padding`` pads with ``<pad>`` on the
        ``padding_side`` (``"right"`` or ``"left"``). ``num_threads`` is as for
        :meth:`encode_batch`. ``return_tensors="np"`` returns int64 NumPy arrays.
        ``return_offsets_mapping=True`` includes ``offset_mapping`` with
        ``(start, end)`` character spans in normalized text (``(0, 0)`` for
        control and pad tokens).
        """
        single = isinstance(texts, str)
        if padding not in (False, True, "longest", "max_length"):
            raise ValueError("padding must be False, True, 'longest' or 'max_length'")
        if padding_side not in ("right", "left"):
            raise ValueError("padding_side must be 'right' or 'left'")
        special = bool(add_special_tokens)
        min_len = (4 if text_pair is not None else 2) if special else 1
        if max_length is not None and (type(max_length) is not int or max_length < min_len):
            raise ValueError("max_length is too small")
        if padding == "max_length" and max_length is None:
            raise ValueError("padding='max_length' requires max_length")
        if return_tensors not in (None, "np"):
            raise ValueError("return_tensors must be None or 'np'")
        numpy: Any = None
        if return_tensors == "np":
            try:
                numpy = importlib.import_module("numpy")
            except ImportError:
                raise ImportError("return_tensors='np' requires NumPy: pip install numpy") from None
        left_pad = padding_side == "left"
        if text_pair is not None:
            return self._call_pairs(
                texts,
                text_pair,
                single=single,
                special=special,
                max_length=max_length,
                padding=padding,
                left_pad=left_pad,
                num_threads=num_threads,
                numpy=numpy,
                return_offsets=bool(return_offsets_mapping),
            )
        width = 0
        if padding == "max_length":
            width = max_length or 0
        elif padding:
            width = -1
        build: Callable[[memoryview, array[int]], tuple[Any, Any]]
        if numpy is not None:
            build = _arrays(numpy, padded=width != 0, left_pad=left_pad)
        elif width:
            build = _padded_lists_left if left_pad else _padded_lists
        else:
            build = _ragged_lists
        input_ids, attention_mask = self._native.encode_rows(
            *self._batch([texts] if single else texts, num_threads),  # type: ignore[list-item]
            build,
            max_length=max_length or 0,
            special=special,
            left_pad=left_pad,
            width=width,
        )
        result: dict[str, Any]
        if single and numpy is None:
            result = {"input_ids": input_ids[0], "attention_mask": attention_mask[0]}
        else:
            result = {"input_ids": input_ids, "attention_mask": attention_mask}
        if return_offsets_mapping:
            tokens, fusion = self._vocab_and_fusion()
            base = len(tokens) - len(fusion)
            strip_space = self._native.version == 3
            if numpy is not None:
                rows_list = input_ids.tolist()
                offsets_batch = [
                    _sequence_offsets(row, tokens, base, fusion, strip_leading_space=strip_space)
                    for row in rows_list
                ]
                result["offset_mapping"] = numpy.asarray(offsets_batch, dtype=numpy.int64).reshape(
                    *input_ids.shape, 2
                )
            elif single:
                result["offset_mapping"] = _sequence_offsets(
                    result["input_ids"], tokens, base, fusion, strip_leading_space=strip_space
                )
            else:
                result["offset_mapping"] = [
                    _sequence_offsets(row, tokens, base, fusion, strip_leading_space=strip_space)
                    for row in input_ids
                ]
        return result

    def _call_pairs(
        self,
        texts: str | Sequence[str],
        text_pair: str | Sequence[str],
        *,
        single: bool,
        special: bool,
        max_length: int | None,
        padding: bool | Literal["longest", "max_length"],
        left_pad: bool,
        num_threads: int | None,
        numpy: Any,
        return_offsets: bool,
    ) -> dict[str, Any]:
        self._native.check_open()
        if single:
            if not isinstance(text_pair, str):
                raise TypeError("text_pair must be a string when texts is a string")
            first_list = [cast(str, texts)]
            second_list = [text_pair]
        else:
            if isinstance(texts, (str, bytes)) or isinstance(text_pair, (str, bytes)):
                raise TypeError("texts and text_pair must be sequences of strings")
            first_list = list(texts)
            second_list = list(text_pair)
            if len(first_list) != len(second_list):
                raise ValueError("texts and text_pair must have the same length")
        count = len(first_list)
        _threads(num_threads)
        reserve = 4 if special else 0
        if not count:
            first_ids: list[list[int]] = []
            second_ids: list[list[int]] = []
        elif max_length is not None:
            budget = max_length - reserve
            if budget == 0:
                self._batch(first_list + second_list, num_threads)
                first_ids = [[] for _ in range(count)]
                second_ids = [[] for _ in range(count)]
            else:
                encoded = self._native.encode_rows(
                    *self._batch(first_list + second_list, num_threads),
                    _id_lists,
                    max_length=budget,
                )
                first_ids = encoded[:count]
                second_ids = encoded[count:]
        else:
            encoded = self.encode_batch(first_list + second_list, num_threads=num_threads)
            first_ids = encoded[:count]
            second_ids = encoded[count:]
        rows_ids: list[list[int]] = []
        rows_offsets: list[list[tuple[int, int]]] = []
        tokens: list[str] = []
        fusion: list[int] = []
        base = 0
        if return_offsets:
            tokens, fusion = self._vocab_and_fusion()
            base = len(tokens) - len(fusion)
        for a, b in zip(first_ids, second_ids, strict=True):
            if max_length is not None:
                a, b = _truncate_pair(a, b, max_length - reserve)
            if special:
                row = [BOS_ID, *a, EOS_ID, EOS_ID, *b, EOS_ID]
            else:
                row = [*a, *b]
            rows_ids.append(row)
            if return_offsets:
                strip_space = self._native.version == 3
                oa = _sequence_offsets(a, tokens, base, fusion, strip_leading_space=strip_space)
                ob = _sequence_offsets(b, tokens, base, fusion, strip_leading_space=strip_space)
                if special:
                    rows_offsets.append([(0, 0), *oa, (0, 0), (0, 0), *ob, (0, 0)])
                else:
                    rows_offsets.append([*oa, *ob])
        width = 0
        if padding == "max_length":
            width = max_length or 0
        elif padding:
            width = max(map(len, rows_ids), default=0)
        if width and count and width > _MAX_PAYLOAD // count:
            raise MemoryError("encoded batch is too large")
        padded_ids: list[list[int]] = []
        padded_mask: list[list[int]] = []
        padded_offsets: list[list[tuple[int, int]]] = []
        for i, row in enumerate(rows_ids):
            pad = max(0, width - len(row)) if width else 0
            if left_pad:
                padded_ids.append([PAD_ID] * pad + row)
                padded_mask.append([0] * pad + [1] * len(row))
                if return_offsets:
                    padded_offsets.append([(0, 0)] * pad + rows_offsets[i])
            else:
                padded_ids.append(row + [PAD_ID] * pad)
                padded_mask.append([1] * len(row) + [0] * pad)
                if return_offsets:
                    padded_offsets.append(rows_offsets[i] + [(0, 0)] * pad)
        result: dict[str, Any]
        if numpy is not None:
            if not width and len(padded_ids) and len({len(r) for r in padded_ids}) > 1:
                raise ValueError("return_tensors='np' needs padding when sequence lengths differ")
            w = len(padded_ids[0]) if padded_ids else 0
            result = {
                "input_ids": (
                    numpy.asarray(padded_ids, dtype=numpy.int64)
                    if padded_ids
                    else numpy.empty((0, w), dtype=numpy.int64)
                ),
                "attention_mask": (
                    numpy.asarray(padded_mask, dtype=numpy.int64)
                    if padded_mask
                    else numpy.empty((0, w), dtype=numpy.int64)
                ),
            }
            if return_offsets:
                result["offset_mapping"] = numpy.asarray(padded_offsets, dtype=numpy.int64).reshape(
                    len(padded_ids), w, 2
                )
            return result
        if single:
            result = {"input_ids": padded_ids[0], "attention_mask": padded_mask[0]}
            if return_offsets:
                result["offset_mapping"] = padded_offsets[0]
            return result
        result = {"input_ids": padded_ids, "attention_mask": padded_mask}
        if return_offsets:
            result["offset_mapping"] = padded_offsets
        return result

    def _vocab_and_fusion(self) -> tuple[list[str], list[int]]:
        tokens = self._vocabulary()
        assert self._fusion is not None
        return tokens, self._fusion

    def _vocabulary(self) -> list[str]:
        self._native.check_open()
        tokens = self._tokens
        if tokens is None:
            with self._vocab_lock:
                tokens = self._tokens
                if tokens is None:
                    pieces, fusion = self._native.vocabulary()
                    tokens = [SPECIAL_TOKENS[i] for i in range(_BYTE_OFFSET)]
                    tokens += [f"<0x{b:02X}>" for b in range(256)]
                    if self._native.version != 3 or " " not in pieces:
                        tokens[_SPACE_ID] = " "
                    tokens += pieces
                    tokens += [" " + tokens[base] for base in fusion]
                    if len(tokens) != self.vocab_size:
                        raise RuntimeError("native vocabulary size mismatch")
                    self._fusion = fusion
                    self._tokens = tokens
        return tokens

    def _token_ids(self) -> dict[str, int]:
        ids = self._ids
        if ids is None:
            tokens = self._vocabulary()
            with self._vocab_lock:
                ids = self._ids
                if ids is None:
                    ids = {text: i for i, text in enumerate(tokens[:_PIECE_OFFSET])}
                    ids.update(
                        {text: i for i, text in enumerate(tokens[_PIECE_OFFSET:], _PIECE_OFFSET)}
                    )
                    self._ids = ids
        return ids

    def close(self) -> None:
        """Release the native model; repeated close calls are harmless."""
        self._native.close()

    def __enter__(self) -> "Tokenizer":
        self._native.check_open()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else f"{self.algorithm}, vocab_size={self.vocab_size}"
        return f"Tokenizer({state})"
