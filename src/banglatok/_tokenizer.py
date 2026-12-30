import ctypes
import importlib
import itertools
import os
import sys
import threading
from array import array
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, Literal, cast, overload

from . import _native
from ._hf import _PIECE_OFFSET, tokenizer_config, tokenizer_json
from ._native import NativeHandle, as_index
from ._native import normalize as _normalize
from ._native import threads as _threads

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SPECIAL_TOKENS = {PAD_ID: "<pad>", UNK_ID: "<unk>", BOS_ID: "<s>", EOS_ID: "</s>"}

_BYTE_OFFSET = 4
_SPACE_ID = _BYTE_OFFSET + 0x20
_NATIVE_BYTEORDER = "<" if sys.byteorder == "little" else ">"

# With max_length, try this many characters per ID first if that is at most 1/8 of the text.
_HEAD_CHARS = 16
_HEAD_SHARE = 8
# Limit failed retry attempts to 1/16 of each cut text's characters.
_HEAD_BUDGET_SHARE = 16

DEFAULT_MODEL = "bn-bpe-58k"
_PRETRAINED = os.path.join(os.path.dirname(__file__), "pretrained")


def _is_numpy_array(value: object) -> bool:
    return (
        type(value).__module__ == "numpy"
        and hasattr(value, "dtype")
        and hasattr(value, "ndim")
        and hasattr(value, "ctypes")
    )


def _is_torch_tensor(value: object) -> bool:
    return (
        type(value).__module__.startswith("torch")
        and hasattr(value, "dtype")
        and hasattr(value, "ndim")
        and hasattr(value, "detach")
    )


def _seq_contains_bool(values: list[Any]) -> bool:
    return any(type(v) is bool for v in values)


def _rows_contain_bool(rows: list[list[Any]]) -> bool:
    return bool in set(map(type, itertools.chain.from_iterable(rows)))


def _numpy_to_u32(arr: Any) -> Any:
    kind = arr.dtype.kind
    if kind not in ("i", "u"):
        raise TypeError("token IDs must be integers")
    if arr.size:
        if kind == "i" and int(arr.min()) < 0:
            raise ValueError("invalid or reserved token ID")
        if arr.dtype.itemsize > 4 and int(arr.max()) > 0xFFFFFFFF:
            raise ValueError("invalid or reserved token ID")
    if (
        kind == "u"
        and arr.dtype.itemsize == 4
        and arr.dtype.byteorder in ("=", "|", _NATIVE_BYTEORDER)
    ):
        if arr.flags["C_CONTIGUOUS"]:
            return arr
        return arr.copy(order="C")
    return arr.astype("=u4", order="C", copy=False)


def _torch_to_u32_buffer(tensor: Any) -> tuple[Any, int, int]:
    dtype_name = str(tensor.dtype)
    if tensor.is_floating_point() or tensor.is_complex() or dtype_name == "torch.bool":
        raise TypeError("token IDs must be integers")
    t = tensor.detach().cpu()
    total = int(t.numel())
    if total == 0:
        return t, 0, 0
    if dtype_name.startswith("torch.uint"):
        # torch has no min or max for uint16 and wider; an oversized uint64 turns negative.
        t = t.long()
    if int(t.min().item()) < 0:
        raise ValueError("invalid or reserved token ID")
    max_val = int(t.max().item())
    if max_val > 0xFFFFFFFF:
        raise ValueError("invalid or reserved token ID")
    if max_val <= 0x7FFFFFFF:
        torch_mod = sys.modules.get("torch")
        int32_dtype = getattr(torch_mod, "int32", None)
        if int32_dtype is not None:
            if t.dtype != int32_dtype:
                t = t.to(int32_dtype)
            t = t.contiguous()
            return t, int(t.data_ptr()), total
    packed = array("I", t.reshape(-1).tolist())
    return packed, packed.buffer_info()[0], total


def _pack_1d_buffer(ids: Sequence[int]) -> tuple[Any, int, int, list[Any] | None]:
    if isinstance(ids, (str, bytes, bytearray)):
        raise TypeError("token IDs must be integers")
    if isinstance(ids, array):
        if ids.typecode == "I":
            # The exported view stops other threads from resizing the array.
            view = memoryview(ids)
            address, n = ids.buffer_info()
            return view, address if n else 0, n, None
        if ids.typecode in ("f", "d"):
            raise TypeError("token IDs must be integers")
        try:
            packed = array("I", ids)
        except OverflowError:
            raise ValueError("invalid or reserved token ID") from None
        n = len(packed)
        return packed, packed.buffer_info()[0] if n else 0, n, None
    if _is_numpy_array(ids):
        arr = cast(Any, ids)
        if arr.dtype.kind != "O":
            if arr.ndim != 1:
                raise TypeError("token IDs must be integers")
            u32 = _numpy_to_u32(arr)
            n = int(u32.size)
            return u32, int(u32.ctypes.data) if n else 0, n, None
    if _is_torch_tensor(ids):
        tensor = cast(Any, ids)
        if tensor.ndim != 1:
            raise TypeError("token IDs must be integers")
        owner, ptr, total = _torch_to_u32_buffer(tensor)
        return owner, ptr, total, None
    values = ids if type(ids) is list else list(ids)
    try:
        packed = array("I", values)
    except TypeError:
        raise TypeError("token IDs must be integers") from None
    except OverflowError:
        raise ValueError("invalid or reserved token ID") from None
    n = len(packed)
    return packed, packed.buffer_info()[0] if n else 0, n, values


def _require_integer_ids(rows: Iterable[Any]) -> None:
    # Match _fast.c: report non-integer IDs before out-of-range errors.
    for row in rows:
        values = row.tolist() if hasattr(row, "tolist") else row
        if isinstance(values, (str, bytes, bytearray)) or any(as_index(v) is None for v in values):
            raise TypeError("token IDs must be integers") from None


def _tensor_ops(kind: str) -> tuple[Callable[[tuple[int, ...], str], Any], Callable[[Any], int]]:
    if kind == "np":
        try:
            numpy = importlib.import_module("numpy")
        except ImportError:
            raise ImportError("return_tensors='np' requires NumPy: pip install numpy") from None
        return (
            lambda shape, dtype: numpy.empty(shape, dtype=dtype),
            lambda array_: int(array_.ctypes.data),
        )
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        raise ImportError("return_tensors='pt' requires PyTorch: pip install torch") from None
    return (
        # Native code writes through the pointer, so a default accelerator must not apply.
        lambda shape, dtype: torch.empty(shape, dtype=getattr(torch, dtype), device="cpu"),
        lambda tensor: int(tensor.data_ptr()),
    )


def _text(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("text must be a string")
    return value


def _utf8(texts: Iterable[str]) -> tuple[bytes, "array[int]"]:
    if _native._FAST is not None:
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("texts must be a sequence of strings, not a single string")
        data, raw_lengths = _native._FAST.pack_utf8(texts)
        lengths = array("I")
        lengths.frombytes(raw_lengths)
        return data, lengths
    items = cast(list[str], texts) if type(texts) is list else list(texts)
    try:
        encoded = list(map(str.encode, items))
    except (TypeError, UnicodeEncodeError):
        encoded = None
    if encoded is None:
        for text in items:
            _text(text).encode("utf-8")
        raise TypeError("texts must be strings")
    data = b"".join(encoded)
    return data, array("I", map(len, encoded))


def _ignore_batch(_ids: memoryview, _ptr: int, _rows: "array[int]") -> None:
    return None


def _head(text: str, size: int) -> str:
    """Cut text at a space or newline after about size characters, if that drops most of it."""
    if isinstance(text, str) and len(text) >= _HEAD_SHARE * size:
        for space in " \n":
            end = text.find(space, size, 2 * size)
            if end >= 0:
                return text[:end]
    return text


def _long_indexes(texts: Any, threshold: int) -> list[int] | None:
    fast = _native._FAST
    if fast is not None:
        return cast(list[int] | None, fast.long_indexes(texts, threshold))
    if type(texts) is not list and type(texts) is not tuple:
        return None
    try:
        return [i for i, item in enumerate(texts) if len(item) >= threshold] or None
    except TypeError:  # reported when the texts are packed
        return None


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


def _id_lists(ids: memoryview, _ptr: int, rows: "array[int]") -> list[list[int]]:
    pos = 0
    return [ids[pos : (pos := pos + n)].tolist() for n in rows]


def _ragged_lists(ids: memoryview, rows: "array[int]") -> tuple[list[list[int]], list[list[int]]]:
    pos = 0
    return [ids[pos : (pos := pos + n)].tolist() for n in rows], [[1] * n for n in rows]


def normalize(text: str) -> str:
    """Apply the model's NFC and whitespace normalization in Go."""
    return _normalize(_text(text))


def available_models() -> list[str]:
    """Return the names of bundled models accepted by :meth:`Tokenizer.from_pretrained`."""
    names: set[str] = set()
    for name in os.listdir(_PRETRAINED):
        if name.endswith(".json"):
            names.add(name.removesuffix(".json"))
        elif name.endswith(".bntok"):
            names.add(name.removesuffix(".bntok"))
    return sorted(names)


class Tokenizer:
    """Load a tokenizer model for single or batch encoding.

    Threads can share the tokenizer for encoding and decoding. Wait for them
    before closing it. Use a context manager to release the native model on exit.
    """

    def __init__(self, model_path: str | os.PathLike[str]) -> None:
        path = os.fspath(model_path)
        if not isinstance(path, str) or "\0" in path:
            raise ValueError("model_path must be a string path without NUL characters")
        self._native = NativeHandle(path)
        self._reload: tuple[Callable[[str], Tokenizer], str] = (
            type(self),
            path if os.path.isabs(path) else os.path.join(os.getcwd(), path),
        )
        self._vocab_lock = threading.Lock()
        self._tokens: list[str] | None = None
        self._ids: dict[str, int] | None = None

    @classmethod
    def from_pretrained(cls, name: str = DEFAULT_MODEL) -> "Tokenizer":
        """Load a bundled model without network access."""
        names = available_models()
        if name not in names:
            raise ValueError(f"unknown model {name!r}; available: {', '.join(names)}")
        path = os.path.join(_PRETRAINED, f"{name}.bntok")
        if not os.path.isfile(path):
            path = os.path.join(_PRETRAINED, f"{name}.json")
        tokenizer = cls(path)
        # By name, so that a process with another install location can load it.
        tokenizer._reload = (cls.from_pretrained, name)
        return tokenizer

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
        """Encode a batch in input order with one native call.

        The encoder splits large batches across ``num_threads`` workers.
        The default is ``BANGLATOK_NUM_THREADS`` or all available CPUs.
        The worker count does not change the token IDs.
        """
        if _native._FAST is not None:
            self._native.check_open()
            if isinstance(texts, (str, bytes, bytearray)):
                raise TypeError("texts must be a sequence of strings, not a single string")
            threads = _threads(num_threads)
            return cast(
                list[list[int]], _native._FAST.encode_batch(self._native._handle, texts, threads)
            )
        return self._native.encode_rows(*self._batch(texts, num_threads), _id_lists)

    def _batch(
        self, texts: Sequence[str], num_threads: int | None
    ) -> tuple[bytes, "array[int]", int]:
        self._native.check_open()
        if isinstance(texts, (str, bytes, bytearray)):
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
        if _native._FAST is not None:
            self._native.check_open()
            if isinstance(texts, (str, bytes, bytearray)):
                raise TypeError("texts must be a sequence of strings, not a single string")
            threads = _threads(num_threads)
            return cast(list[int], _native._FAST.count_batch(self._native._handle, texts, threads))
        return self._native.count_rows(*self._batch(texts, num_threads))

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decode IDs to normalized text. Raise for control IDs unless skipped."""
        self._native.check_open()
        skip = bool(skip_special_tokens)
        if _native._FAST is not None and isinstance(ids, (list, tuple)):
            return cast(str, _native._FAST.decode_one(self._native._handle, ids, skip))
        if isinstance(ids, Iterator):
            ids = list(ids)  # _require_integer_ids may need a second pass
        owner: Any = None
        try:
            owner, ptr, count, py_values = _pack_1d_buffer(ids)
            if skip and py_values is not None and _seq_contains_bool(py_values):
                raise TypeError("token IDs must be integers")
            return self._native.decode_rows(
                ptr,
                count,
                array("I", [count]),
                skip_special=skip,
                threads=1,
            )[0]
        except (ValueError, MemoryError):
            _require_integer_ids([ids])
            raise
        finally:
            del owner

    def decode_batch(
        self,
        batch: Sequence[Sequence[int]],
        *,
        skip_special_tokens: bool = False,
        num_threads: int | None = None,
    ) -> list[str]:
        """Decode a batch of ID sequences in one native call, preserving input order."""
        self._native.check_open()
        if isinstance(batch, (str, bytes, bytearray)):
            raise TypeError("batch must be a sequence of token ID sequences")
        threads = _threads(num_threads)
        skip = bool(skip_special_tokens)

        if _is_numpy_array(batch):
            arr = cast(Any, batch)
            if arr.dtype.kind != "O":
                if arr.ndim != 2:
                    raise TypeError("batch must be a sequence of token ID sequences")
                nrows, ncols = int(arr.shape[0]), int(arr.shape[1])
                if nrows == 0:
                    return []
                u32 = _numpy_to_u32(arr)
                lengths = array("I", [ncols]) * nrows
                return self._native.decode_rows(
                    int(u32.ctypes.data) if u32.size else 0,
                    int(u32.size),
                    lengths,
                    skip_special=skip,
                    threads=threads,
                )

        if _is_torch_tensor(batch):
            tensor = cast(Any, batch)
            if tensor.ndim != 2:
                raise TypeError("batch must be a sequence of token ID sequences")
            nrows, ncols = int(tensor.shape[0]), int(tensor.shape[1])
            if nrows == 0:
                return []
            owner, ptr, total = _torch_to_u32_buffer(tensor)
            lengths = array("I", [ncols]) * nrows
            try:
                return self._native.decode_rows(
                    ptr,
                    total,
                    lengths,
                    skip_special=skip,
                    threads=threads,
                )
            finally:
                del owner

        if _native._FAST is not None and isinstance(batch, (list, tuple)):
            fast_decoded = _native._FAST.decode_batch(self._native._handle, batch, skip, threads)
            if fast_decoded is not NotImplemented:
                return cast(list[str], fast_decoded)

        rows = list(batch)
        if not rows:
            return []
        flat = array("I")
        lengths = array("I")
        py_rows: list[list[Any]] = []
        extend = flat.extend
        append_len = lengths.append
        append_py = py_rows.append
        try:
            for i, row in enumerate(rows):
                if type(row) is list:
                    try:
                        extend(row)
                    except TypeError:
                        raise TypeError("token IDs must be integers") from None
                    except OverflowError:
                        raise ValueError("invalid or reserved token ID") from None
                    append_len(len(row))
                    append_py(row)
                elif isinstance(row, array) and row.typecode == "I":
                    extend(row)
                    append_len(len(row))
                else:
                    if isinstance(row, Iterator):
                        rows[i] = row = list(row)
                    owner_row, row_ptr, row_count, py_vals = _pack_1d_buffer(row)
                    if isinstance(owner_row, array):
                        extend(owner_row)
                    elif row_count:
                        flat.frombytes((ctypes.c_char * (4 * row_count)).from_address(row_ptr))
                    append_len(row_count)
                    if py_vals is not None:
                        append_py(py_vals)
            if skip and py_rows and _rows_contain_bool(py_rows):
                raise TypeError("token IDs must be integers")
            return self._native.decode_rows(
                flat.buffer_info()[0] if len(flat) else 0,
                len(flat),
                lengths,
                skip_special=skip,
                threads=threads,
            )
        except (ValueError, MemoryError):
            _require_integer_ids(rows)
            raise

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
        index = as_index(token_id)
        if index is None:
            raise TypeError("token ID must be an integer")
        tokens = self._vocabulary()
        if not 0 <= index < len(tokens):
            raise ValueError(f"token ID {index} is outside 0..{len(tokens) - 1}")
        return tokens[index]

    def token_to_id(self, token: str) -> int | None:
        """Look up an ID by token text. Prefer learned pieces over byte names."""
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
        return_tensors: Literal["np", "pt"] | None = None,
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
        return_tensors: Literal["np", "pt"] | None = None,
        return_offsets_mapping: bool = False,
    ) -> dict[str, list[int]] | dict[str, list[list[int]]] | dict[str, Any]:
        """Prepare encoder/decoder inputs: ``input_ids``, ``attention_mask``, and optional
        ``offset_mapping``.

        ``text_pair`` encodes pairs as ``<s> A </s> </s> B </s>`` when
        ``add_special_tokens`` is true (longest-first truncation when
        ``max_length`` is set). ``padding`` pads with ``<pad>`` on the
        ``padding_side`` (``"right"`` or ``"left"``). ``num_threads`` is as for
        :meth:`encode_batch`. ``return_tensors="np"`` returns int64 NumPy arrays
        and ``return_tensors="pt"`` returns int64 PyTorch tensors.
        ``return_offsets_mapping=True`` includes ``offset_mapping`` with
        ``(start, end)`` character spans in normalized text (``(0, 0)`` for
        control and pad tokens).
        """
        single = isinstance(texts, str)
        if not (
            isinstance(padding, bool)
            or (isinstance(padding, str) and padding in ("longest", "max_length"))
        ):
            raise ValueError("padding must be False, True, 'longest' or 'max_length'")
        if padding_side not in ("right", "left"):
            raise ValueError("padding_side must be 'right' or 'left'")
        special = bool(add_special_tokens)
        min_len = (4 if text_pair is not None else 2) if special else 1
        if max_length is not None:
            length = as_index(max_length)
            if length is None or length < min_len:
                raise ValueError("max_length is too small")
            max_length = length
        if padding == "max_length" and max_length is None:
            raise ValueError("padding='max_length' requires max_length")
        if return_tensors not in (None, "np", "pt"):
            raise ValueError("return_tensors must be None, 'np' or 'pt'")
        if return_tensors is not None:
            empty, address = _tensor_ops(return_tensors)
        if (
            type(texts) is str
            and text_pair is None
            and return_tensors is None
            and padding is False
            and max_length is None
            and not return_offsets_mapping
        ):
            self._native.check_open()
            _threads(num_threads)  # validated as for a batch; one text runs on one thread
            ids = self._native.encode_one(texts)
            if special:
                ids = [BOS_ID, *ids, EOS_ID]
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        left_pad = padding_side == "left"
        width = 0
        if padding == "max_length":
            width = max_length or 0
        elif padding:
            width = -1
        padded = width != 0
        return_offsets = bool(return_offsets_mapping)

        def build(
            ids_view: memoryview,
            ids_ptr: int,
            row_lengths: "array[int]",
            split_lengths: "array[int] | None" = None,
        ) -> dict[str, Any]:
            count = len(row_lengths)
            stride = len(ids_view) // count if count else 0
            native_width = stride if padded else 0
            if return_tensors is not None:
                if not padded and count and row_lengths.count(row_lengths[0]) != count:
                    raise ValueError(
                        f"return_tensors={return_tensors!r} needs padding when sequence "
                        "lengths differ"
                    )
                values = empty((count, stride), "int64")
                mask = empty((count, stride), "int64")
                self._native.widen_into(
                    ids_ptr,
                    row_lengths,
                    stride,
                    left_pad=left_pad,
                    threads=resolved_threads,
                    ids_out=address(values),
                    mask_out=address(mask),
                )
                result: dict[str, Any] = {"input_ids": values, "attention_mask": mask}
                if return_offsets:
                    pairs = empty((count, stride, 2), "int32")
                    self._native.offsets_into(
                        ids_ptr,
                        len(ids_view),
                        row_lengths,
                        split_lengths,
                        width=native_width,
                        left_pad=left_pad,
                        special=special,
                        threads=resolved_threads,
                        out_ptr=address(pairs),
                    )
                    result["offset_mapping"] = (
                        pairs.astype("int64") if return_tensors == "np" else pairs.long()
                    )
                return result

            if padded:
                input_ids, attention_mask = _padded_lists(ids_view, row_lengths, left_pad=left_pad)
            else:
                input_ids, attention_mask = _ragged_lists(ids_view, row_lengths)
            if return_offsets:
                offsets = self._native.offsets_lists(
                    ids_ptr,
                    len(ids_view),
                    row_lengths,
                    split_lengths,
                    width=native_width,
                    left_pad=left_pad,
                    special=special,
                    threads=resolved_threads,
                )
            if single:
                result = {"input_ids": input_ids[0], "attention_mask": attention_mask[0]}
                if return_offsets:
                    result["offset_mapping"] = offsets[0]
                return result
            result = {"input_ids": input_ids, "attention_mask": attention_mask}
            if return_offsets:
                result["offset_mapping"] = offsets
            return result

        if text_pair is not None:
            self._native.check_open()
            if single:
                if not isinstance(text_pair, str):
                    raise TypeError("text_pair must be a string when texts is a string")
                first_list = [cast(str, texts)]
                second_list = [text_pair]
            else:
                if isinstance(texts, (str, bytes, bytearray)) or isinstance(
                    text_pair, (str, bytes, bytearray)
                ):
                    raise TypeError("texts and text_pair must be sequences of strings")
                first_list = texts if type(texts) is list else list(texts)
                second_list = text_pair if type(text_pair) is list else list(text_pair)
                if len(first_list) != len(second_list):
                    raise ValueError("texts and text_pair must have the same length")
            resolved_threads = _threads(num_threads)
            data_a, lengths_a = _utf8(first_list)
            data_b, lengths_b = _utf8(second_list)
            return self._native.encode_pair_rows(
                data_a,
                lengths_a,
                data_b,
                lengths_b,
                resolved_threads,
                build,
                max_length=max_length or 0,
                special=special,
                left_pad=left_pad,
                width=width,
            )

        if max_length is not None and max_length <= sys.maxsize // (_HEAD_SHARE * _HEAD_CHARS):
            size = _HEAD_CHARS * max_length
            threshold = _HEAD_SHARE * size
            if single:
                text = cast(str, texts)
                if len(text) >= threshold:
                    head = _head(text, size)
                    if len(head) < len(text):
                        budget = len(text) // _HEAD_BUDGET_SHARE - len(head)
                        while True:
                            data, lengths, resolved_threads = self._batch([head], num_threads)
                            if len(head) < len(text):
                                lengths[0] |= _native.ROW_CUT
                            try:
                                return self._native.encode_rows(
                                    data,
                                    lengths,
                                    resolved_threads,
                                    build,
                                    max_length=max_length,
                                    special=special,
                                    left_pad=left_pad,
                                    width=width,
                                )
                            except _native.NeedText:
                                size *= _HEAD_SHARE
                                next_head = _head(text, size)
                                budget -= len(next_head)
                                head = next_head if budget >= 0 else text
            elif (long_idx := _long_indexes(texts, threshold)) is not None:
                items = texts if type(texts) is list else list(texts)
                rows = items.copy()
                cut = []
                for i in long_idx:
                    head = _head(items[i], size)
                    if len(head) < len(items[i]):
                        rows[i] = head
                        cut.append(i)
                if cut:
                    if len(cut) == len(items):
                        data, lengths, resolved_threads = self._batch(rows, num_threads)
                        for i in cut:
                            lengths[i] |= _native.ROW_CUT
                        try:
                            return self._native.encode_rows(
                                data,
                                lengths,
                                resolved_threads,
                                build,
                                max_length=max_length,
                                special=special,
                                left_pad=left_pad,
                                width=width,
                            )
                        except _native.NeedText:
                            size *= _HEAD_SHARE
                            pending: list[int] = []
                            spent: list[int] = []
                            budget_list: list[int] = []
                            for i in cut:
                                if not lengths[i]:
                                    continue
                                head = _head(items[i], size)
                                used = len(rows[i]) + len(head)
                                limit = len(items[i]) // _HEAD_BUDGET_SHARE
                                if len(head) < len(items[i]) and used <= limit:
                                    rows[i] = head
                                    pending.append(i)
                                    spent.append(used)
                                    budget_list.append(limit)
                                else:
                                    rows[i] = items[i]
                            if pending:
                                self._settle_heads(
                                    items,
                                    rows,
                                    pending,
                                    spent,
                                    budget_list,
                                    size,
                                    num_threads,
                                    max_length,
                                    special,
                                )
                    else:
                        self._settle_heads(
                            items,
                            rows,
                            cut,
                            [len(rows[i]) for i in cut],
                            [len(items[i]) // _HEAD_BUDGET_SHARE for i in cut],
                            size,
                            num_threads,
                            max_length,
                            special,
                        )
                    texts = rows

        batch = [texts] if isinstance(texts, str) else texts
        data, lengths, resolved_threads = self._batch(batch, num_threads)
        return self._native.encode_rows(
            data,
            lengths,
            resolved_threads,
            build,
            max_length=max_length or 0,
            special=special,
            left_pad=left_pad,
            width=width,
        )

    def _settle_heads(
        self,
        items: list[str],
        rows: list[str],
        pending: list[int],
        spent: list[int],
        budgets: list[int],
        size: int,
        num_threads: int | None,
        max_length: int,
        special: bool,
    ) -> None:
        """Probe only unsettled cut rows until each prefix is final or exceeds its budget."""
        while pending:
            probe = [rows[i] for i in pending]
            data, lengths, resolved_threads = self._batch(probe, num_threads)
            for k in range(len(probe)):
                lengths[k] |= _native.ROW_CUT
            try:
                self._native.encode_rows(
                    data,
                    lengths,
                    resolved_threads,
                    _ignore_batch,
                    max_length=max_length,
                    special=special,
                )
                return
            except _native.NeedText:
                size *= _HEAD_SHARE
                still: list[int] = []
                still_spent: list[int] = []
                still_budgets: list[int] = []
                for pos, i in enumerate(pending):
                    if not lengths[pos]:
                        continue
                    head = _head(items[i], size)
                    used = spent[pos] + len(head)
                    if len(head) < len(items[i]) and used <= budgets[pos]:
                        rows[i] = head
                        still.append(i)
                        still_spent.append(used)
                        still_budgets.append(budgets[pos])
                    else:
                        rows[i] = items[i]
                pending, spent, budgets = still, still_spent, still_budgets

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
                    self._tokens = tokens
        return tokens

    def _token_ids(self) -> dict[str, int]:
        self._native.check_open()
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

    def __reduce__(self) -> tuple[Callable[[str], "Tokenizer"], tuple[str]]:
        """Pickle as the model to load, for ``spawn`` and ``forkserver`` workers."""
        if self.closed:
            raise RuntimeError("tokenizer is closed")
        load, argument = self._reload
        return load, (argument,)

    def __copy__(self) -> "Tokenizer":
        """Share the loaded model, so closing either copy closes both."""
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        return clone

    def close(self) -> None:
        """Release the native model. Later calls to close do nothing."""
        self._native.close()

    def __enter__(self) -> "Tokenizer":
        self._native.check_open()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else f"{self.algorithm}, vocab_size={self.vocab_size}"
        return f"Tokenizer({state})"
