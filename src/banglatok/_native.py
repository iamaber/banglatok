import codecs
import ctypes
import itertools
import json
import os
import sys
import threading
import weakref
from array import array
from collections.abc import Callable
from functools import lru_cache
from typing import Any, TypedDict, TypeVar, cast

_FAST: Any
try:
    from . import _fast as _fast_ext
except ImportError:
    _FAST = None
else:
    _FAST = _fast_ext

T = TypeVar("T")


class Merge(TypedDict):
    left: int
    right: int
    result: int


class Response(TypedDict, total=False):
    handle: int
    vocabulary: int
    algorithm: str
    version: int
    pre_tokenizer: str
    stage1_merges: int
    pieces: list[str]
    space_fusion: list[int]
    merges: list[Merge]
    text: str
    error: str


_CLOSED = -1
_TOO_LARGE = -4
_DECODE_INVALID_ID = -5
_DECODE_INVALID_UTF8 = -6
_AUTO_THREADS = 0
_MAX_KEPT_IDS = 1 << 20
_MAX_KEPT_BYTES = 1 << 20
_MAX_KEPT_OFFSETS = 2 * _MAX_KEPT_IDS
_MAX_PAYLOAD = 2**31 - 1
# Batch worker limit; more workers than CPUs only add scheduling.
_MAX_THREADS = 1024
_LONGER_THAN_ANY_ROW = _MAX_PAYLOAD + 1


def threads(value: int | None) -> int:
    if value is None:
        setting = os.environ.get("BANGLATOK_NUM_THREADS", "").strip()
        if not setting:
            return _AUTO_THREADS
        try:
            value = int(setting)
        except ValueError:
            raise ValueError("BANGLATOK_NUM_THREADS must be a positive integer") from None
        if value < 1:
            raise ValueError("BANGLATOK_NUM_THREADS must be a positive integer")
    elif type(value) is not int or value < 1:
        raise ValueError("num_threads must be a positive integer or None")
    return min(value, _MAX_THREADS)


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    path = os.path.join(os.path.dirname(__file__), "_go" + suffix)
    lib = ctypes.CDLL(path)
    lib.bntok_call.argtypes = [ctypes.c_char_p]
    # Preserve the allocated address until bntok_free; c_char_p would copy and lose it.
    lib.bntok_call.restype = ctypes.c_void_p
    lib.bntok_free.argtypes = [ctypes.c_void_p]
    lib.bntok_free.restype = None
    lib.bntok_encode_into.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.bntok_encode_into.restype = ctypes.c_longlong
    lib.bntok_encode_one.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.bntok_encode_one.restype = ctypes.c_longlong
    lib.bntok_encode_batch.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.bntok_encode_batch.restype = ctypes.c_longlong
    lib.bntok_encode_pair_batch.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.bntok_encode_pair_batch.restype = ctypes.c_longlong
    lib.bntok_offsets_batch.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.bntok_offsets_batch.restype = ctypes.c_longlong
    lib.bntok_count_batch.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bntok_count_batch.restype = ctypes.c_longlong
    lib.bntok_decode_batch.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.bntok_decode_batch.restype = ctypes.c_longlong
    if _FAST is not None:
        _FAST.init(path)
    return lib


_FORKED = (
    "banglatok cannot run in a child process forked after the parent loaded it; "
    "use the 'spawn' or 'forkserver' multiprocessing start method"
)
_forked = False


def _after_fork_in_child() -> None:
    # The Go runtime's threads do not survive fork(); any call would hang.
    global _forked
    _forked = _forked or library.cache_info().currsize > 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _check_process() -> None:
    if _forked:
        raise RuntimeError(_FORKED)


def call(lib: ctypes.CDLL, request: dict[str, object]) -> Response:
    _check_process()
    payload = json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")
    pointer = lib.bntok_call(payload)
    if not pointer:
        raise MemoryError("Go tokenizer returned a null response")
    try:
        response = cast(Response, json.loads(ctypes.string_at(pointer)))
    finally:
        lib.bntok_free(pointer)
    if error := response.get("error"):
        raise ValueError(error)
    return response


def release(lib: ctypes.CDLL, handle: int) -> None:
    if not _forked:
        call(lib, {"op": "close", "handle": handle})


def normalize(text: str) -> str:
    return call(library(), {"op": "normalize", "text": text})["text"]


class _IDs:
    """A reusable uint32 output buffer."""

    def __init__(self, size: int) -> None:
        self.ids = (ctypes.c_uint32 * size)()
        self.view = memoryview(self.ids).cast("B").cast("I")
        self.size = size


class _ScalarIDs(_IDs):
    def __init__(self, size: int) -> None:
        super().__init__(size)
        self.in_use = False
        self.overflow = ctypes.c_void_p()
        self.overflow_arg = ctypes.byref(self.overflow)


class _Offsets:
    def __init__(self, size: int) -> None:
        self.buf = (ctypes.c_int32 * size)()
        self.view = memoryview(self.buf).cast("B").cast("i")
        self.size = size


class _Bytes:
    def __init__(self, size: int) -> None:
        self.buf = (ctypes.c_char * size)()
        self.view = memoryview(self.buf).cast("B")
        self.size = size


class _Buffers(threading.local):
    """Per-thread output buffers, because ctypes releases the GIL during native calls."""

    def __init__(self) -> None:
        self.one = _ScalarIDs(1024)
        self.batch: _IDs | None = _IDs(1024)
        self.decoded: _Bytes | None = _Bytes(4096)
        self.offsets: _Offsets | None = _Offsets(2048)


def _encode_error(status: int) -> Exception:
    if status == _CLOSED:
        return ValueError("unknown or closed tokenizer handle")
    if status == _TOO_LARGE:
        return MemoryError("encoded output is too large")
    return ValueError("encode input exceeds 2 GiB")


def _batch_error(status: int) -> Exception:
    if status == _CLOSED:
        return ValueError("unknown or closed tokenizer handle")
    if status == _TOO_LARGE:
        return MemoryError("encoded batch is too large")
    return RuntimeError("invalid native batch request")


def _decode_error(status: int) -> Exception:
    if status == _CLOSED:
        return ValueError("unknown or closed tokenizer handle")
    if status == _TOO_LARGE:
        return MemoryError("decoded batch is too large")
    if status == _DECODE_INVALID_ID:
        return ValueError("invalid or reserved token ID")
    if status == _DECODE_INVALID_UTF8:
        return ValueError("token sequence is not valid UTF-8")
    return RuntimeError("invalid native decode request")


def _build_offset_lists(
    view: memoryview, row_lengths: "array[int]", width: int
) -> list[list[tuple[int, int]]]:
    it = iter(view.tolist())
    pairs = zip(it, it, strict=True)
    if len(row_lengths) == 1:
        return [list(pairs)]
    if width > 0:
        return list(
            map(
                list,
                map(
                    itertools.islice,
                    itertools.repeat(pairs),
                    itertools.repeat(width, len(row_lengths)),
                ),
            )
        )
    return list(map(list, map(itertools.islice, itertools.repeat(pairs), row_lengths)))


class NativeHandle:
    """Own a loaded model and keep its wire formats private to this module."""

    def __init__(self, path: str) -> None:
        self._lib = library()
        response = call(self._lib, {"op": "load", "path": path})
        self._handle = response["handle"]
        self._handle_c_ulonglong = ctypes.c_ulonglong(self._handle)
        self.vocab_size = response["vocabulary"]
        self.algorithm = response.get("algorithm", "")
        self.version = response.get("version", 1)
        self.pre_tokenizer = response.get("pre_tokenizer", "")
        self.stage1_merges = response.get("stage1_merges", 0)
        self._encode_into = self._lib.bntok_encode_into
        self._encode_one = self._lib.bntok_encode_one
        self._encode_batch = self._lib.bntok_encode_batch
        self._encode_pair_batch = self._lib.bntok_encode_pair_batch
        self._offsets_batch = self._lib.bntok_offsets_batch
        self._count_batch = self._lib.bntok_count_batch
        self._decode_batch = self._lib.bntok_decode_batch
        self._buffers = _Buffers()
        self._finalizer = weakref.finalize(self, release, self._lib, self._handle)

    @property
    def closed(self) -> bool:
        return not self._finalizer.alive

    def check_open(self) -> None:
        _check_process()
        if self.closed:
            raise RuntimeError("tokenizer is closed")

    def _payload(self, text: str) -> bytes:
        if _forked:
            raise RuntimeError(_FORKED)
        if not isinstance(text, str):
            self.check_open()
            raise TypeError("text must be a string")
        try:
            data = text.encode()
        except UnicodeEncodeError:
            self.check_open()
            raise
        if len(data) > _MAX_PAYLOAD:
            self.check_open()
            raise ValueError("encode input exceeds 2 GiB")
        return data

    def encode_one(self, text: str) -> list[int]:
        if _FAST is not None:
            self.check_open()
            return cast(list[int], _FAST.encode_one(self._handle, text))
        data = self._payload(text)
        buffers = self._buffers
        ids = buffers.one
        if ids.in_use:
            ids = _ScalarIDs(1024)
        ids.in_use = True
        try:
            count: int = self._encode_one(
                self._handle_c_ulonglong, data, len(data), ids.ids, ids.size, ids.overflow_arg
            )
            if count < 0:
                self.check_open()
                raise _encode_error(count)
            if count <= ids.size:
                return ids.view[:count].tolist()
            address = ids.overflow.value
            assert address is not None
            try:
                raw = (ctypes.c_uint32 * count).from_address(address)
                result = memoryview(raw).cast("B").cast("I").tolist()
            finally:
                self._lib.bntok_free(ids.overflow)
            if count <= _MAX_KEPT_IDS:
                buffers.one = _ScalarIDs(min(max(count, 2 * ids.size), _MAX_KEPT_IDS))
            return result
        finally:
            ids.in_use = False

    def count(self, text: str) -> int:
        """Return the number of IDs without materializing them in Python."""
        if _FAST is not None:
            self.check_open()
            return cast(int, _FAST.count_one(self._handle, text))
        data = self._payload(text)
        count: int = self._encode_into(self._handle_c_ulonglong, data, len(data), None, 0)
        if count < 0:
            self.check_open()
            raise _encode_error(count)
        return count

    def encode_rows(
        self,
        data: bytes,
        lengths: "array[int]",
        threads: int,
        build: Callable[[memoryview, int, "array[int]"], T],
        *,
        max_length: int = 0,
        special: bool = False,
        left_pad: bool = False,
        width: int = 0,
    ) -> T:
        """Encode ``data`` cut into texts of ``lengths[i]`` bytes.

        ``build`` receives a view of the uint32 IDs, a pointer to the IDs,
        and the unpadded row lengths in ``lengths``.

        The encoder truncates rows to ``max_length`` IDs unless it is zero.
        It adds ``<s>`` and ``</s>`` when ``special`` is true. A ``width`` of
        -1 pads to the longest row. A ``width`` of 0 skips padding. Set
        ``left_pad`` to pad on the left.
        """
        if 4 * len(lengths) + len(data) > _MAX_PAYLOAD:
            raise ValueError("encode input exceeds 2 GiB")
        max_length = min(max_length, _LONGER_THAN_ANY_ROW)
        width = min(width, _LONGER_THAN_ANY_ROW)
        buffers = self._buffers
        # Borrow the buffer so a re-entrant call on this thread cannot overwrite it.
        out, buffers.batch = buffers.batch or _IDs(1024), None
        allocated = ctypes.c_void_p()
        flags = (1 if special else 0) | (2 if left_pad else 0)
        size: int = self._encode_batch(
            self._handle,
            data,
            len(data),
            lengths.buffer_info()[0] if len(lengths) else None,
            len(lengths),
            threads,
            max_length,
            flags,
            width,
            out.ids,
            out.size,
            ctypes.byref(allocated),
        )
        if allocated.value is not None and not 0 <= size <= _MAX_PAYLOAD:
            self._lib.bntok_free(allocated)
            raise ValueError("native batch returned an inconsistent ID count")
        if allocated.value is None:
            try:
                if size < 0:
                    self.check_open()
                    raise _batch_error(size)
                ptr = ctypes.addressof(out.ids) if size else 0
                return build(out.view[:size], ptr, lengths)
            finally:
                buffers.batch = out
        try:
            ids = (ctypes.c_uint32 * size).from_address(allocated.value)
            return build(memoryview(ids).cast("B").cast("I"), allocated.value, lengths)
        finally:
            self._lib.bntok_free(allocated)
            if size <= _MAX_KEPT_IDS:
                out = _IDs(min(max(size, 2 * out.size), _MAX_KEPT_IDS))
            buffers.batch = out

    def encode_pair_rows(
        self,
        data_a: bytes,
        lengths_a: "array[int]",
        data_b: bytes,
        lengths_b: "array[int]",
        threads: int,
        build: Callable[[memoryview, int, "array[int]", "array[int]"], T],
        *,
        max_length: int = 0,
        special: bool = False,
        left_pad: bool = False,
        width: int = 0,
    ) -> T:
        if (
            4 * len(lengths_a) + len(data_a) > _MAX_PAYLOAD
            or 4 * len(lengths_b) + len(data_b) > _MAX_PAYLOAD
        ):
            raise ValueError("encode input exceeds 2 GiB")
        max_length = min(max_length, _LONGER_THAN_ANY_ROW)
        width = min(width, _LONGER_THAN_ANY_ROW)
        buffers = self._buffers
        out, buffers.batch = buffers.batch or _IDs(1024), None
        allocated = ctypes.c_void_p()
        flags = (1 if special else 0) | (2 if left_pad else 0)
        count = len(lengths_a)
        size: int = self._encode_pair_batch(
            self._handle,
            data_a,
            len(data_a),
            lengths_a.buffer_info()[0] if count else None,
            data_b,
            len(data_b),
            lengths_b.buffer_info()[0] if count else None,
            count,
            threads,
            max_length,
            flags,
            width,
            out.ids,
            out.size,
            ctypes.byref(allocated),
        )
        if allocated.value is not None and not 0 <= size <= _MAX_PAYLOAD:
            self._lib.bntok_free(allocated)
            raise ValueError("native batch returned an inconsistent ID count")
        if allocated.value is None:
            try:
                if size < 0:
                    self.check_open()
                    raise _batch_error(size)
                ptr = ctypes.addressof(out.ids) if size else 0
                return build(out.view[:size], ptr, lengths_a, lengths_b)
            finally:
                buffers.batch = out
        try:
            ids = (ctypes.c_uint32 * size).from_address(allocated.value)
            return build(
                memoryview(ids).cast("B").cast("I"),
                allocated.value,
                lengths_a,
                lengths_b,
            )
        finally:
            self._lib.bntok_free(allocated)
            if size <= _MAX_KEPT_IDS:
                out = _IDs(min(max(size, 2 * out.size), _MAX_KEPT_IDS))
            buffers.batch = out

    def offsets_into(
        self,
        ids_ptr: int,
        total_ids: int,
        row_lengths: "array[int]",
        split_lengths: "array[int] | None",
        *,
        width: int,
        left_pad: bool,
        special: bool,
        threads: int,
        out_ptr: int,
    ) -> None:
        if total_ids == 0 or not len(row_lengths):
            return
        flags = (1 if special else 0) | (2 if left_pad else 0)
        status: int = self._offsets_batch(
            self._handle,
            ids_ptr,
            total_ids,
            row_lengths.buffer_info()[0],
            split_lengths.buffer_info()[0] if split_lengths is not None else None,
            len(row_lengths),
            width,
            flags,
            threads,
            out_ptr,
        )
        if status < 0:
            self.check_open()
            if status == _DECODE_INVALID_ID:
                raise ValueError("invalid or reserved token ID")
            raise _batch_error(status)

    def offsets_lists(
        self,
        ids_ptr: int,
        total_ids: int,
        row_lengths: "array[int]",
        split_lengths: "array[int] | None",
        *,
        width: int,
        left_pad: bool,
        special: bool,
        threads: int,
    ) -> list[list[tuple[int, int]]]:
        count = len(row_lengths)
        if count == 0:
            return []
        if total_ids == 0:
            return [[] for _ in range(count)]
        need = 2 * total_ids
        buffers = self._buffers
        out, buffers.offsets = buffers.offsets or _Offsets(2048), None
        if need > out.size:
            if need <= _MAX_KEPT_OFFSETS:
                out = _Offsets(min(max(need, 2 * out.size), _MAX_KEPT_OFFSETS))
            else:
                temp = _Offsets(need)
                buffers.offsets = out
                self.offsets_into(
                    ids_ptr,
                    total_ids,
                    row_lengths,
                    split_lengths,
                    width=width,
                    left_pad=left_pad,
                    special=special,
                    threads=threads,
                    out_ptr=ctypes.addressof(temp.buf),
                )
                return _build_offset_lists(temp.view, row_lengths, width)
        try:
            self.offsets_into(
                ids_ptr,
                total_ids,
                row_lengths,
                split_lengths,
                width=width,
                left_pad=left_pad,
                special=special,
                threads=threads,
                out_ptr=ctypes.addressof(out.buf),
            )
            return _build_offset_lists(out.view[:need], row_lengths, width)
        finally:
            buffers.offsets = out

    def count_rows(self, data: bytes, lengths: "array[int]", threads: int) -> list[int]:
        if 4 * len(lengths) + len(data) > _MAX_PAYLOAD:
            raise ValueError("encode input exceeds 2 GiB")
        status: int = self._count_batch(
            self._handle,
            data,
            len(data),
            lengths.buffer_info()[0] if len(lengths) else None,
            len(lengths),
            threads,
        )
        if status < 0:
            self.check_open()
            raise _batch_error(status)
        return lengths.tolist()

    def decode_rows(
        self,
        ids_ptr: int | None,
        total_ids: int,
        lengths: "array[int]",
        *,
        skip_special: bool,
        threads: int,
    ) -> list[str]:
        _check_process()
        if total_ids > _MAX_PAYLOAD or len(lengths) > _MAX_PAYLOAD:
            raise ValueError("decode input exceeds 2 GiB")
        buffers = self._buffers
        out, buffers.decoded = buffers.decoded or _Bytes(4096), None
        allocated = ctypes.c_void_p()
        size: int = self._decode_batch(
            self._handle,
            ids_ptr if total_ids else None,
            total_ids,
            lengths.buffer_info()[0] if len(lengths) else None,
            len(lengths),
            int(skip_special),
            threads,
            out.buf,
            out.size,
            ctypes.byref(allocated),
        )
        if allocated.value is None:
            try:
                if size < 0:
                    self.check_open()
                    raise _decode_error(size)
                if len(lengths) == 1:
                    return [codecs.utf_8_decode(out.view[:size])[0]]
                raw = out.view[:size].tobytes()
            finally:
                buffers.decoded = out
        else:
            try:
                if not 0 <= size <= _MAX_PAYLOAD:
                    raise ValueError("native decode returned an inconsistent byte count")
                if len(lengths) == 1:
                    view = memoryview((ctypes.c_char * size).from_address(allocated.value))
                    return [codecs.utf_8_decode(view)[0]]
                raw = ctypes.string_at(allocated.value, size)
            finally:
                self._lib.bntok_free(allocated)
                if size <= _MAX_KEPT_BYTES:
                    out = _Bytes(min(max(size, 2 * out.size), _MAX_KEPT_BYTES))
                buffers.decoded = out
        bdec = bytes.decode
        pos = 0
        return [bdec(raw[pos : (pos := pos + n)]) for n in lengths]

    def vocabulary(self) -> tuple[list[str], list[int]]:
        response = call(self._lib, {"op": "pieces", "handle": self._handle})
        return response.get("pieces", []), response.get("space_fusion", [])

    def merges(self) -> list[tuple[int, int]]:
        """BPE merges in rank order as (left, right) piece indices."""
        response = call(self._lib, {"op": "merges", "handle": self._handle})
        return [(merge["left"], merge["right"]) for merge in response.get("merges", [])]

    def close(self) -> None:
        self._finalizer()
