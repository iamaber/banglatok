import codecs
import ctypes
import itertools
import json
import operator
import os
import sys
import threading
import weakref
from array import array
from collections.abc import Callable, Iterable
from functools import cache, lru_cache
from typing import Any, SupportsIndex, TypedDict, TypeVar, cast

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
_MAX_THREADS = 1024
_LONGER_THAN_ANY_ROW = _MAX_PAYLOAD + 1
_GIL_BYTES = 2048  # BNTOK_GIL_BYTES in _fast.c
_GIL_IDS_OUT = 4 * _GIL_BYTES
_GIL_ROWS = _GIL_BYTES // 4
_GIL_SKIP_PAD = 16 * _GIL_BYTES
# On free-threaded Python there is no GIL contention to avoid, and keeping the
# thread state attached through PyDLL would block stop-the-world GC pauses.
_GIL_ENABLED = bool(getattr(sys, "_is_gil_enabled", lambda: True)())


_NUMPY_INT_NAMES = (
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "intc",
    "uintc",
    "intp",
    "uintp",
    "longlong",
    "ulonglong",
    "byte",
    "ubyte",
    "short",
    "ushort",
    "long",
    "ulong",
)
_numpy_int_types: frozenset[type[Any]] = frozenset()
_exact_index_types: frozenset[type[Any]] = frozenset((int,))
_numpy_bool_type: type[Any] | None = None
_numpy_mod: object = None
_torch_tensor_type: type[Any] | None = None
_torch_bool_dtype: object = None
_torch_mod: object = None


def _load_numpy_types() -> None:
    global _numpy_int_types, _exact_index_types, _numpy_bool_type, _numpy_mod
    np_mod = sys.modules.get("numpy")
    if np_mod is None or np_mod is _numpy_mod:
        return
    types: set[type[Any]] = set()
    for name in _NUMPY_INT_NAMES:
        cls = getattr(np_mod, name, None)
        if type(cls) is type and cls.__module__ == "numpy":
            types.add(cls)
    bool_cls = getattr(np_mod, "bool_", None)
    _numpy_bool_type = (
        bool_cls if type(bool_cls) is type and bool_cls.__module__ == "numpy" else None
    )
    _numpy_int_types = frozenset(types)
    _exact_index_types = _numpy_int_types | {int}
    _numpy_mod = np_mod


def _load_torch_types() -> None:
    global _torch_tensor_type, _torch_bool_dtype, _torch_mod
    torch_mod = sys.modules.get("torch")
    if torch_mod is None or torch_mod is _torch_mod:
        return
    tensor_cls = getattr(torch_mod, "Tensor", None)
    bool_dtype = getattr(torch_mod, "bool", None)
    # Publish _torch_bool_dtype before _torch_tensor_type so concurrent readers
    # never compare a tensor's dtype against None.
    _torch_bool_dtype = bool_dtype
    _torch_tensor_type = (
        tensor_cls
        if bool_dtype is not None
        and isinstance(tensor_cls, type)
        and tensor_cls.__module__ == "torch"
        else None
    )
    _torch_mod = torch_mod


def _only_exact_integers(values: Iterable[object]) -> bool:
    types = set(map(type, values))
    if not types:
        return True
    if _numpy_mod is None and "numpy" in sys.modules:
        _load_numpy_types()
    return types <= _exact_index_types


def as_index(value: object) -> int | None:
    if type(value) is int:
        return value
    if type(value) in _numpy_int_types:
        return operator.index(cast(SupportsIndex, value))
    if type(value) is _torch_tensor_type:
        if cast(Any, value).dtype is _torch_bool_dtype:
            return None
        try:
            return operator.index(cast(SupportsIndex, value))
        except TypeError:
            return None
    if isinstance(value, bool) or type(value) is _numpy_bool_type:
        return None
    mod = type(value).__module__
    if mod == "numpy":
        _load_numpy_types()
        if type(value) in _numpy_int_types:
            return operator.index(cast(SupportsIndex, value))
        if type(value) is _numpy_bool_type:
            return None
    elif mod == "torch":
        _load_torch_types()
        if type(value) is _torch_tensor_type:
            if cast(Any, value).dtype is _torch_bool_dtype:
                return None
            try:
                return operator.index(cast(SupportsIndex, value))
            except TypeError:
                return None
    if str(getattr(value, "dtype", "")) in ("bool", "torch.bool"):
        return None
    try:
        return operator.index(cast(SupportsIndex, value))
    except TypeError:
        return None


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
    else:
        number = as_index(value)
        if number is None or number < 1:
            raise ValueError("num_threads must be a positive integer or None")
        value = number
    return min(value, _MAX_THREADS)


def _declare(lib: ctypes.CDLL) -> None:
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
    lib.bntok_widen_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.bntok_widen_batch.restype = ctypes.c_longlong
    lib.bntok_normalize.argtypes = [
        ctypes.c_char_p,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.bntok_normalize.restype = ctypes.c_longlong


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    path = os.path.join(os.path.dirname(__file__), "_go" + suffix)
    lib = ctypes.CDLL(path)
    _declare(lib)
    if _FAST is not None:
        _FAST.init(path)
    return lib


@lru_cache(maxsize=1)
def _gil_library() -> ctypes.PyDLL:
    """The same loaded library, called without releasing the GIL."""
    loaded = library()
    lib = ctypes.PyDLL(loaded._name, handle=loaded._handle)
    _declare(lib)
    return lib


_large: set[object] = set()


def _count_large_calls(delta: int) -> int:
    if delta > 0:
        _large.add(object())
    elif delta < 0:
        _large.pop()
    return len(_large)


def _call_large_fallback(fn: Callable[..., Any], *args: Any) -> Any:
    token = object()
    try:
        _large.add(token)
        return fn(*args)
    finally:
        _large.discard(token)


def _call_direct(fn: Callable[..., Any], *args: Any) -> Any:
    return fn(*args)


# Large native calls running without the GIL. _fast.c counts the ones it makes as well.
_large_calls: Callable[[int], int] = (
    (lambda _: 0)
    if not _GIL_ENABLED
    else (_count_large_calls if _FAST is None else _FAST.large_calls)
)
_call_large: Callable[..., Any] = (
    _call_direct
    if not _GIL_ENABLED
    else (_call_large_fallback if _FAST is None else _FAST.call_large)
)


@cache
def _native_pair(name: str) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Return (keep_gil, release_gil) ctypes functions for a native symbol."""
    release_gil = getattr(library(), name)
    if not _GIL_ENABLED:
        return release_gil, release_gil
    return getattr(_gil_library(), name), release_gil


@cache
def _native_call(name: str) -> Callable[..., Any]:
    """Return a native function that takes the size of its work before its arguments.

    Like the batch calls in _fast.c, it keeps the GIL if the work is worth at most
    _GIL_BYTES of text and no large call is running.
    """
    keep_gil, release_gil = _native_pair(name)
    if not _GIL_ENABLED:

        def invoke_nogil(_size: int, *args: Any) -> Any:
            return release_gil(*args)

        return invoke_nogil

    def invoke(size: int, *args: Any) -> Any:
        if size <= _GIL_BYTES:
            return (release_gil if _large_calls(0) else keep_gil)(*args)
        return _call_large(release_gil, *args)

    return invoke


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
    pointer = _call_large(lib.bntok_call, payload)
    if not pointer:
        raise MemoryError("Go tokenizer returned a null response")
    try:
        response = cast(Response, json.loads(ctypes.string_at(pointer)))
    finally:
        lib.bntok_free(pointer)
    if error := response.get("error"):
        raise ValueError(error)
    return response


def release(lib: ctypes.CDLL, handle: int, live: list[bool]) -> None:
    live.clear()
    if not _forked:
        call(lib, {"op": "close", "handle": handle})


def normalize(text: str) -> str:
    library()
    _check_process()
    if _FAST is not None:
        result: str = _FAST.normalize(text)
        return result
    data = text.encode()
    out = (ctypes.c_char * 4096)()
    allocated = ctypes.c_void_p()
    size: int = _native_call("bntok_normalize")(
        len(data), data, len(data), out, len(out), ctypes.byref(allocated)
    )
    if size < 0:
        raise MemoryError("normalized text is too large")
    address = allocated.value
    try:
        return ctypes.string_at(address or out, size).decode()
    finally:
        if address:
            _native_call("bntok_free")(size // 16, allocated)


class _IDs:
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
    if _FAST is not None:
        # Copies, because the limited API of Python 3.10 has no buffer protocol.
        rows: list[list[tuple[int, int]]] = _FAST.build_offset_lists(
            view.tobytes(), row_lengths.tobytes(), width
        )
        return rows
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
        self._encode_into = _native_call("bntok_encode_into")
        self._encode_one = _native_call("bntok_encode_one")
        self._encode_batch_gil, self._encode_batch_rel = _native_pair("bntok_encode_batch")
        self._encode_pair_batch_gil, self._encode_pair_batch_rel = _native_pair(
            "bntok_encode_pair_batch"
        )
        self._offsets_gil, self._offsets_rel = _native_pair("bntok_offsets_batch")
        self._count_batch = _native_call("bntok_count_batch")
        self._decode_batch = _native_call("bntok_decode_batch")
        self._widen_gil, self._widen_rel = _native_pair("bntok_widen_batch")
        self._free = _native_call("bntok_free")
        self._has_offset_table = False
        self._buffers = _Buffers()
        # Emptied on close; hot paths test it without the finalizer's property calls.
        self._live = [True]
        self._finalizer = weakref.finalize(self, release, self._lib, self._handle, self._live)

    @property
    def closed(self) -> bool:
        return not self._live

    def check_open(self) -> None:
        if _forked or not self._live:
            _check_process()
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
            if _forked or not self._live:
                self.check_open()
            result: list[int] = _FAST.encode_one(self._handle, text)
            return result
        data = self._payload(text)
        buffers = self._buffers
        ids = buffers.one
        if ids.in_use:
            ids = _ScalarIDs(1024)
        ids.in_use = True
        try:
            count: int = self._encode_one(
                len(data),
                self._handle_c_ulonglong,
                data,
                len(data),
                ids.ids,
                ids.size,
                ids.overflow_arg,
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
                self._free(count // 4, ids.overflow)
            if count <= _MAX_KEPT_IDS:
                buffers.one = _ScalarIDs(min(max(count, 2 * ids.size), _MAX_KEPT_IDS))
            return result
        finally:
            ids.in_use = False

    def count(self, text: str) -> int:
        if _FAST is not None:
            if _forked or not self._live:
                self.check_open()
            total: int = _FAST.count_one(self._handle, text)
            return total
        data = self._payload(text)
        count: int = self._encode_into(
            len(data), self._handle_c_ulonglong, data, len(data), None, 0
        )
        if count < 0:
            self.check_open()
            raise _encode_error(count)
        return count

    def _consume_batch_ids(
        self,
        out: _IDs,
        allocated: ctypes.c_void_p,
        size: int,
        build: Callable[[memoryview, int], T],
    ) -> T:
        if allocated.value is not None and not 0 <= size <= _MAX_PAYLOAD:
            self._free(_MAX_PAYLOAD, allocated)
            raise ValueError("native batch returned an inconsistent ID count")
        if allocated.value is None:
            try:
                if size < 0:
                    self.check_open()
                    raise _batch_error(size)
                ptr = ctypes.addressof(out.ids) if size else 0
                return build(out.view[:size], ptr)
            finally:
                self._buffers.batch = out
        try:
            ids = (ctypes.c_uint32 * size).from_address(allocated.value)
            return build(memoryview(ids).cast("B").cast("I"), allocated.value)
        finally:
            self._free(size // 4, allocated)
            if size <= _MAX_KEPT_IDS:
                out = _IDs(min(max(size, 2 * out.size), _MAX_KEPT_IDS))
            self._buffers.batch = out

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
        if 4 * len(lengths) + len(data) > _MAX_PAYLOAD:
            raise ValueError("encode input exceeds 2 GiB")
        max_length = min(max_length, _LONGER_THAN_ANY_ROW)
        width = min(width, _LONGER_THAN_ANY_ROW)
        buffers = self._buffers
        out, buffers.batch = buffers.batch or _IDs(1024), None
        allocated = ctypes.c_void_p()
        flags = (1 if special else 0) | (2 if left_pad else 0)
        count = len(lengths)
        work = len(data) + 4 * count
        if not _GIL_ENABLED:
            small = True
        elif work > _GIL_BYTES:
            small = False
        elif width == 0 or not count:
            small = True
        elif width > 0:
            small = count * width <= _GIL_IDS_OUT
        elif 0 < max_length and count * max_length <= _GIL_IDS_OUT:
            small = True
        elif count * work <= _GIL_SKIP_PAD:
            # Estimate: <= 1 ID/byte. Worst case under 3x NFC expansion is at
            # count=16, len(data)=1984 (16 * (3*1984 + 3) = 95,280 IDs).
            small = True
        else:
            longest = max(lengths)
            if 0 < max_length < longest:
                longest = max_length
            small = count * longest <= _GIL_IDS_OUT
        lens_ptr = lengths.buffer_info()[0] if count else None
        out_ref = ctypes.byref(allocated)
        if small:
            fn = (
                self._encode_batch_rel
                if _GIL_ENABLED and _large_calls(0)
                else self._encode_batch_gil
            )
            size: int = fn(
                self._handle,
                data,
                len(data),
                lens_ptr,
                count,
                threads,
                max_length,
                flags,
                width,
                out.ids,
                out.size,
                out_ref,
            )
        else:
            size = _call_large(
                self._encode_batch_rel,
                self._handle,
                data,
                len(data),
                lens_ptr,
                count,
                threads,
                max_length,
                flags,
                width,
                out.ids,
                out.size,
                out_ref,
            )
        return self._consume_batch_ids(
            out, allocated, size, lambda view, ptr: build(view, ptr, lengths)
        )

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
        work = len(data_a) + len(data_b) + 8 * count
        if not _GIL_ENABLED:
            small = True
        elif work > _GIL_BYTES:
            small = False
        elif width == 0 or not count:
            small = True
        elif width > 0:
            small = count * width <= _GIL_IDS_OUT
        elif 0 < max_length and count * max_length <= _GIL_IDS_OUT:
            small = True
        elif count * work <= _GIL_SKIP_PAD:
            # Estimate: <= 1 ID/byte. Worst case under 3x NFC expansion is at
            # count=16, len(data_a)+len(data_b)=1920 (16 * (3*1920 + 6) = 92,256 IDs).
            small = True
        else:
            longest = max(lengths_a) + max(lengths_b)
            if 0 < max_length < longest:
                longest = max_length
            small = count * longest <= _GIL_IDS_OUT
        ptr_a = lengths_a.buffer_info()[0] if count else None
        ptr_b = lengths_b.buffer_info()[0] if count else None
        out_ref = ctypes.byref(allocated)
        if small:
            fn = (
                self._encode_pair_batch_rel
                if _GIL_ENABLED and _large_calls(0)
                else self._encode_pair_batch_gil
            )
            size: int = fn(
                self._handle,
                data_a,
                len(data_a),
                ptr_a,
                data_b,
                len(data_b),
                ptr_b,
                count,
                threads,
                max_length,
                flags,
                width,
                out.ids,
                out.size,
                out_ref,
            )
        else:
            size = _call_large(
                self._encode_pair_batch_rel,
                self._handle,
                data_a,
                len(data_a),
                ptr_a,
                data_b,
                len(data_b),
                ptr_b,
                count,
                threads,
                max_length,
                flags,
                width,
                out.ids,
                out.size,
                out_ref,
            )
        return self._consume_batch_ids(
            out, allocated, size, lambda view, ptr: build(view, ptr, lengths_a, lengths_b)
        )

    def widen_into(
        self,
        ids_ptr: int,
        row_lengths: "array[int]",
        width: int,
        *,
        left_pad: bool,
        threads: int,
        ids_out: int,
        mask_out: int,
    ) -> None:
        rows = len(row_lengths)
        lens_ptr = row_lengths.buffer_info()[0]
        if not _GIL_ENABLED or (rows * width <= _GIL_IDS_OUT and rows <= _GIL_ROWS):
            fn = self._widen_rel if _GIL_ENABLED and _large_calls(0) else self._widen_gil
            status: int = fn(ids_ptr, lens_ptr, rows, width, left_pad, threads, ids_out, mask_out)
        else:
            status = _call_large(
                self._widen_rel,
                ids_ptr,
                lens_ptr,
                rows,
                width,
                left_pad,
                threads,
                ids_out,
                mask_out,
            )
        if status < 0:
            raise _batch_error(status)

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
        rows = len(row_lengths)
        lens_ptr = row_lengths.buffer_info()[0]
        splits_ptr = split_lengths.buffer_info()[0] if split_lengths is not None else None
        # The first call builds a table of the whole vocabulary.
        if not _GIL_ENABLED or (
            self._has_offset_table and total_ids <= _GIL_IDS_OUT and rows <= _GIL_ROWS
        ):
            fn = self._offsets_rel if _GIL_ENABLED and _large_calls(0) else self._offsets_gil
            status: int = fn(
                self._handle,
                ids_ptr,
                total_ids,
                lens_ptr,
                splits_ptr,
                rows,
                width,
                flags,
                threads,
                out_ptr,
            )
        else:
            status = _call_large(
                self._offsets_rel,
                self._handle,
                ids_ptr,
                total_ids,
                lens_ptr,
                splits_ptr,
                rows,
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
        self._has_offset_table = True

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
            len(data) + 4 * len(lengths),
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
            4 * (total_ids + len(lengths)),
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
                self._free(size // 16, allocated)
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
        response = call(self._lib, {"op": "merges", "handle": self._handle})
        return [(merge["left"], merge["right"]) for merge in response.get("merges", [])]

    def close(self) -> None:
        self._finalizer()
