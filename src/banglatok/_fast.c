#define PY_SSIZE_T_CLEAN
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030A0000
#endif
#include <Python.h>

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE bntok_lib_t;
static bntok_lib_t bntok_dlopen(const char *path) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
    if (wlen <= 0) {
        return NULL;
    }
    wchar_t *wpath = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
    if (!wpath) {
        SetLastError(ERROR_OUTOFMEMORY);
        return NULL;
    }
    MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, wlen);
    HMODULE mod = LoadLibraryW(wpath);
    DWORD err = mod ? 0 : GetLastError();
    free(wpath);
    if (!mod) {
        SetLastError(err);
    }
    return mod;
}
static void *bntok_dlsym(bntok_lib_t lib, const char *sym) {
    return (void *)GetProcAddress(lib, sym);
}
#else
#include <dlfcn.h>
typedef void *bntok_lib_t;
static bntok_lib_t bntok_dlopen(const char *path) {
    (void)dlerror();
    return dlopen(path, RTLD_LAZY | RTLD_LOCAL);
}
static void *bntok_dlsym(bntok_lib_t lib, const char *sym) {
    return dlsym(lib, sym);
}
#endif

enum {
    BNTOK_CLOSED = -1,
    BNTOK_TOO_LARGE = -4,
    BNTOK_DECODE_INVALID_ID = -5,
    BNTOK_DECODE_INVALID_UTF8 = -6
};

#define BNTOK_MAX_PAYLOAD ((size_t)0x7fffffffU)
#define BNTOK_MAX_IDS (BNTOK_MAX_PAYLOAD / sizeof(uint32_t))
#define BNTOK_STACK_IDS 1024
#define BNTOK_STACK_BYTES 4096
#define BNTOK_STACK_ITEMS 256
#define BNTOK_STACK_PAYLOAD 8192
#define BNTOK_INT_CACHE_SIZE 65536
/* Calls this small keep the GIL. Releasing it costs more than the call,
 * and beside a CPU-bound thread taking it back waits a whole switch interval.
 * A batch also counts the 4 bytes of each row length, as empty rows take time. */
#define BNTOK_GIL_BYTES 2048
#define BNTOK_GIL_IDS 512

typedef long long (*fn_encode_into)(
    unsigned long long handle, const char *data, int length, uint32_t *out, int capacity);
typedef long long (*fn_encode_one)(
    unsigned long long handle, const char *data, int length, uint32_t *out, int capacity,
    uint32_t **allocated);
typedef long long (*fn_encode_batch)(
    unsigned long long handle, const char *data, int length, uint32_t *lengths, int count,
    int threads, long long max_length, int special, long long width, uint32_t *out, int capacity,
    uint32_t **allocated);
typedef long long (*fn_count_batch)(
    unsigned long long handle, const char *data, int length, uint32_t *lengths, int count,
    int threads);
typedef long long (*fn_decode_batch)(
    unsigned long long handle, const uint32_t *ids, int total_ids, uint32_t *lengths, int count,
    int skip_special, int threads, char *out, int capacity, char **allocated);
typedef long long (*fn_normalize)(
    const char *data, long long length, char *out, long long capacity, char **allocated);
typedef void (*fn_free)(void *ptr);

static int g_inited = 0;
static fn_encode_into g_encode_into = NULL;
static fn_encode_one g_encode_one = NULL;
static fn_encode_batch g_encode_batch = NULL;
static fn_count_batch g_count_batch = NULL;
static fn_decode_batch g_decode_batch = NULL;
static fn_normalize g_normalize = NULL;
static fn_free g_free = NULL;
/* Calls above the limit now running without the GIL, which guards this count.
 * _native.py adds the ones it makes through ctypes. */
static long g_large_calls = 0;
static PyObject *g_int_cache[BNTOK_INT_CACHE_SIZE];

static PyObject *raise_encode_error(long long status) {
    if (status == BNTOK_CLOSED) {
        PyErr_SetString(PyExc_ValueError, "unknown or closed tokenizer handle");
    } else if (status == BNTOK_TOO_LARGE) {
        PyErr_SetString(PyExc_MemoryError, "encoded output is too large");
    } else {
        PyErr_SetString(PyExc_ValueError, "encode input exceeds 2 GiB");
    }
    return NULL;
}

static PyObject *raise_batch_error(long long status) {
    if (status == BNTOK_CLOSED) {
        PyErr_SetString(PyExc_ValueError, "unknown or closed tokenizer handle");
    } else if (status == BNTOK_TOO_LARGE) {
        PyErr_SetString(PyExc_MemoryError, "encoded batch is too large");
    } else {
        PyErr_SetString(PyExc_RuntimeError, "invalid native batch request");
    }
    return NULL;
}

static PyObject *raise_decode_error(long long status) {
    if (status == BNTOK_CLOSED) {
        PyErr_SetString(PyExc_ValueError, "unknown or closed tokenizer handle");
    } else if (status == BNTOK_TOO_LARGE) {
        PyErr_SetString(PyExc_MemoryError, "decoded batch is too large");
    } else if (status == BNTOK_DECODE_INVALID_ID) {
        PyErr_SetString(PyExc_ValueError, "invalid or reserved token ID");
    } else if (status == BNTOK_DECODE_INVALID_UTF8) {
        PyErr_SetString(PyExc_ValueError, "token sequence is not valid UTF-8");
    } else {
        PyErr_SetString(PyExc_RuntimeError, "invalid native decode request");
    }
    return NULL;
}

static PyThreadState *release_gil(int large) {
    g_large_calls += large;
    return PyEval_SaveThread();
}

/* A small batch call beside a large call releases the GIL as well: Go can make it
 * wait until the large call gives up a processor, and that must not stop Python. */
static PyThreadState *release_gil_for_batch(int large) {
    return large || g_large_calls > 0 ? release_gil(large) : NULL;
}

static void reacquire_gil(PyThreadState *state, int large) {
    if (state) {
        PyEval_RestoreThread(state);
        g_large_calls -= large;
    }
}

static int ensure_inited(void) {
    if (!g_inited) {
        PyErr_SetString(PyExc_RuntimeError, "banglatok._fast is not initialized");
        return -1;
    }
    return 0;
}

static Py_ssize_t seq_size(PyObject *seq, int is_list) {
    return is_list ? PyList_Size(seq) : PyTuple_Size(seq);
}

static PyObject *seq_borrowed_item(PyObject *seq, Py_ssize_t index, int is_list) {
    return is_list ? PyList_GetItem(seq, index) : PyTuple_GetItem(seq, index);
}

static PyObject *fast_init(PyObject *Py_UNUSED(self), PyObject *arg) {
    if (!PyUnicode_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "library path must be a string");
        return NULL;
    }
    if (g_inited) {
        Py_RETURN_NONE;
    }
    const char *path = PyUnicode_AsUTF8AndSize(arg, NULL);
    if (!path) {
        return NULL;
    }
    bntok_lib_t lib = bntok_dlopen(path);
    if (!lib) {
#ifdef _WIN32
        DWORD err_code = GetLastError();
        PyErr_Format(
            PyExc_OSError, "failed to load native library %s (Windows error %lu)", path,
            (unsigned long)err_code);
#else
        const char *dl_err = dlerror();
        if (dl_err && dl_err[0] != '\0') {
            PyErr_Format(PyExc_OSError, "failed to load native library %s: %s", path, dl_err);
        } else {
            PyErr_Format(PyExc_OSError, "failed to load native library: %s", path);
        }
#endif
        return NULL;
    }
    fn_encode_into enc_into = (fn_encode_into)bntok_dlsym(lib, "bntok_encode_into");
    fn_encode_one enc_one = (fn_encode_one)bntok_dlsym(lib, "bntok_encode_one");
    fn_encode_batch enc_batch = (fn_encode_batch)bntok_dlsym(lib, "bntok_encode_batch");
    fn_count_batch cnt_batch = (fn_count_batch)bntok_dlsym(lib, "bntok_count_batch");
    fn_decode_batch dec_batch = (fn_decode_batch)bntok_dlsym(lib, "bntok_decode_batch");
    fn_normalize norm = (fn_normalize)bntok_dlsym(lib, "bntok_normalize");
    fn_free fn_fr = (fn_free)bntok_dlsym(lib, "bntok_free");
    if (!enc_into || !enc_one || !enc_batch || !cnt_batch || !dec_batch || !norm || !fn_fr) {
        PyErr_SetString(PyExc_RuntimeError, "missing expected symbols in Go shared library");
        return NULL;
    }
    g_encode_into = enc_into;
    g_encode_one = enc_one;
    g_encode_batch = enc_batch;
    g_count_batch = cnt_batch;
    g_decode_batch = dec_batch;
    g_normalize = norm;
    g_free = fn_fr;
    g_inited = 1;
    Py_RETURN_NONE;
}

static PyObject *new_int(uint32_t v) {
    if (v >= BNTOK_INT_CACHE_SIZE) {
        return PyLong_FromUnsignedLong((unsigned long)v);
    }
    PyObject *item = g_int_cache[v];
    if (item == NULL) {
        item = PyLong_FromUnsignedLong((unsigned long)v);
        if (!item) {
            return NULL;
        }
        g_int_cache[v] = item;
    }
    Py_INCREF(item);
    return item;
}

static PyObject *build_int_list(const uint32_t *values, Py_ssize_t count) {
    PyObject *list = PyList_New(count);
    if (!list) {
        return NULL;
    }
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject *item = new_int(values[i]);
        if (!item || PyList_SetItem(list, i, item) < 0) {
            Py_DECREF(list);
            return NULL;
        }
    }
    return list;
}

static int parse_handle_text(
    PyObject *args, unsigned long long *handle, const char **ptr, Py_ssize_t *len) {
    PyObject *text_obj = NULL;
    if (!PyArg_ParseTuple(args, "KO", handle, &text_obj)) {
        return -1;
    }
    if (!PyUnicode_Check(text_obj)) {
        PyErr_SetString(PyExc_TypeError, "text must be a string");
        return -1;
    }
    *ptr = PyUnicode_AsUTF8AndSize(text_obj, len);
    if (!*ptr) {
        return -1;
    }
    if ((size_t)*len > BNTOK_MAX_PAYLOAD) {
        PyErr_SetString(PyExc_ValueError, "encode input exceeds 2 GiB");
        return -1;
    }
    return 0;
}

static PyObject *fast_encode_one(PyObject *Py_UNUSED(self), PyObject *args) {
    if (ensure_inited() < 0) {
        return NULL;
    }
    unsigned long long handle = 0;
    const char *text_ptr = NULL;
    Py_ssize_t text_len = 0;
    if (parse_handle_text(args, &handle, &text_ptr, &text_len) < 0) {
        return NULL;
    }

    uint32_t stack_buf[BNTOK_STACK_IDS];
    uint32_t *allocated = NULL;
    int large = text_len > BNTOK_GIL_BYTES;
    PyThreadState *state = large ? release_gil(large) : NULL;
    long long count = g_encode_one(
        handle, text_ptr, (int)text_len, stack_buf, BNTOK_STACK_IDS, &allocated);
    reacquire_gil(state, large);

    if (count < 0) {
        return raise_encode_error(count);
    }
    PyObject *result = build_int_list(allocated ? allocated : stack_buf, (Py_ssize_t)count);
    if (allocated) {
        g_free(allocated);
    }
    return result;
}

static PyObject *fast_count_one(PyObject *Py_UNUSED(self), PyObject *args) {
    if (ensure_inited() < 0) {
        return NULL;
    }
    unsigned long long handle = 0;
    const char *text_ptr = NULL;
    Py_ssize_t text_len = 0;
    if (parse_handle_text(args, &handle, &text_ptr, &text_len) < 0) {
        return NULL;
    }
    int large = text_len > BNTOK_GIL_BYTES;
    PyThreadState *state = large ? release_gil(large) : NULL;
    long long count = g_encode_into(handle, text_ptr, (int)text_len, NULL, 0);
    reacquire_gil(state, large);
    if (count < 0) {
        return raise_encode_error(count);
    }
    return PyLong_FromLongLong(count);
}

typedef struct {
    const char *ptr;
    Py_ssize_t len;
} utf8_slice_t;

typedef struct {
    Py_ssize_t count;
    size_t total_bytes;
    char *data;
    uint32_t *lengths;
    int heap_data;
    int heap_lengths;
} packed_utf8_t;

typedef struct {
    PyObject *fast_seq;
    utf8_slice_t *items;
    Py_ssize_t count;
    size_t total_bytes;
    int heap_items;
} scanned_utf8_t;

static void free_scanned_utf8(scanned_utf8_t *s) {
    if (s->heap_items) {
        free(s->items);
        s->items = NULL;
        s->heap_items = 0;
    }
    Py_XDECREF(s->fast_seq);
    s->fast_seq = NULL;
}

static int scan_text_sequence(
    PyObject *texts_obj, scanned_utf8_t *out, utf8_slice_t *stack_items, Py_ssize_t stack_cap) {
    memset(out, 0, sizeof(*out));
    if (PyUnicode_Check(texts_obj) || PyBytes_Check(texts_obj) || PyByteArray_Check(texts_obj)) {
        PyErr_SetString(PyExc_TypeError, "texts must be a sequence of strings, not a single string");
        return -1;
    }
    PyObject *fast_seq = PySequence_Fast(texts_obj, "texts must be a sequence of strings");
    if (!fast_seq) {
        return -1;
    }
    int is_list = PyList_Check(fast_seq);
    Py_ssize_t count = seq_size(fast_seq, is_list);
    if (count < 0) {
        Py_DECREF(fast_seq);
        return -1;
    }
    out->count = count;
    if (count == 0) {
        Py_DECREF(fast_seq);
        return 0;
    }
    if ((size_t)count > BNTOK_MAX_IDS || (size_t)count > SIZE_MAX / sizeof(utf8_slice_t)) {
        Py_DECREF(fast_seq);
        PyErr_SetString(PyExc_ValueError, "encode input exceeds 2 GiB");
        return -1;
    }

    utf8_slice_t *items = stack_items;
    if (count > stack_cap) {
        items = (utf8_slice_t *)malloc((size_t)count * sizeof(utf8_slice_t));
        if (!items) {
            Py_DECREF(fast_seq);
            PyErr_NoMemory();
            return -1;
        }
        out->heap_items = 1;
    }
    out->fast_seq = fast_seq;
    out->items = items;

    size_t budget = BNTOK_MAX_PAYLOAD - 4 * (size_t)count;
    size_t total = 0;
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject *item = seq_borrowed_item(fast_seq, i, is_list);
        if (!item) {
            free_scanned_utf8(out);
            return -1;
        }
        if (!PyUnicode_Check(item)) {
            free_scanned_utf8(out);
            PyErr_SetString(PyExc_TypeError, "text must be a string");
            return -1;
        }
        Py_ssize_t slen = 0;
        const char *sptr = PyUnicode_AsUTF8AndSize(item, &slen);
        if (!sptr) {
            free_scanned_utf8(out);
            return -1;
        }
        if ((size_t)slen > budget - total) {
            free_scanned_utf8(out);
            PyErr_SetString(PyExc_ValueError, "encode input exceeds 2 GiB");
            return -1;
        }
        items[i].ptr = sptr;
        items[i].len = slen;
        total += (size_t)slen;
    }
    out->total_bytes = total;
    return 0;
}

static void copy_scanned_utf8(const scanned_utf8_t *s, char *dst_data, uint32_t *dst_lengths) {
    size_t pos = 0;
    for (Py_ssize_t i = 0; i < s->count; i++) {
        Py_ssize_t slen = s->items[i].len;
        dst_lengths[i] = (uint32_t)slen;
        if (slen > 0) {
            memcpy(dst_data + pos, s->items[i].ptr, (size_t)slen);
            pos += (size_t)slen;
        }
    }
}

static int pack_text_sequence(
    PyObject *texts_obj, packed_utf8_t *out, char *stack_data, size_t stack_data_cap,
    uint32_t *stack_lengths, Py_ssize_t stack_len_cap) {
    memset(out, 0, sizeof(*out));
    utf8_slice_t stack_items[BNTOK_STACK_ITEMS];
    scanned_utf8_t scanned;
    if (scan_text_sequence(texts_obj, &scanned, stack_items, BNTOK_STACK_ITEMS) < 0) {
        return -1;
    }
    out->count = scanned.count;

    uint32_t *lengths = stack_lengths;
    if (scanned.count > stack_len_cap) {
        lengths = (uint32_t *)malloc((size_t)scanned.count * sizeof(uint32_t));
        if (!lengths) {
            free_scanned_utf8(&scanned);
            PyErr_NoMemory();
            return -1;
        }
        out->heap_lengths = 1;
    }

    char *data = stack_data;
    if (scanned.total_bytes > stack_data_cap) {
        data = (char *)malloc(scanned.total_bytes);
        if (!data) {
            if (out->heap_lengths) {
                free(lengths);
                out->heap_lengths = 0;
            }
            free_scanned_utf8(&scanned);
            PyErr_NoMemory();
            return -1;
        }
        out->heap_data = 1;
    }

    copy_scanned_utf8(&scanned, data, lengths);
    free_scanned_utf8(&scanned);
    out->data = data;
    out->lengths = lengths;
    out->total_bytes = scanned.total_bytes;
    return 0;
}

static int is_large_batch(const packed_utf8_t *p) {
    return p->total_bytes + (size_t)p->count * sizeof(uint32_t) > BNTOK_GIL_BYTES;
}

static void free_packed_utf8(packed_utf8_t *p) {
    if (p->heap_data) {
        free(p->data);
    }
    if (p->heap_lengths) {
        free(p->lengths);
    }
}

static PyObject *fast_pack_utf8(PyObject *Py_UNUSED(self), PyObject *texts_obj) {
    utf8_slice_t stack_items[BNTOK_STACK_ITEMS];
    scanned_utf8_t scanned;
    if (scan_text_sequence(texts_obj, &scanned, stack_items, BNTOK_STACK_ITEMS) < 0) {
        return NULL;
    }
    PyObject *data_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)scanned.total_bytes);
    PyObject *lens_obj =
        PyBytes_FromStringAndSize(NULL, scanned.count * (Py_ssize_t)sizeof(uint32_t));
    if (!data_obj || !lens_obj) {
        Py_XDECREF(data_obj);
        Py_XDECREF(lens_obj);
        free_scanned_utf8(&scanned);
        return NULL;
    }
    copy_scanned_utf8(
        &scanned, PyBytes_AsString(data_obj), (uint32_t *)PyBytes_AsString(lens_obj));
    free_scanned_utf8(&scanned);
    PyObject *pair = Py_BuildValue("(OO)", data_obj, lens_obj);
    Py_DECREF(data_obj);
    Py_DECREF(lens_obj);
    return pair;
}

static PyObject *fast_encode_batch(PyObject *Py_UNUSED(self), PyObject *args) {
    if (ensure_inited() < 0) {
        return NULL;
    }
    unsigned long long handle = 0;
    PyObject *texts_obj = NULL;
    int threads = 0;
    if (!PyArg_ParseTuple(args, "KOi", &handle, &texts_obj, &threads)) {
        return NULL;
    }

    char stack_data[BNTOK_STACK_PAYLOAD];
    uint32_t stack_lengths[BNTOK_STACK_ITEMS];
    packed_utf8_t packed;
    if (pack_text_sequence(
            texts_obj, &packed, stack_data, sizeof(stack_data), stack_lengths, BNTOK_STACK_ITEMS) <
        0) {
        return NULL;
    }
    if (packed.count == 0) {
        free_packed_utf8(&packed);
        return PyList_New(0);
    }

    uint32_t stack_out[BNTOK_STACK_IDS];
    uint32_t *allocated = NULL;
    int large = is_large_batch(&packed);
    PyThreadState *state = release_gil_for_batch(large);
    long long total_ids = g_encode_batch(
        handle, packed.data, (int)packed.total_bytes, packed.lengths, (int)packed.count, threads,
        0, 0, 0, stack_out, BNTOK_STACK_IDS, &allocated);
    reacquire_gil(state, large);

    if (total_ids < 0) {
        free_packed_utf8(&packed);
        return raise_batch_error(total_ids);
    }

    const uint32_t *res = allocated ? allocated : stack_out;
    PyObject *outer = PyList_New(packed.count);
    size_t pos = 0;
    for (Py_ssize_t i = 0; outer && i < packed.count; i++) {
        uint32_t row_len = packed.lengths[i];
        PyObject *row = build_int_list(res + pos, (Py_ssize_t)row_len);
        if (!row || PyList_SetItem(outer, i, row) < 0) {
            Py_CLEAR(outer);
        }
        pos += row_len;
    }
    if (allocated) {
        g_free(allocated);
    }
    free_packed_utf8(&packed);
    return outer;
}

static PyObject *fast_count_batch(PyObject *Py_UNUSED(self), PyObject *args) {
    if (ensure_inited() < 0) {
        return NULL;
    }
    unsigned long long handle = 0;
    PyObject *texts_obj = NULL;
    int threads = 0;
    if (!PyArg_ParseTuple(args, "KOi", &handle, &texts_obj, &threads)) {
        return NULL;
    }

    char stack_data[BNTOK_STACK_PAYLOAD];
    uint32_t stack_lengths[BNTOK_STACK_ITEMS];
    packed_utf8_t packed;
    if (pack_text_sequence(
            texts_obj, &packed, stack_data, sizeof(stack_data), stack_lengths, BNTOK_STACK_ITEMS) <
        0) {
        return NULL;
    }
    if (packed.count == 0) {
        free_packed_utf8(&packed);
        return PyList_New(0);
    }

    int large = is_large_batch(&packed);
    PyThreadState *state = release_gil_for_batch(large);
    long long status = g_count_batch(
        handle, packed.data, (int)packed.total_bytes, packed.lengths, (int)packed.count, threads);
    reacquire_gil(state, large);

    if (status < 0) {
        free_packed_utf8(&packed);
        return raise_batch_error(status);
    }
    PyObject *result = build_int_list(packed.lengths, packed.count);
    free_packed_utf8(&packed);
    return result;
}

static int item_to_u32(PyObject *item, uint32_t *out, int *saw_overflow) {
    if (item == Py_True || item == Py_False) {
        PyErr_SetString(PyExc_TypeError, "token IDs must be integers");
        return -1;
    }
    PyObject *num = item;
    PyObject *owned = NULL;
    if (!PyLong_Check(item)) {
        if (!PyIndex_Check(item)) {
            PyErr_SetString(PyExc_TypeError, "token IDs must be integers");
            return -1;
        }
        owned = PyNumber_Index(item);
        if (!owned) {
            if (PyErr_ExceptionMatches(PyExc_TypeError)) {
                PyErr_SetString(PyExc_TypeError, "token IDs must be integers");
            }
            return -1;
        }
        num = owned;
    }
    if (*saw_overflow) {
        Py_XDECREF(owned);
        return 0;
    }
    unsigned long long val = PyLong_AsUnsignedLongLong(num);
    if (val == (unsigned long long)-1 && PyErr_Occurred()) {
        Py_XDECREF(owned);
        if (PyErr_ExceptionMatches(PyExc_OverflowError)) {
            PyErr_Clear();
            *saw_overflow = 1;
            return 0;
        }
        return -1;
    }
    Py_XDECREF(owned);
    if (val > 0xFFFFFFFFULL) {
        *saw_overflow = 1;
        return 0;
    }
    *out = (uint32_t)val;
    return 0;
}

static int check_list_len(
    PyObject *seq, int is_list, Py_ssize_t expected, const char *msg) {
    if (!is_list) {
        return 0;
    }
    Py_ssize_t cur_len = PyList_Size(seq);
    if (cur_len < 0) {
        return -1;
    }
    if (cur_len != expected) {
        PyErr_SetString(PyExc_RuntimeError, msg);
        return -1;
    }
    return 0;
}

static int parse_id_seq(
    PyObject *seq, int is_list, Py_ssize_t expected_len, uint32_t *dst, size_t *pos_io,
    int *saw_overflow) {
    size_t pos = *pos_io;
    for (Py_ssize_t j = 0; j < expected_len; j++) {
        if (check_list_len(seq, is_list, expected_len, "sequence mutated during decoding") < 0) {
            return -1;
        }
        PyObject *borrowed = seq_borrowed_item(seq, j, is_list);
        if (!borrowed) {
            return -1;
        }
        PyObject *item = Py_NewRef(borrowed);
        uint32_t val = 0;
        int rc = item_to_u32(item, &val, saw_overflow);
        Py_DECREF(item);
        if (rc < 0) {
            return -1;
        }
        if (!*saw_overflow) {
            dst[pos++] = val;
        }
    }
    if (check_list_len(seq, is_list, expected_len, "sequence mutated during decoding") < 0) {
        return -1;
    }
    *pos_io = pos;
    return 0;
}

static PyObject *decode_rows(
    unsigned long long handle, PyObject *batch, PyObject *single, Py_ssize_t nrows,
    int skip_special, int threads) {
    int is_list = batch != NULL && PyList_Check(batch);
    uint32_t stack_lengths[BNTOK_STACK_ITEMS];
    uint32_t *lengths = stack_lengths;
    uint32_t stack_flat[BNTOK_STACK_IDS];
    uint32_t *flat = stack_flat;
    char stack_out[BNTOK_STACK_BYTES];
    char *allocated = NULL;
    PyObject *result = NULL;
    if ((size_t)nrows > BNTOK_MAX_IDS) {
        PyErr_SetString(PyExc_ValueError, "decode input exceeds 2 GiB");
        return NULL;
    }
    if (nrows > BNTOK_STACK_ITEMS) {
        lengths = (uint32_t *)malloc((size_t)nrows * sizeof(uint32_t));
        if (!lengths) {
            return PyErr_NoMemory();
        }
    }

    size_t total_ids = 0;
    for (Py_ssize_t i = 0; i < nrows; i++) {
        PyObject *row = batch ? seq_borrowed_item(batch, i, is_list) : single;
        if (!row) {
            goto cleanup;
        }
        int row_is_list = PyList_Check(row);
        if (!row_is_list && !PyTuple_Check(row)) {
            Py_INCREF(Py_NotImplemented);
            result = Py_NotImplemented;
            goto cleanup;
        }
        Py_ssize_t rlen = seq_size(row, row_is_list);
        if (rlen < 0) {
            goto cleanup;
        }
        if ((size_t)rlen > BNTOK_MAX_IDS - total_ids) {
            PyErr_SetString(PyExc_ValueError, "decode input exceeds 2 GiB");
            goto cleanup;
        }
        lengths[i] = (uint32_t)rlen;
        total_ids += (size_t)rlen;
    }

    if (total_ids > BNTOK_STACK_IDS) {
        flat = (uint32_t *)malloc(total_ids * sizeof(uint32_t));
        if (!flat) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }

    /* An ID's __index__ may run Python code that changes the rows. */
    size_t pos = 0;
    int saw_overflow = 0;
    for (Py_ssize_t i = 0; i < nrows; i++) {
        if (batch && check_list_len(batch, is_list, nrows, "batch mutated during decoding") < 0) {
            goto cleanup;
        }
        PyObject *borrowed_row = batch ? seq_borrowed_item(batch, i, is_list) : single;
        if (!borrowed_row) {
            goto cleanup;
        }
        PyObject *row = Py_NewRef(borrowed_row);
        int row_is_list = PyList_Check(row);
        if (!row_is_list && !PyTuple_Check(row)) {
            Py_DECREF(row);
            PyErr_SetString(PyExc_RuntimeError, "batch mutated during decoding");
            goto cleanup;
        }
        Py_ssize_t cur_rlen = seq_size(row, row_is_list);
        if (cur_rlen != (Py_ssize_t)lengths[i]) {
            Py_DECREF(row);
            if (cur_rlen >= 0) {
                PyErr_SetString(PyExc_RuntimeError, "batch mutated during decoding");
            }
            goto cleanup;
        }
        int rc = parse_id_seq(row, row_is_list, cur_rlen, flat, &pos, &saw_overflow);
        Py_DECREF(row);
        if (rc < 0) {
            goto cleanup;
        }
    }
    if (batch && check_list_len(batch, is_list, nrows, "batch mutated during decoding") < 0) {
        goto cleanup;
    }
    /* Raised only now, so that a non-integer ID anywhere raises TypeError first. */
    if (saw_overflow) {
        PyErr_SetString(PyExc_ValueError, "invalid or reserved token ID");
        goto cleanup;
    }

    int large = total_ids + (batch ? (size_t)nrows : 0) > BNTOK_GIL_IDS;
    PyThreadState *state = NULL;
    if (batch || large) {
        state = batch ? release_gil_for_batch(large) : release_gil(large);
    }
    long long out_size = g_decode_batch(
        handle, total_ids ? flat : NULL, (int)total_ids, lengths, (int)nrows, skip_special,
        threads, stack_out, BNTOK_STACK_BYTES, &allocated);
    reacquire_gil(state, large);

    if (out_size < 0) {
        raise_decode_error(out_size);
        goto cleanup;
    }

    const char *res = allocated ? allocated : stack_out;
    if (!batch) {
        result = PyUnicode_DecodeUTF8(res, (Py_ssize_t)out_size, "strict");
        goto cleanup;
    }
    result = PyList_New(nrows);
    size_t byte_pos = 0;
    for (Py_ssize_t i = 0; result && i < nrows; i++) {
        uint32_t blen = lengths[i];
        PyObject *s = PyUnicode_DecodeUTF8(res + byte_pos, (Py_ssize_t)blen, "strict");
        if (!s || PyList_SetItem(result, i, s) < 0) {
            Py_CLEAR(result);
        }
        byte_pos += blen;
    }

cleanup:
    if (allocated) {
        g_free(allocated);
    }
    if (flat != stack_flat) {
        free(flat);
    }
    if (lengths != stack_lengths) {
        free(lengths);
    }
    return result;
}

static PyObject *fast_decode_one(PyObject *Py_UNUSED(self), PyObject *args) {
    if (ensure_inited() < 0) {
        return NULL;
    }
    unsigned long long handle = 0;
    PyObject *ids_obj = NULL;
    int skip_special = 0;
    if (!PyArg_ParseTuple(args, "KOp", &handle, &ids_obj, &skip_special)) {
        return NULL;
    }
    if (PyUnicode_Check(ids_obj) || PyBytes_Check(ids_obj) || PyByteArray_Check(ids_obj)) {
        PyErr_SetString(PyExc_TypeError, "token IDs must be integers");
        return NULL;
    }
    PyObject *fast_seq = PySequence_Fast(ids_obj, "token IDs must be a sequence of integers");
    if (!fast_seq) {
        return NULL;
    }
    PyObject *text = decode_rows(handle, NULL, fast_seq, 1, skip_special, 1);
    Py_DECREF(fast_seq);
    return text;
}

static PyObject *fast_decode_batch(PyObject *Py_UNUSED(self), PyObject *args) {
    if (ensure_inited() < 0) {
        return NULL;
    }
    unsigned long long handle = 0;
    PyObject *batch_obj = NULL;
    int skip_special = 0;
    int threads = 0;
    if (!PyArg_ParseTuple(args, "KOpi", &handle, &batch_obj, &skip_special, &threads)) {
        return NULL;
    }
    if (!PyList_Check(batch_obj) && !PyTuple_Check(batch_obj)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    Py_ssize_t nrows = seq_size(batch_obj, PyList_Check(batch_obj));
    if (nrows < 0) {
        return NULL;
    }
    if (nrows == 0) {
        return PyList_New(0);
    }
    return decode_rows(handle, batch_obj, NULL, nrows, skip_special, threads);
}

static PyObject *fast_normalize(PyObject *Py_UNUSED(self), PyObject *text_obj) {
    if (ensure_inited() < 0) {
        return NULL;
    }
    if (!PyUnicode_Check(text_obj)) {
        PyErr_SetString(PyExc_TypeError, "text must be a string");
        return NULL;
    }
    Py_ssize_t len = 0;
    const char *ptr = PyUnicode_AsUTF8AndSize(text_obj, &len);
    if (!ptr) {
        return NULL;
    }
    char stack_out[BNTOK_STACK_BYTES];
    char *allocated = NULL;
    int large = len > BNTOK_GIL_BYTES;
    PyThreadState *state = large ? release_gil(large) : NULL;
    long long size = g_normalize(ptr, (long long)len, stack_out, BNTOK_STACK_BYTES, &allocated);
    reacquire_gil(state, large);
    if (size < 0) {
        PyErr_SetString(PyExc_MemoryError, "normalized text is too large");
        return NULL;
    }
    PyObject *result = PyUnicode_DecodeUTF8(
        allocated ? allocated : stack_out, (Py_ssize_t)size, "strict");
    if (allocated) {
        g_free(allocated);
    }
    return result;
}

static PyObject *fast_large_calls(PyObject *Py_UNUSED(self), PyObject *delta_obj) {
    long delta = PyLong_AsLong(delta_obj);
    if (delta == -1 && PyErr_Occurred()) {
        return NULL;
    }
    g_large_calls += delta;
    return PyLong_FromLong(g_large_calls);
}

/* Increment, call, and decrement entirely in C so Ctrl-C cannot leave the count raised. */
static PyObject *fast_call_large(PyObject *Py_UNUSED(self), PyObject *args) {
    Py_ssize_t n = PyTuple_Size(args);
    if (n < 1) {
        PyErr_SetString(PyExc_TypeError, "call_large requires a callable");
        return NULL;
    }
    PyObject *fn = PyTuple_GetItem(args, 0);
    PyObject *call_args = PyTuple_GetSlice(args, 1, n);
    if (!call_args) {
        return NULL;
    }
    g_large_calls++;
    PyObject *result = PyObject_CallObject(fn, call_args);
    g_large_calls--;
    Py_DECREF(call_args);
    return result;
}

static PyObject *build_offset_row(const char *pairs, Py_ssize_t count) {
    PyObject *row = PyList_New(count);
    if (!row) {
        return NULL;
    }
    for (Py_ssize_t j = 0; j < count; j++) {
        uint32_t pair[2];
        memcpy(pair, pairs + j * (Py_ssize_t)sizeof(pair), sizeof(pair));
        PyObject *start = new_int(pair[0]);
        PyObject *end = new_int(pair[1]);
        PyObject *tuple = start && end ? PyTuple_Pack(2, start, end) : NULL;
        Py_XDECREF(start);
        Py_XDECREF(end);
        if (!tuple || PyList_SetItem(row, j, tuple) < 0) {
            Py_DECREF(row);
            return NULL;
        }
    }
    return row;
}

static PyObject *fast_build_offset_lists(PyObject *Py_UNUSED(self), PyObject *args) {
    const char *pairs = NULL;
    const char *row_lengths = NULL;
    Py_ssize_t pairs_size = 0;
    Py_ssize_t lengths_size = 0;
    Py_ssize_t width = 0;
    if (!PyArg_ParseTuple(
            args, "y#y#n", &pairs, &pairs_size, &row_lengths, &lengths_size, &width)) {
        return NULL;
    }
    Py_ssize_t rows = lengths_size / (Py_ssize_t)sizeof(uint32_t);
    Py_ssize_t total = pairs_size / (Py_ssize_t)(2 * sizeof(uint32_t));
    PyObject *outer = PyList_New(rows);
    Py_ssize_t pos = 0;
    for (Py_ssize_t i = 0; outer && i < rows; i++) {
        uint32_t length = 0;
        memcpy(&length, row_lengths + i * (Py_ssize_t)sizeof(uint32_t), sizeof(length));
        Py_ssize_t count = width > 0 ? width : (Py_ssize_t)length;
        if (count > total - pos) {
            PyErr_SetString(PyExc_RuntimeError, "offsets do not match the rows");
            Py_CLEAR(outer);
            break;
        }
        PyObject *row = build_offset_row(pairs + pos * (Py_ssize_t)(2 * sizeof(uint32_t)), count);
        if (!row || PyList_SetItem(outer, i, row) < 0) {
            Py_CLEAR(outer);
        }
        pos += count;
    }
    return outer;
}

static PyMethodDef fast_methods[] = {
    {"init", fast_init, METH_O, "Initialize Go shared library symbols."},
    {"encode_one", fast_encode_one, METH_VARARGS, "Encode one text into a list of token IDs."},
    {"count_one", fast_count_one, METH_VARARGS, "Count token IDs for one text."},
    {"encode_batch", fast_encode_batch, METH_VARARGS, "Encode a sequence of texts."},
    {"count_batch", fast_count_batch, METH_VARARGS, "Count token IDs for a sequence of texts."},
    {"decode_one", fast_decode_one, METH_VARARGS, "Decode a sequence of token IDs."},
    {"decode_batch", fast_decode_batch, METH_VARARGS, "Decode a batch of token ID lists."},
    {"pack_utf8", fast_pack_utf8, METH_O, "Pack texts into UTF-8 payload bytes and uint32 lengths."},
    {"normalize", fast_normalize, METH_O, "Normalize one text as the model does."},
    {"large_calls", fast_large_calls, METH_O,
     "Add to the number of large native calls running without the GIL and return it."},
    {"call_large", fast_call_large, METH_VARARGS,
     "Call a function while counting it as a large native call without the GIL."},
    {"build_offset_lists", fast_build_offset_lists, METH_VARARGS,
     "Build lists of (start, end) tuples from native offset pairs."},
    {NULL, NULL, 0, NULL},
};

static void fast_free(void *Py_UNUSED(module)) {
    for (size_t i = 0; i < BNTOK_INT_CACHE_SIZE; i++) {
        Py_CLEAR(g_int_cache[i]);
    }
}

static struct PyModuleDef fastmodule = {
    PyModuleDef_HEAD_INIT,
    "_fast",
    "CPython Stable ABI fast bridge to banglatok's Go shared library.",
    -1,
    fast_methods,
    NULL,
    NULL,
    NULL,
    fast_free,
};

PyMODINIT_FUNC PyInit__fast(void) {
    return PyModule_Create(&fastmodule);
}
