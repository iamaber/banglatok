#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030A0000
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
        return NULL;
    }
    MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, wlen);
    HMODULE mod = LoadLibraryW(wpath);
    free(wpath);
    return mod;
}
static void *bntok_dlsym(bntok_lib_t lib, const char *sym) {
    return (void *)GetProcAddress(lib, sym);
}
#else
#include <dlfcn.h>
typedef void *bntok_lib_t;
static bntok_lib_t bntok_dlopen(const char *path) {
    return dlopen(path, RTLD_LAZY | RTLD_LOCAL);
}
static void *bntok_dlsym(bntok_lib_t lib, const char *sym) {
    return dlsym(lib, sym);
}
#endif

enum {
    BNTOK_CLOSED = -1,
    BNTOK_INVALID = -2,
    BNTOK_LENGTHS = -3,
    BNTOK_TOO_LARGE = -4,
    BNTOK_DECODE_INVALID_ID = -5,
    BNTOK_DECODE_INVALID_UTF8 = -6
};

#define BNTOK_MAX_PAYLOAD ((size_t)0x7fffffffU)
#define BNTOK_STACK_IDS 1024
#define BNTOK_STACK_BYTES 4096
#define BNTOK_STACK_ITEMS 256
#define BNTOK_STACK_PAYLOAD 8192
#define BNTOK_INT_CACHE_SIZE 65536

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
typedef void (*fn_free)(void *ptr);

static int g_inited = 0;
static fn_encode_into g_encode_into = NULL;
static fn_encode_one g_encode_one = NULL;
static fn_encode_batch g_encode_batch = NULL;
static fn_count_batch g_count_batch = NULL;
static fn_decode_batch g_decode_batch = NULL;
static fn_free g_free = NULL;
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

static int ensure_inited(void) {
    if (!g_inited) {
        PyErr_SetString(PyExc_RuntimeError, "banglatok._fast is not initialized");
        return -1;
    }
    return 0;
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
        PyErr_Format(PyExc_OSError, "failed to load native library: %s", path);
        return NULL;
    }
    fn_encode_into enc_into = (fn_encode_into)bntok_dlsym(lib, "bntok_encode_into");
    fn_encode_one enc_one = (fn_encode_one)bntok_dlsym(lib, "bntok_encode_one");
    fn_encode_batch enc_batch = (fn_encode_batch)bntok_dlsym(lib, "bntok_encode_batch");
    fn_count_batch cnt_batch = (fn_count_batch)bntok_dlsym(lib, "bntok_count_batch");
    fn_decode_batch dec_batch = (fn_decode_batch)bntok_dlsym(lib, "bntok_decode_batch");
    fn_free fn_fr = (fn_free)bntok_dlsym(lib, "bntok_free");
    if (!enc_into || !enc_one || !enc_batch || !cnt_batch || !dec_batch || !fn_fr) {
        PyErr_SetString(PyExc_RuntimeError, "missing expected symbols in Go shared library");
        return NULL;
    }
    g_encode_into = enc_into;
    g_encode_one = enc_one;
    g_encode_batch = enc_batch;
    g_count_batch = cnt_batch;
    g_decode_batch = dec_batch;
    g_free = fn_fr;
    g_inited = 1;
    Py_RETURN_NONE;
}

static PyObject *build_int_list(const uint32_t *values, Py_ssize_t count) {
    PyObject *list = PyList_New(count);
    if (!list) {
        return NULL;
    }
    for (Py_ssize_t i = 0; i < count; i++) {
        uint32_t v = values[i];
        PyObject *item = NULL;
        if (v < BNTOK_INT_CACHE_SIZE) {
            item = g_int_cache[v];
            if (item != NULL) {
                Py_INCREF(item);
            } else {
                item = PyLong_FromUnsignedLong((unsigned long)v);
                if (!item) {
                    Py_DECREF(list);
                    return NULL;
                }
                Py_INCREF(item);
                g_int_cache[v] = item;
            }
        } else {
            item = PyLong_FromUnsignedLong((unsigned long)v);
            if (!item) {
                Py_DECREF(list);
                return NULL;
            }
        }
        if (PyList_SetItem(list, i, item) < 0) {
            Py_DECREF(list);
            return NULL;
        }
    }
    return list;
}

static PyObject *fast_encode_one(PyObject *Py_UNUSED(self), PyObject *args) {
    if (ensure_inited() < 0) {
        return NULL;
    }
    unsigned long long handle = 0;
    PyObject *text_obj = NULL;
    if (!PyArg_ParseTuple(args, "KO", &handle, &text_obj)) {
        return NULL;
    }
    if (!PyUnicode_Check(text_obj)) {
        PyErr_SetString(PyExc_TypeError, "text must be a string");
        return NULL;
    }
    Py_ssize_t text_len = 0;
    const char *text_ptr = PyUnicode_AsUTF8AndSize(text_obj, &text_len);
    if (!text_ptr) {
        return NULL;
    }
    if ((size_t)text_len > BNTOK_MAX_PAYLOAD) {
        PyErr_SetString(PyExc_ValueError, "encode input exceeds 2 GiB");
        return NULL;
    }

    uint32_t stack_buf[BNTOK_STACK_IDS];
    uint32_t *allocated = NULL;
    long long count = 0;
    Py_BEGIN_ALLOW_THREADS
    count = g_encode_one(
        handle, text_ptr, (int)text_len, stack_buf, BNTOK_STACK_IDS, &allocated);
    Py_END_ALLOW_THREADS

    if (allocated != NULL && (count < 0 || (unsigned long long)count > BNTOK_MAX_PAYLOAD)) {
        g_free(allocated);
        PyErr_SetString(PyExc_ValueError, "native encoder returned an inconsistent ID count");
        return NULL;
    }
    if (allocated == NULL && count < 0) {
        return raise_encode_error(count);
    }
    const uint32_t *res = allocated ? allocated : stack_buf;
    PyObject *result = build_int_list(res, (Py_ssize_t)count);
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
    PyObject *text_obj = NULL;
    if (!PyArg_ParseTuple(args, "KO", &handle, &text_obj)) {
        return NULL;
    }
    if (!PyUnicode_Check(text_obj)) {
        PyErr_SetString(PyExc_TypeError, "text must be a string");
        return NULL;
    }
    Py_ssize_t text_len = 0;
    const char *text_ptr = PyUnicode_AsUTF8AndSize(text_obj, &text_len);
    if (!text_ptr) {
        return NULL;
    }
    if ((size_t)text_len > BNTOK_MAX_PAYLOAD) {
        PyErr_SetString(PyExc_ValueError, "encode input exceeds 2 GiB");
        return NULL;
    }
    long long count = 0;
    Py_BEGIN_ALLOW_THREADS
    count = g_encode_into(handle, text_ptr, (int)text_len, NULL, 0);
    Py_END_ALLOW_THREADS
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

static int pack_text_sequence(
    PyObject *texts_obj, packed_utf8_t *out, char *stack_data, size_t stack_data_cap,
    uint32_t *stack_lengths, Py_ssize_t stack_len_cap) {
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
    Py_ssize_t count = is_list ? PyList_Size(fast_seq) : PyTuple_Size(fast_seq);
    out->count = count;
    if (count == 0) {
        Py_DECREF(fast_seq);
        return 0;
    }
    if ((size_t)count > BNTOK_MAX_PAYLOAD / 4) {
        Py_DECREF(fast_seq);
        PyErr_SetString(PyExc_ValueError, "encode input exceeds 2 GiB");
        return -1;
    }

    utf8_slice_t stack_items[BNTOK_STACK_ITEMS];
    utf8_slice_t *items = stack_items;
    if (count > BNTOK_STACK_ITEMS) {
        items = (utf8_slice_t *)malloc((size_t)count * sizeof(utf8_slice_t));
        if (!items) {
            Py_DECREF(fast_seq);
            PyErr_NoMemory();
            return -1;
        }
    }

    size_t budget = BNTOK_MAX_PAYLOAD - 4 * (size_t)count;
    size_t total = 0;
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject *item = seq_borrowed_item(fast_seq, i, is_list);
        if (!PyUnicode_Check(item)) {
            if (items != stack_items) {
                free(items);
            }
            Py_DECREF(fast_seq);
            PyErr_SetString(PyExc_TypeError, "text must be a string");
            return -1;
        }
        Py_ssize_t slen = 0;
        const char *sptr = PyUnicode_AsUTF8AndSize(item, &slen);
        if (!sptr) {
            if (items != stack_items) {
                free(items);
            }
            Py_DECREF(fast_seq);
            return -1;
        }
        if ((size_t)slen > budget - total) {
            if (items != stack_items) {
                free(items);
            }
            Py_DECREF(fast_seq);
            PyErr_SetString(PyExc_ValueError, "encode input exceeds 2 GiB");
            return -1;
        }
        items[i].ptr = sptr;
        items[i].len = slen;
        total += (size_t)slen;
    }

    uint32_t *lengths = stack_lengths;
    if (count > stack_len_cap || stack_lengths == NULL) {
        lengths = (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
        if (!lengths) {
            if (items != stack_items) {
                free(items);
            }
            Py_DECREF(fast_seq);
            PyErr_NoMemory();
            return -1;
        }
        out->heap_lengths = 1;
    }

    char *data = stack_data;
    if (total > stack_data_cap || stack_data == NULL) {
        data = total ? (char *)malloc(total) : NULL;
        if (total && !data) {
            if (out->heap_lengths) {
                free(lengths);
            }
            if (items != stack_items) {
                free(items);
            }
            Py_DECREF(fast_seq);
            PyErr_NoMemory();
            return -1;
        }
        out->heap_data = 1;
    }

    size_t pos = 0;
    for (Py_ssize_t i = 0; i < count; i++) {
        Py_ssize_t slen = items[i].len;
        lengths[i] = (uint32_t)slen;
        if (slen > 0) {
            memcpy(data + pos, items[i].ptr, (size_t)slen);
            pos += (size_t)slen;
        }
    }

    if (items != stack_items) {
        free(items);
    }
    Py_DECREF(fast_seq);
    out->data = data;
    out->lengths = lengths;
    out->total_bytes = total;
    return 0;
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
    if (PyUnicode_Check(texts_obj) || PyBytes_Check(texts_obj) || PyByteArray_Check(texts_obj)) {
        PyErr_SetString(PyExc_TypeError, "texts must be a sequence of strings, not a single string");
        return NULL;
    }
    PyObject *fast_seq = PySequence_Fast(texts_obj, "texts must be a sequence of strings");
    if (!fast_seq) {
        return NULL;
    }
    int is_list = PyList_Check(fast_seq);
    Py_ssize_t count = is_list ? PyList_Size(fast_seq) : PyTuple_Size(fast_seq);
    if (count == 0) {
        Py_DECREF(fast_seq);
        PyObject *empty = PyBytes_FromStringAndSize("", 0);
        if (!empty) {
            return NULL;
        }
        PyObject *res = Py_BuildValue("(OO)", empty, empty);
        Py_DECREF(empty);
        return res;
    }
    if ((size_t)count > BNTOK_MAX_PAYLOAD / 4) {
        Py_DECREF(fast_seq);
        PyErr_SetString(PyExc_ValueError, "encode input exceeds 2 GiB");
        return NULL;
    }

    utf8_slice_t stack_items[BNTOK_STACK_ITEMS];
    utf8_slice_t *items = stack_items;
    if (count > BNTOK_STACK_ITEMS) {
        items = (utf8_slice_t *)malloc((size_t)count * sizeof(utf8_slice_t));
        if (!items) {
            Py_DECREF(fast_seq);
            return PyErr_NoMemory();
        }
    }

    size_t budget = BNTOK_MAX_PAYLOAD - 4 * (size_t)count;
    size_t total = 0;
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject *item = seq_borrowed_item(fast_seq, i, is_list);
        if (!PyUnicode_Check(item)) {
            if (items != stack_items) {
                free(items);
            }
            Py_DECREF(fast_seq);
            PyErr_SetString(PyExc_TypeError, "text must be a string");
            return NULL;
        }
        Py_ssize_t slen = 0;
        const char *sptr = PyUnicode_AsUTF8AndSize(item, &slen);
        if (!sptr) {
            if (items != stack_items) {
                free(items);
            }
            Py_DECREF(fast_seq);
            return NULL;
        }
        if ((size_t)slen > budget - total) {
            if (items != stack_items) {
                free(items);
            }
            Py_DECREF(fast_seq);
            PyErr_SetString(PyExc_ValueError, "encode input exceeds 2 GiB");
            return NULL;
        }
        items[i].ptr = sptr;
        items[i].len = slen;
        total += (size_t)slen;
    }

    PyObject *data_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)total);
    PyObject *lens_obj = PyBytes_FromStringAndSize(NULL, count * (Py_ssize_t)sizeof(uint32_t));
    if (!data_obj || !lens_obj) {
        Py_XDECREF(data_obj);
        Py_XDECREF(lens_obj);
        if (items != stack_items) {
            free(items);
        }
        Py_DECREF(fast_seq);
        return NULL;
    }
    char *dst = PyBytes_AsString(data_obj);
    uint32_t *ldst = (uint32_t *)PyBytes_AsString(lens_obj);
    size_t pos = 0;
    for (Py_ssize_t i = 0; i < count; i++) {
        Py_ssize_t slen = items[i].len;
        ldst[i] = (uint32_t)slen;
        if (slen > 0) {
            memcpy(dst + pos, items[i].ptr, (size_t)slen);
            pos += (size_t)slen;
        }
    }
    if (items != stack_items) {
        free(items);
    }
    Py_DECREF(fast_seq);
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
    long long total_ids = 0;
    Py_BEGIN_ALLOW_THREADS
    total_ids = g_encode_batch(
        handle, packed.data, (int)packed.total_bytes, packed.lengths, (int)packed.count, threads,
        0, 0, 0, stack_out, BNTOK_STACK_IDS, &allocated);
    Py_END_ALLOW_THREADS

    if (allocated != NULL && (total_ids < 0 || (unsigned long long)total_ids > BNTOK_MAX_PAYLOAD)) {
        g_free(allocated);
        free_packed_utf8(&packed);
        PyErr_SetString(PyExc_ValueError, "native batch returned an inconsistent ID count");
        return NULL;
    }
    if (allocated == NULL && total_ids < 0) {
        free_packed_utf8(&packed);
        return raise_batch_error(total_ids);
    }

    const uint32_t *res = allocated ? allocated : stack_out;
    PyObject *outer = PyList_New(packed.count);
    if (!outer) {
        if (allocated) {
            g_free(allocated);
        }
        free_packed_utf8(&packed);
        return NULL;
    }
    size_t pos = 0;
    for (Py_ssize_t i = 0; i < packed.count; i++) {
        uint32_t row_len = packed.lengths[i];
        PyObject *row = build_int_list(res + pos, (Py_ssize_t)row_len);
        if (!row) {
            Py_DECREF(outer);
            if (allocated) {
                g_free(allocated);
            }
            free_packed_utf8(&packed);
            return NULL;
        }
        if (PyList_SetItem(outer, i, row) < 0) {
            Py_DECREF(outer);
            if (allocated) {
                g_free(allocated);
            }
            free_packed_utf8(&packed);
            return NULL;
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

    long long status = 0;
    Py_BEGIN_ALLOW_THREADS
    status = g_count_batch(
        handle, packed.data, (int)packed.total_bytes, packed.lengths, (int)packed.count, threads);
    Py_END_ALLOW_THREADS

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
            PyErr_SetString(PyExc_TypeError, "token IDs must be integers");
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

static int parse_id_items(PyObject *seq, int is_list, Py_ssize_t count, uint32_t *dst) {
    int overflow = 0;
    for (Py_ssize_t i = 0; i < count; i++) {
        if (item_to_u32(seq_borrowed_item(seq, i, is_list), &dst[i], &overflow) < 0) {
            return -1;
        }
    }
    if (overflow) {
        PyErr_SetString(PyExc_ValueError, "invalid or reserved token ID");
        return -1;
    }
    return 0;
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
    int is_list = PyList_Check(fast_seq);
    Py_ssize_t count = is_list ? PyList_Size(fast_seq) : PyTuple_Size(fast_seq);
    if ((size_t)count > BNTOK_MAX_PAYLOAD) {
        Py_DECREF(fast_seq);
        PyErr_SetString(PyExc_ValueError, "decode input exceeds 2 GiB");
        return NULL;
    }

    uint32_t stack_ids[BNTOK_STACK_IDS];
    uint32_t *id_buf = stack_ids;
    if (count > BNTOK_STACK_IDS) {
        id_buf = (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
        if (!id_buf) {
            Py_DECREF(fast_seq);
            return PyErr_NoMemory();
        }
    }
    if (parse_id_items(fast_seq, is_list, count, id_buf) < 0) {
        if (id_buf != stack_ids) {
            free(id_buf);
        }
        Py_DECREF(fast_seq);
        return NULL;
    }
    Py_DECREF(fast_seq);

    uint32_t row_len = (uint32_t)count;
    char stack_out[BNTOK_STACK_BYTES];
    char *allocated = NULL;
    long long out_size = 0;
    Py_BEGIN_ALLOW_THREADS
    out_size = g_decode_batch(
        handle, count ? id_buf : NULL, (int)count, &row_len, 1, skip_special ? 1 : 0, 1, stack_out,
        BNTOK_STACK_BYTES, &allocated);
    Py_END_ALLOW_THREADS

    if (id_buf != stack_ids) {
        free(id_buf);
    }
    if (allocated != NULL && (out_size < 0 || (unsigned long long)out_size > BNTOK_MAX_PAYLOAD)) {
        g_free(allocated);
        PyErr_SetString(PyExc_ValueError, "native decode returned an inconsistent byte count");
        return NULL;
    }
    if (allocated == NULL && out_size < 0) {
        return raise_decode_error(out_size);
    }

    const char *res = allocated ? allocated : stack_out;
    PyObject *text = PyUnicode_DecodeUTF8(res, (Py_ssize_t)out_size, "strict");
    if (allocated) {
        g_free(allocated);
    }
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
    int is_list = PyList_Check(batch_obj);
    Py_ssize_t nrows = is_list ? PyList_Size(batch_obj) : PyTuple_Size(batch_obj);
    if (nrows == 0) {
        return PyList_New(0);
    }
    if ((size_t)nrows > BNTOK_MAX_PAYLOAD) {
        PyErr_SetString(PyExc_ValueError, "decode input exceeds 2 GiB");
        return NULL;
    }

    size_t total_ids = 0;
    for (Py_ssize_t i = 0; i < nrows; i++) {
        PyObject *row = seq_borrowed_item(batch_obj, i, is_list);
        if (!PyList_Check(row) && !PyTuple_Check(row)) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        Py_ssize_t rlen = PyList_Check(row) ? PyList_Size(row) : PyTuple_Size(row);
        if ((size_t)rlen > BNTOK_MAX_PAYLOAD - total_ids) {
            PyErr_SetString(PyExc_ValueError, "decode input exceeds 2 GiB");
            return NULL;
        }
        total_ids += (size_t)rlen;
    }

    uint32_t stack_lengths[BNTOK_STACK_ITEMS];
    uint32_t *lengths = stack_lengths;
    if (nrows > BNTOK_STACK_ITEMS) {
        lengths = (uint32_t *)malloc((size_t)nrows * sizeof(uint32_t));
        if (!lengths) {
            return PyErr_NoMemory();
        }
    }

    uint32_t stack_flat[BNTOK_STACK_IDS];
    uint32_t *flat = stack_flat;
    if (total_ids > BNTOK_STACK_IDS) {
        flat = (uint32_t *)malloc(total_ids * sizeof(uint32_t));
        if (!flat) {
            if (lengths != stack_lengths) {
                free(lengths);
            }
            return PyErr_NoMemory();
        }
    }

    size_t pos = 0;
    int saw_overflow = 0;
    for (Py_ssize_t i = 0; i < nrows; i++) {
        PyObject *row = seq_borrowed_item(batch_obj, i, is_list);
        int row_is_list = PyList_Check(row);
        Py_ssize_t rlen = row_is_list ? PyList_Size(row) : PyTuple_Size(row);
        lengths[i] = (uint32_t)rlen;
        for (Py_ssize_t j = 0; j < rlen; j++) {
            uint32_t val = 0;
            if (item_to_u32(seq_borrowed_item(row, j, row_is_list), &val, &saw_overflow) < 0) {
                if (flat != stack_flat) {
                    free(flat);
                }
                if (lengths != stack_lengths) {
                    free(lengths);
                }
                return NULL;
            }
            if (!saw_overflow) {
                flat[pos++] = val;
            }
        }
    }
    if (saw_overflow) {
        if (flat != stack_flat) {
            free(flat);
        }
        if (lengths != stack_lengths) {
            free(lengths);
        }
        PyErr_SetString(PyExc_ValueError, "invalid or reserved token ID");
        return NULL;
    }

    char stack_out[BNTOK_STACK_BYTES];
    char *allocated = NULL;
    long long out_size = 0;
    Py_BEGIN_ALLOW_THREADS
    out_size = g_decode_batch(
        handle, total_ids ? flat : NULL, (int)total_ids, lengths, (int)nrows,
        skip_special ? 1 : 0, threads, stack_out, BNTOK_STACK_BYTES, &allocated);
    Py_END_ALLOW_THREADS

    if (flat != stack_flat) {
        free(flat);
    }
    if (allocated != NULL && (out_size < 0 || (unsigned long long)out_size > BNTOK_MAX_PAYLOAD)) {
        g_free(allocated);
        if (lengths != stack_lengths) {
            free(lengths);
        }
        PyErr_SetString(PyExc_ValueError, "native decode returned an inconsistent byte count");
        return NULL;
    }
    if (allocated == NULL && out_size < 0) {
        if (lengths != stack_lengths) {
            free(lengths);
        }
        return raise_decode_error(out_size);
    }

    const char *res = allocated ? allocated : stack_out;
    PyObject *out_list = PyList_New(nrows);
    if (!out_list) {
        if (allocated) {
            g_free(allocated);
        }
        if (lengths != stack_lengths) {
            free(lengths);
        }
        return NULL;
    }

    size_t byte_pos = 0;
    for (Py_ssize_t i = 0; i < nrows; i++) {
        uint32_t blen = lengths[i];
        PyObject *s = PyUnicode_DecodeUTF8(res + byte_pos, (Py_ssize_t)blen, "strict");
        if (!s) {
            Py_DECREF(out_list);
            if (allocated) {
                g_free(allocated);
            }
            if (lengths != stack_lengths) {
                free(lengths);
            }
            return NULL;
        }
        if (PyList_SetItem(out_list, i, s) < 0) {
            Py_DECREF(out_list);
            if (allocated) {
                g_free(allocated);
            }
            if (lengths != stack_lengths) {
                free(lengths);
            }
            return NULL;
        }
        byte_pos += blen;
    }

    if (allocated) {
        g_free(allocated);
    }
    if (lengths != stack_lengths) {
        free(lengths);
    }
    return out_list;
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
