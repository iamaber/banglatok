// Package main exposes the Go tokenizer through owned C buffers.
package main

/*
#include <stdint.h>
#include <stdlib.h>

// Unlike C.malloc, failure returns NULL instead of crashing the process.
static uint32_t *bntok_alloc_ids(size_t n) {
	if (n > SIZE_MAX / sizeof(uint32_t)) {
		return NULL;
	}
	return malloc(n * sizeof(uint32_t));
}

static char *bntok_alloc_bytes(size_t n) {
	return malloc(n);
}
*/
import "C"

import (
	"errors"
	"math"
	"unsafe"

	"github.com/iamaber/banglatok/internal/native"
	"github.com/iamaber/banglatok/tokenizer"
)

var registry native.Registry

const (
	encodeClosed      = -1
	encodeInvalid     = -2
	encodeLengths     = -3
	encodeTooLarge    = -4
	decodeInvalidID   = -5
	decodeInvalidUTF8 = -6
)

// bntok_encode_into encodes one UTF-8 text into a caller-owned uint32 buffer.
// It returns the ID count; a count above capacity means retry with that size.
// Input and output memory are only used during the call.
//
//export bntok_encode_into
func bntok_encode_into(handle C.ulonglong, data *C.char, length C.int, out *C.uint32_t, capacity C.int) C.longlong {
	if length < 0 || capacity < 0 || (data == nil && length != 0) || (out == nil && capacity != 0) {
		return encodeInvalid
	}
	text := unsafe.String((*byte)(unsafe.Pointer(data)), int(length))
	ids := unsafe.Slice((*uint32)(unsafe.Pointer(out)), int(capacity))
	n, err := registry.EncodeInto(uint64(handle), text, ids)
	if err != nil {
		return encodeClosed
	}
	return C.longlong(n)
}

// bntok_encode_one encodes one UTF-8 text in a single pass. IDs go to out when
// capacity is large enough, otherwise to a malloc'd *allocated that the caller
// frees with bntok_free. Input and output memory are only used during the call.
//
//export bntok_encode_one
func bntok_encode_one(handle C.ulonglong, data *C.char, length C.int, out *C.uint32_t, capacity C.int, allocated **C.uint32_t) C.longlong {
	if length < 0 || capacity < 0 || allocated == nil || (data == nil && length != 0) || (out == nil && capacity != 0) {
		return encodeInvalid
	}
	*allocated = nil
	text := unsafe.String((*byte)(unsafe.Pointer(data)), int(length))
	encoded, err := registry.EncodeOne(uint64(handle), text)
	if err != nil {
		if errors.Is(err, native.ErrBatchSize) {
			return encodeTooLarge
		}
		return encodeClosed
	}
	n := encoded.Len()
	if n == 0 {
		encoded.Release()
		return 0
	}
	if n > int(capacity) {
		out = C.bntok_alloc_ids(C.size_t(n))
		if out == nil {
			encoded.Release()
			return encodeTooLarge
		}
		*allocated = out
	}
	encoded.Write(unsafe.Slice((*uint32)(unsafe.Pointer(out)), n))
	return C.longlong(n)
}

func clampLayoutDim(v C.longlong) int {
	if v > math.MaxInt {
		return math.MaxInt
	}
	if v < math.MinInt {
		return math.MinInt
	}
	return int(v)
}

func makeLayout(maxLength C.longlong, special C.int, width C.longlong) native.Layout {
	layout := native.Layout{
		MaxLength: clampLayoutDim(maxLength),
		Special:   special&1 != 0,
		LeftPad:   special&2 != 0,
		Width:     clampLayoutDim(width),
	}
	if width > 0 && maxLength > width && layout.MaxLength <= layout.Width {
		layout.Width = layout.MaxLength - 1
	}
	return layout
}

func batchErrorStatus(err error) C.longlong {
	switch {
	case errors.Is(err, native.ErrBatchLengths):
		return encodeLengths
	case errors.Is(err, native.ErrLayout):
		return encodeInvalid
	case errors.Is(err, native.ErrBatchSize):
		return encodeTooLarge
	default:
		return encodeClosed
	}
}

// bntok_encode_batch encodes count consecutive texts of data, given as byte
// lengths, with up to threads workers (every CPU when threads <= 0), and
// shapes the rows as native.Layout describes. It overwrites lengths with each
// row's unpadded length and returns the number of IDs written, or a negative
// status. IDs go to out when capacity is large enough, otherwise to a malloc'd
// *allocated that the caller frees with bntok_free. Memory is only used during
// the call.
//
//export bntok_encode_batch
func bntok_encode_batch(handle C.ulonglong, data *C.char, length C.int, lengths *C.uint32_t, count C.int, threads C.int,
	maxLength C.longlong, special C.int, width C.longlong, out *C.uint32_t, capacity C.int, allocated **C.uint32_t) C.longlong {
	if length < 0 || count < 0 || capacity < 0 || allocated == nil ||
		(data == nil && length != 0) || (lengths == nil && count != 0) || (out == nil && capacity != 0) {
		return encodeInvalid
	}
	*allocated = nil
	text := unsafe.String((*byte)(unsafe.Pointer(data)), int(length))
	rows := unsafe.Slice((*uint32)(unsafe.Pointer(lengths)), int(count))
	layout := makeLayout(maxLength, special, width)
	batch, err := registry.EncodeBatch(uint64(handle), text, rows, int(threads), layout)
	if err != nil {
		return batchErrorStatus(err)
	}
	size := batch.Size()
	if size > int(capacity) {
		out = C.bntok_alloc_ids(C.size_t(size))
		if out == nil {
			batch.Release()
			return encodeTooLarge
		}
		*allocated = out
	}
	batch.Write(unsafe.Slice((*uint32)(unsafe.Pointer(out)), size), rows)
	return C.longlong(size)
}

//export bntok_encode_pair_batch
func bntok_encode_pair_batch(
	handle C.ulonglong,
	dataA *C.char, lengthA C.int, lengthsA *C.uint32_t,
	dataB *C.char, lengthB C.int, lengthsB *C.uint32_t,
	count C.int, threads C.int,
	maxLength C.longlong, special C.int, width C.longlong,
	out *C.uint32_t, capacity C.int, allocated **C.uint32_t,
) C.longlong {
	if lengthA < 0 || lengthB < 0 || count < 0 || capacity < 0 || allocated == nil ||
		(dataA == nil && lengthA != 0) || (dataB == nil && lengthB != 0) ||
		(lengthsA == nil && count != 0) || (lengthsB == nil && count != 0) ||
		(out == nil && capacity != 0) {
		return encodeInvalid
	}
	*allocated = nil
	textA := unsafe.String((*byte)(unsafe.Pointer(dataA)), int(lengthA))
	textB := unsafe.String((*byte)(unsafe.Pointer(dataB)), int(lengthB))
	rowsA := unsafe.Slice((*uint32)(unsafe.Pointer(lengthsA)), int(count))
	rowsB := unsafe.Slice((*uint32)(unsafe.Pointer(lengthsB)), int(count))
	layout := makeLayout(maxLength, special, width)
	batch, err := registry.EncodePairBatch(uint64(handle), textA, rowsA, textB, rowsB, int(threads), layout)
	if err != nil {
		return batchErrorStatus(err)
	}
	size := batch.Size()
	if size > int(capacity) {
		out = C.bntok_alloc_ids(C.size_t(size))
		if out == nil {
			batch.Release()
			return encodeTooLarge
		}
		*allocated = out
	}
	batch.Write(unsafe.Slice((*uint32)(unsafe.Pointer(out)), size), rowsA, rowsB)
	return C.longlong(size)
}

// bntok_widen_batch converts count rows of width IDs, padded as the encode
// batch functions pad them, into caller-owned int64 input IDs and attention mask
// of count*width values each. rowLengths holds each row's unpadded length.
//
//export bntok_widen_batch
func bntok_widen_batch(ids *C.uint32_t, rowLengths *C.uint32_t, count C.int, width C.int, leftPad C.int, threads C.int,
	outIDs *C.int64_t, outMask *C.int64_t) C.longlong {
	if count < 0 || width < 0 {
		return encodeInvalid
	}
	total := int64(count) * int64(width)
	if total > math.MaxInt32 {
		return encodeTooLarge
	}
	if (rowLengths == nil && count != 0) || (total != 0 && (ids == nil || outIDs == nil || outMask == nil)) {
		return encodeInvalid
	}
	err := native.WidenBatch(
		unsafe.Slice((*uint32)(unsafe.Pointer(ids)), int(total)),
		unsafe.Slice((*uint32)(unsafe.Pointer(rowLengths)), int(count)),
		int(width),
		leftPad != 0,
		int(threads),
		unsafe.Slice((*int64)(unsafe.Pointer(outIDs)), int(total)),
		unsafe.Slice((*int64)(unsafe.Pointer(outMask)), int(total)),
	)
	if err != nil {
		return batchErrorStatus(err)
	}
	return 0
}

//export bntok_offsets_batch
func bntok_offsets_batch(
	handle C.ulonglong,
	ids *C.uint32_t, totalIDs C.int,
	rowLengths *C.uint32_t, splitLengths *C.uint32_t,
	count C.int, width C.int, flags C.int, threads C.int,
	out *C.int32_t,
) C.longlong {
	if totalIDs < 0 || count < 0 || width < 0 ||
		(ids == nil && totalIDs != 0) ||
		(rowLengths == nil && count != 0) ||
		(out == nil && totalIDs != 0) {
		return encodeInvalid
	}
	if int64(totalIDs) > math.MaxInt32/2 || int64(totalIDs) > math.MaxInt/2 {
		return encodeTooLarge
	}
	flat := unsafe.Slice((*uint32)(unsafe.Pointer(ids)), int(totalIDs))
	rows := unsafe.Slice((*uint32)(unsafe.Pointer(rowLengths)), int(count))
	var splits []uint32
	if splitLengths != nil {
		splits = unsafe.Slice((*uint32)(unsafe.Pointer(splitLengths)), int(count))
	}
	outSlice := unsafe.Slice((*int32)(unsafe.Pointer(out)), 2*int(totalIDs))
	err := registry.ComputeOffsets(
		uint64(handle),
		flat,
		rows,
		splits,
		int(width),
		flags&2 != 0,
		flags&1 != 0,
		int(threads),
		outSlice,
	)
	if err != nil {
		invalidID, _ := native.ClassifyDecodeError(err)
		switch {
		case errors.Is(err, native.ErrBatchLengths):
			return encodeLengths
		case errors.Is(err, native.ErrLayout):
			return encodeInvalid
		case invalidID:
			return decodeInvalidID
		default:
			return encodeClosed
		}
	}
	return 0
}

//export bntok_count_batch
func bntok_count_batch(handle C.ulonglong, data *C.char, length C.int, lengths *C.uint32_t, count C.int, threads C.int) C.longlong {
	if length < 0 || count < 0 || (data == nil && length != 0) || (lengths == nil && count != 0) {
		return encodeInvalid
	}
	text := unsafe.String((*byte)(unsafe.Pointer(data)), int(length))
	rows := unsafe.Slice((*uint32)(unsafe.Pointer(lengths)), int(count))
	err := registry.CountBatch(uint64(handle), text, rows, int(threads))
	switch {
	case errors.Is(err, native.ErrBatchLengths):
		return encodeLengths
	case err != nil:
		return encodeClosed
	}
	return 0
}

//export bntok_decode_batch
func bntok_decode_batch(handle C.ulonglong, ids *C.uint32_t, totalIDs C.int, lengths *C.uint32_t, count C.int,
	skipSpecial C.int, threads C.int, out *C.char, capacity C.int, allocated **C.char) C.longlong {
	if totalIDs < 0 || count < 0 || capacity < 0 || allocated == nil ||
		(ids == nil && totalIDs != 0) || (lengths == nil && count != 0) || (out == nil && capacity != 0) {
		return encodeInvalid
	}
	*allocated = nil
	flat := unsafe.Slice((*uint32)(unsafe.Pointer(ids)), int(totalIDs))
	rows := unsafe.Slice((*uint32)(unsafe.Pointer(lengths)), int(count))
	batch, err := registry.DecodeBatch(uint64(handle), flat, rows, skipSpecial != 0, int(threads))
	if err != nil {
		invalidID, invalidUTF8 := native.ClassifyDecodeError(err)
		switch {
		case errors.Is(err, native.ErrBatchLengths):
			return encodeLengths
		case errors.Is(err, native.ErrBatchSize):
			return encodeTooLarge
		case invalidID:
			return decodeInvalidID
		case invalidUTF8:
			return decodeInvalidUTF8
		default:
			return encodeClosed
		}
	}
	size := batch.Size()
	if size > int(capacity) {
		out = C.bntok_alloc_bytes(C.size_t(size))
		if out == nil {
			batch.Release()
			return encodeTooLarge
		}
		*allocated = out
	}
	batch.Write(unsafe.Slice((*byte)(unsafe.Pointer(out)), size), rows)
	return C.longlong(size)
}

// bntok_normalize applies tokenizer.Normalize to one UTF-8 text and returns the
// result's byte length. The result goes to out when capacity is large enough,
// otherwise to a malloc'd *allocated that the caller frees with bntok_free.
// Input and output memory are only used during the call.
//
//export bntok_normalize
func bntok_normalize(data *C.char, length C.longlong, out *C.char, capacity C.longlong, allocated **C.char) C.longlong {
	if length < 0 || capacity < 0 || allocated == nil || (data == nil && length != 0) || (out == nil && capacity != 0) {
		return encodeInvalid
	}
	*allocated = nil
	text := tokenizer.Normalize(unsafe.String((*byte)(unsafe.Pointer(data)), int(length)))
	size := len(text)
	if size > int(capacity) {
		out = C.bntok_alloc_bytes(C.size_t(size))
		if out == nil {
			return encodeTooLarge
		}
		*allocated = out
	}
	copy(unsafe.Slice((*byte)(unsafe.Pointer(out)), size), text)
	return C.longlong(size)
}

//export bntok_call
func bntok_call(request *C.char) *C.char {
	return C.CString(string(registry.Call([]byte(C.GoString(request)))))
}

//export bntok_free
func bntok_free(response *C.char) {
	C.free(unsafe.Pointer(response))
}

func main() {}
