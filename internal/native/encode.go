package native

import (
	"math"
	"sync"
)

// Scratch ID buffers are reused across calls; returned data never aliases them.
var scratch = sync.Pool{New: func() any { return new([]int) }}

const maxPooledIDs = 1 << 16

func release(buffer *[]int, ids []int) {
	if cap(ids) <= maxPooledIDs {
		*buffer = ids
		scratch.Put(buffer)
	}
}

// Encoded holds a single text's IDs until Write or Release returns its pooled
// scratch buffer.
type Encoded struct {
	buffer *[]int
	ids    []int
}

// Len reports the number of encoded token IDs.
func (e Encoded) Len() int { return len(e.ids) }

// Write copies the encoded IDs into dst (which must have length at least Len())
// and releases the pooled scratch buffer.
func (e Encoded) Write(dst []uint32) {
	copyIDs(dst, e.ids)
	release(e.buffer, e.ids)
}

// copyIDs narrows the tokenizer's int IDs into dst and returns how many it wrote.
func copyIDs(dst []uint32, ids []int) int {
	dst = dst[:len(ids)]
	for i, id := range ids {
		dst[i] = uint32(id)
	}
	return len(ids)
}

// Release returns the pooled scratch buffer without copying the IDs.
func (e Encoded) Release() {
	release(e.buffer, e.ids)
}

// EncodeOne encodes one UTF-8 text into a pooled scratch buffer. Callers must
// finish with either Write or Release. text may alias caller-owned memory:
// nothing derived from it is retained.
func (r *Registry) EncodeOne(handle uint64, text string) (Encoded, error) {
	model, err := r.model(handle)
	if err != nil {
		return Encoded{}, err
	}
	buffer := scratch.Get().(*[]int)
	ids := model.AppendEncode((*buffer)[:0], text)
	if len(ids) > math.MaxInt32 {
		release(buffer, ids)
		return Encoded{}, ErrBatchSize
	}
	return Encoded{buffer: buffer, ids: ids}, nil
}

// EncodeInto encodes one UTF-8 text into out and returns its ID count. A count
// larger than len(out) means out was too small and holds no complete result.
// text may alias caller-owned memory: nothing derived from it is retained.
func (r *Registry) EncodeInto(handle uint64, text string, out []uint32) (int, error) {
	model, err := r.model(handle)
	if err != nil {
		return 0, err
	}
	buffer := scratch.Get().(*[]int)
	ids := model.AppendEncode((*buffer)[:0], text)
	if len(ids) <= len(out) {
		copyIDs(out, ids)
	}
	release(buffer, ids)
	return len(ids), nil
}
