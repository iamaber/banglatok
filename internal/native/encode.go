package native

import (
	"math"
	"sync"
)

var scratch = sync.Pool{New: func() any { return new([]int) }}

const maxPooledIDs = 1 << 16

func release(buffer *[]int, ids []int) {
	if cap(ids) <= maxPooledIDs {
		*buffer = ids
		scratch.Put(buffer)
	}
}

type Encoded struct {
	buffer *[]int
	ids    []int
}

func (e Encoded) Len() int { return len(e.ids) }

func (e Encoded) Write(dst []uint32) {
	copyIDs(dst, e.ids)
	release(e.buffer, e.ids)
}

func copyIDs(dst []uint32, ids []int) int {
	dst = dst[:len(ids)]
	for i, id := range ids {
		dst[i] = uint32(id)
	}
	return len(ids)
}

func (e Encoded) Release() {
	release(e.buffer, e.ids)
}

// Callers must call Write or Release; nothing derived from text is retained.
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

// Returns > len(out) without writing if too small; retains nothing from text.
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
