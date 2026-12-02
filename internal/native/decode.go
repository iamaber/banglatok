package native

import (
	"errors"
	"math"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/iamaber/banglatok/tokenizer"
)

const (
	minDecodeParallelIDs = 4096
	minDecodeWorkerIDs   = 1024
	minDecodeChunkIDs    = 512
	maxPooledBytes       = 1 << 18
)

var byteScratch = sync.Pool{New: func() any { return new([]byte) }}

func releaseBytes(buffer *[]byte, data []byte) {
	if buffer != nil && cap(data) <= maxPooledBytes {
		*buffer = data
		byteScratch.Put(buffer)
	}
}

type decodeChunk struct {
	first, last int
	idStart     int
	buffer      *[]byte
	bytes       []byte
	err         error
}

type DecodedBatch struct {
	chunks  []decodeChunk
	lengths []int
	workers int
	size    int
}

func (r *Registry) DecodeBatch(handle uint64, ids []uint32, counts []uint32, skipSpecial bool, threads int) (*DecodedBatch, error) {
	model, err := r.model(handle)
	if err != nil {
		return nil, err
	}
	offsets, ok := rowOffsets(len(ids), counts)
	if !ok {
		return nil, ErrBatchLengths
	}
	b := &DecodedBatch{lengths: make([]int, len(counts))}
	chunks, workers := splitDecode(counts, offsets, Threads(threads))
	b.chunks, b.workers = chunks, workers
	var remaining atomic.Int64
	remaining.Store(math.MaxInt32)
	parallelDecode(b.chunks, workers, func(c *decodeChunk) {
		c.buffer = byteScratch.Get().(*[]byte)
		out := (*c.buffer)[:0]
		pos := c.idStart
		for i := c.first; i < c.last; i++ {
			n := int(counts[i])
			rowIDs := ids[pos : pos+n]
			rowBytes, err := model.DecodedLen(rowIDs, skipSpecial, math.MaxInt32)
			if err != nil {
				if errors.Is(err, tokenizer.ErrDecodeSize) {
					err = ErrBatchSize
				}
				c.err = err
				c.bytes = out
				return
			}
			if remaining.Add(-int64(rowBytes)) < 0 {
				c.err = ErrBatchSize
				c.bytes = out
				return
			}
			start := len(out)
			out = slices.Grow(out, rowBytes)
			out, err = model.AppendDecode(out, rowIDs, skipSpecial)
			if err != nil {
				c.err = err
				c.bytes = out
				return
			}
			b.lengths[i] = len(out) - start
			pos += n
		}
		c.bytes = out
	})
	for i := range b.chunks {
		if b.chunks[i].err != nil {
			err := b.chunks[i].err
			b.Release()
			return nil, err
		}
	}
	total := 0
	for _, n := range b.lengths {
		total += n
	}
	b.size = total
	return b, nil
}

func (b *DecodedBatch) Size() int { return b.size }

func (b *DecodedBatch) Write(out []byte, lengths []uint32) {
	starts := make([]int, len(b.chunks))
	offset := 0
	for i := range b.chunks {
		starts[i] = offset
		offset += len(b.chunks[i].bytes)
	}
	for i, n := range b.lengths {
		lengths[i] = uint32(n)
	}
	if b.workers <= 1 {
		for i := range b.chunks {
			copy(out[starts[i]:], b.chunks[i].bytes)
		}
	} else {
		var next atomic.Int64
		var done sync.WaitGroup
		for range b.workers {
			done.Add(1)
			go func() {
				defer done.Done()
				for i := int(next.Add(1) - 1); i < len(b.chunks); i = int(next.Add(1) - 1) {
					copy(out[starts[i]:], b.chunks[i].bytes)
				}
			}()
		}
		done.Wait()
	}
	b.Release()
}

func (b *DecodedBatch) Release() {
	for i := range b.chunks {
		releaseBytes(b.chunks[i].buffer, b.chunks[i].bytes)
	}
	b.chunks = nil
}

func rowOffsets(totalIDs int, counts []uint32) ([]int, bool) {
	offsets := make([]int, len(counts))
	pos := 0
	for i, n := range counts {
		if uint64(n) > uint64(totalIDs-pos) {
			return nil, false
		}
		offsets[i] = pos
		pos += int(n)
	}
	return offsets, pos == totalIDs
}

func splitDecode(counts []uint32, offsets []int, threads int) ([]decodeChunk, int) {
	if len(counts) == 0 {
		return nil, 1
	}
	total := offsets[len(counts)-1] + int(counts[len(counts)-1])
	workers := min(threads, total/minDecodeWorkerIDs, len(counts))
	if workers <= 1 || total < minDecodeParallelIDs {
		return []decodeChunk{{first: 0, last: len(counts), idStart: 0}}, 1
	}
	target := max(total/(4*workers), minDecodeChunkIDs)
	chunks := make([]decodeChunk, 0, total/target+1)
	first, size := 0, 0
	for i, n := range counts {
		size += int(n)
		if size >= target {
			chunks = append(chunks, decodeChunk{first: first, last: i + 1, idStart: offsets[first]})
			first, size = i+1, 0
		}
	}
	if first < len(counts) {
		chunks = append(chunks, decodeChunk{first: first, last: len(counts), idStart: offsets[first]})
	}
	return chunks, min(workers, len(chunks))
}

func parallelDecode(chunks []decodeChunk, workers int, task func(*decodeChunk)) {
	if workers <= 1 {
		for i := range chunks {
			task(&chunks[i])
		}
		return
	}
	var next atomic.Int64
	var done sync.WaitGroup
	for range workers {
		done.Add(1)
		go func() {
			defer done.Done()
			for i := int(next.Add(1) - 1); i < len(chunks); i = int(next.Add(1) - 1) {
				task(&chunks[i])
			}
		}()
	}
	done.Wait()
}

func ClassifyDecodeError(err error) (invalidID, invalidUTF8 bool) {
	return errors.Is(err, tokenizer.ErrInvalidTokenID), errors.Is(err, tokenizer.ErrInvalidUTF8)
}
