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
	chunks       []decodeChunk
	inlineChunk  [1]decodeChunk
	lengths      []int
	inlineLength [1]int
	workers      int
	size         int
}

func (r *Registry) DecodeBatch(handle uint64, ids []uint32, counts []uint32, skipSpecial bool, threads int) (*DecodedBatch, error) {
	model, err := r.model(handle)
	if err != nil {
		return nil, err
	}
	return decodeBatch(model, ids, counts, skipSpecial, threads, math.MaxInt32)
}

func decodeBatch(model *tokenizer.Tokenizer, ids []uint32, counts []uint32, skipSpecial bool, threads int, maxBytes int64) (*DecodedBatch, error) {
	if !validateCounts(len(ids), counts) {
		return nil, ErrBatchLengths
	}
	b := &DecodedBatch{}
	if len(counts) <= 1 {
		b.lengths = b.inlineLength[:len(counts)]
	} else {
		b.lengths = make([]int, len(counts))
	}
	chunks, workers := splitDecode(len(ids), counts, Threads(threads), &b.inlineChunk)
	b.chunks, b.workers = chunks, workers
	var usedBytes atomic.Int64
	flushThreshold := min(int64(64<<10), max(1, maxBytes/int64(max(workers*4, 1))))
	maxBytesPerID := int64(model.MaxDecodedBytesPerID())
	allowYield := len(counts) > 1 && len(ids) >= 2*yieldIDs
	parallelWork(len(b.chunks), workers, allowYield, func(chunkIdx int, canYield bool) {
		c := &b.chunks[chunkIdx]
		c.buffer = byteScratch.Get().(*[]byte)
		out := (*c.buffer)[:0]
		defer func() { c.bytes = out }()
		pos := c.idStart
		var localPending int64
		sinceYield := 0
		curUsed := usedBytes.Load()
		flush := func() bool {
			if localPending == 0 {
				return curUsed <= maxBytes
			}
			curUsed = usedBytes.Add(localPending)
			localPending = 0
			return curUsed <= maxBytes
		}
		for i := c.first; i < c.last; i++ {
			n := int(counts[i])
			if n == 0 {
				b.lengths[i] = 0
				continue
			}
			rowIDs := ids[pos : pos+n]
			avail := maxBytes - curUsed - localPending
			if avail < 0 {
				c.err = ErrBatchSize
				return
			}
			fastCap := min(flushThreshold, avail/int64(max(workers, 1)))
			if maxBytesPerID > 0 && fastCap > 0 && int64(n) <= fastCap/maxBytesPerID {
				worstCase := int64(n) * maxBytesPerID
				start := len(out)
				out = slices.Grow(out, min(int(worstCase), max(n*12, 64)))
				var rowErr error
				out, rowErr = model.AppendDecodeLimit(out, rowIDs, skipSpecial, int(min(avail, math.MaxInt32)))
				if rowErr != nil {
					if errors.Is(rowErr, tokenizer.ErrDecodeSize) {
						rowErr = ErrBatchSize
					}
					c.err = rowErr
					return
				}
				actual := int64(len(out) - start)
				localPending += actual
				if localPending >= flushThreshold && !flush() {
					c.err = ErrBatchSize
					return
				}
				b.lengths[i] = int(actual)
				pos += n
				if canYield {
					yieldAfter(&sinceYield, n, yieldIDs, i+1 < c.last || len(b.chunks) > 1)
				}
				continue
			}
			if !flush() {
				c.err = ErrBatchSize
				return
			}
			curUsed = usedBytes.Load()
			if curUsed > maxBytes {
				c.err = ErrBatchSize
				return
			}
			limit := int(min(maxBytes-curUsed, math.MaxInt32))
			rowBytes, err := model.DecodedLen(rowIDs, skipSpecial, limit)
			if err != nil {
				if errors.Is(err, tokenizer.ErrDecodeSize) {
					err = ErrBatchSize
				}
				c.err = err
				return
			}
			curUsed = usedBytes.Add(int64(rowBytes))
			if curUsed > maxBytes {
				c.err = ErrBatchSize
				return
			}
			start := len(out)
			out = slices.Grow(out, rowBytes)
			out, err = model.AppendDecode(out, rowIDs, skipSpecial)
			if err != nil {
				c.err = err
				return
			}
			b.lengths[i] = len(out) - start
			pos += n
			if canYield {
				yieldAfter(&sinceYield, n, yieldIDs, i+1 < c.last || len(b.chunks) > 1)
			}
		}
		if !flush() {
			c.err = ErrBatchSize
		}
	})
	for i := range b.chunks {
		if b.chunks[i].err != nil {
			err := b.chunks[i].err
			b.Release()
			return nil, err
		}
	}
	var total int64
	for _, n := range b.lengths {
		total += int64(n)
	}
	if total > maxBytes {
		b.Release()
		return nil, ErrBatchSize
	}
	b.size = int(total)
	return b, nil
}

func (b *DecodedBatch) Size() int { return b.size }

func (b *DecodedBatch) Write(out []byte, lengths []uint32) {
	for i, n := range b.lengths {
		lengths[i] = uint32(n)
	}
	if len(b.chunks) == 1 {
		copy(out, b.chunks[0].bytes)
		b.Release()
		return
	}
	starts := make([]int, len(b.chunks))
	offset := 0
	for i := range b.chunks {
		starts[i] = offset
		offset += len(b.chunks[i].bytes)
	}
	parallelFor(len(b.chunks), b.workers, func(i int) {
		copy(out[starts[i]:], b.chunks[i].bytes)
	})
	b.Release()
}

func (b *DecodedBatch) Release() {
	for i := range b.chunks {
		releaseBytes(b.chunks[i].buffer, b.chunks[i].bytes)
	}
	b.chunks = nil
}

func validateCounts(totalIDs int, counts []uint32) bool {
	pos := 0
	for _, n := range counts {
		if uint64(n) > uint64(totalIDs-pos) {
			return false
		}
		pos += int(n)
	}
	return pos == totalIDs
}

func splitDecode(total int, counts []uint32, threads int, inline *[1]decodeChunk) ([]decodeChunk, int) {
	if len(counts) == 0 {
		return nil, 1
	}
	workers := min(threads, total/minDecodeWorkerIDs, len(counts))
	if workers <= 1 || total < minDecodeParallelIDs {
		inline[0] = decodeChunk{first: 0, last: len(counts), idStart: 0}
		return inline[:1], 1
	}
	target := max(total/(4*workers), minDecodeChunkIDs)
	chunks := make([]decodeChunk, 0, total/target+1)
	first, size, pos, chunkStart := 0, 0, 0, 0
	for i, n := range counts {
		size += int(n)
		pos += int(n)
		if size >= target {
			chunks = append(chunks, decodeChunk{first: first, last: i + 1, idStart: chunkStart})
			first, size, chunkStart = i+1, 0, pos
		}
	}
	if first < len(counts) {
		chunks = append(chunks, decodeChunk{first: first, last: len(counts), idStart: chunkStart})
	}
	return chunks, min(workers, len(chunks))
}

func ClassifyDecodeError(err error) (invalidID, invalidUTF8 bool) {
	return errors.Is(err, tokenizer.ErrInvalidTokenID), errors.Is(err, tokenizer.ErrInvalidUTF8)
}
