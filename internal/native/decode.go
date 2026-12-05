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
	var remaining atomic.Int64
	remaining.Store(math.MaxInt32)
	const budgetBlock = 1 << 20
	parallelDecode(b.chunks, workers, func(c *decodeChunk) {
		c.buffer = byteScratch.Get().(*[]byte)
		out := (*c.buffer)[:0]
		pos := c.idStart
		var localBudget int64
		defer func() {
			if localBudget > 0 {
				remaining.Add(localBudget)
			}
		}()
		reserveBudget := func(need int64) bool {
			if need <= localBudget {
				localBudget -= need
				return true
			}
			shortfall := need - localBudget
			for {
				cur := remaining.Load()
				if cur < shortfall {
					return false
				}
				take := shortfall
				if cur >= 16*budgetBlock && take < budgetBlock {
					take = budgetBlock
				}
				if remaining.CompareAndSwap(cur, cur-take) {
					localBudget += take - need
					return true
				}
			}
		}
		maxBytesPerID := int64(model.MaxDecodedBytesPerID())
		for i := c.first; i < c.last; i++ {
			n := int(counts[i])
			if n == 0 {
				b.lengths[i] = 0
				continue
			}
			rowIDs := ids[pos : pos+n]
			worstCase := int64(n) * maxBytesPerID
			if worstCase <= math.MaxInt32 && reserveBudget(worstCase) {
				start := len(out)
				out = slices.Grow(out, min(int(worstCase), max(n*12, 64)))
				var rowErr error
				out, rowErr = model.AppendDecodeLimit(out, rowIDs, skipSpecial, math.MaxInt32)
				if rowErr != nil {
					if errors.Is(rowErr, tokenizer.ErrDecodeSize) {
						rowErr = ErrBatchSize
					}
					c.err = rowErr
					c.bytes = out
					return
				}
				actual := int64(len(out) - start)
				localBudget += worstCase - actual
				if localBudget > 2*budgetBlock {
					excess := localBudget - budgetBlock
					remaining.Add(excess)
					localBudget = budgetBlock
				}
				b.lengths[i] = int(actual)
				pos += n
				continue
			}
			rowBytes, err := model.DecodedLen(rowIDs, skipSpecial, math.MaxInt32)
			if err != nil {
				if errors.Is(err, tokenizer.ErrDecodeSize) {
					err = ErrBatchSize
				}
				c.err = err
				c.bytes = out
				return
			}
			if !reserveBudget(int64(rowBytes)) {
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
