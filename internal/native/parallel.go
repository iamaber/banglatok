package native

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/iamaber/banglatok/tokenizer"
)

const (
	minParallelBytes = 8 << 10
	minWorkerBytes   = 2 << 10
	minChunkBytes    = 1 << 10
)

type chunk struct {
	first, last int
	buffer      *[]int
	ids         []int
}

// Threads resolves a requested worker count; n <= 0 means GOMAXPROCS.
func Threads(n int) int {
	if n <= 0 {
		return runtime.GOMAXPROCS(0)
	}
	return n
}

// encodeChunks clears open[i] once the first limit IDs of row i are final; open may be nil.
func encodeChunks(model *tokenizer.Tokenizer, texts []string, counts []int, open []bool, threads, limit int) ([]chunk, int) {
	chunks, workers := split(texts, threads)
	parallelFor(len(chunks), workers, func(idx int) {
		c := &chunks[idx]
		c.buffer = scratch.Get().(*[]int)
		ids := (*c.buffer)[:0]
		for i := c.first; i < c.last; i++ {
			start := len(ids)
			var final bool
			ids, final = model.AppendEncodePrefix(ids, texts[i], limit)
			counts[i] = len(ids) - start
			if final && open != nil {
				open[i] = false
			}
		}
		c.ids = ids
	})
	return chunks, workers
}

func parallelFor(n, workers int, task func(int)) {
	workers = min(workers, n)
	if workers <= 1 {
		for i := range n {
			task(i)
		}
		return
	}
	var next atomic.Int64
	work := func() {
		for i := int(next.Add(1) - 1); i < n; i = int(next.Add(1) - 1) {
			task(i)
		}
	}
	var done sync.WaitGroup
	for range workers - 1 {
		done.Go(work)
	}
	work()
	done.Wait()
}

func split(texts []string, threads int) ([]chunk, int) {
	total := 0
	for _, text := range texts {
		total += len(text)
	}
	workers := min(threads, total/minWorkerBytes, len(texts))
	if workers <= 1 || total < minParallelBytes {
		return []chunk{{first: 0, last: len(texts)}}, 1
	}
	target := max(total/(4*workers), minChunkBytes)
	chunks := make([]chunk, 0, total/target+1)
	first, size := 0, 0
	for i, text := range texts {
		size += len(text)
		if size >= target {
			chunks = append(chunks, chunk{first: first, last: i + 1})
			first, size = i+1, 0
		}
	}
	if first < len(texts) {
		chunks = append(chunks, chunk{first: first, last: len(texts)})
	}
	return chunks, min(workers, len(chunks))
}

func releaseChunks(chunks []chunk) {
	for _, c := range chunks {
		release(c.buffer, c.ids)
	}
}
