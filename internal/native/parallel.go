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
	yieldBytes       = 32 << 10
	yieldIDs         = 8 << 10
)

var activeWorkers atomic.Int64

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

func shouldYield() bool {
	return activeWorkers.Load() >= int64(runtime.GOMAXPROCS(0))
}

func yieldAfter(since *int, amount, limit int, more bool) {
	*since += amount
	if *since >= limit && more {
		*since = 0
		if shouldYield() {
			runtime.Gosched()
		}
	}
}

func textsAtLeast(texts []string, limit int) bool {
	total := 0
	for _, text := range texts {
		total += len(text)
		if total >= limit {
			return true
		}
	}
	return false
}

func encodeChunks(model *tokenizer.Tokenizer, texts []string, counts []int, threads, limit int) ([]chunk, int) {
	chunks, workers := split(texts, threads)
	allowYield := len(texts) > 1 && textsAtLeast(texts, 2*yieldBytes)
	parallelWork(len(chunks), workers, allowYield, func(idx int, canYield bool) {
		c := &chunks[idx]
		c.buffer = scratch.Get().(*[]int)
		ids := (*c.buffer)[:0]
		sinceYield := 0
		for i := c.first; i < c.last; i++ {
			start := len(ids)
			ids = model.AppendEncodeLimit(ids, texts[i], limit)
			counts[i] = len(ids) - start
			if canYield {
				yieldAfter(&sinceYield, len(texts[i]), yieldBytes, i+1 < c.last || len(chunks) > 1)
			}
		}
		c.ids = ids
	})
	return chunks, workers
}

func parallelFor(n, workers int, task func(int)) {
	if n <= 0 {
		return
	}
	workers = max(1, min(workers, n))
	activeWorkers.Add(int64(workers))
	defer activeWorkers.Add(-int64(workers))
	if workers == 1 {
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

func parallelWork(n, workers int, allowYield bool, task func(int, bool)) {
	if n <= 0 {
		return
	}
	workers = max(1, min(workers, n))
	activeWorkers.Add(int64(workers))
	defer activeWorkers.Add(-int64(workers))
	saturated := allowYield && shouldYield()
	if workers == 1 && !saturated {
		for i := range n {
			task(i, false)
		}
		return
	}
	// Spawn all workers when saturated so none run on a cgo-locked caller thread, where Gosched parks the OS thread.
	var next atomic.Int64
	work := func(canYield bool) {
		for i := int(next.Add(1) - 1); i < n; i = int(next.Add(1) - 1) {
			task(i, canYield)
		}
	}
	var done sync.WaitGroup
	if saturated {
		for range workers {
			done.Go(func() { work(true) })
		}
		done.Wait()
		return
	}
	for range workers - 1 {
		done.Go(func() { work(true) })
	}
	work(false)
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
