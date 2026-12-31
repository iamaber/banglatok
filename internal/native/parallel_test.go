package native

import (
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/iamaber/banglatok/tokenizer"
)

func mixedBatch() []string {
	parts := []string{"", "a", "ab", "আমি ভালো আছি। ", "ami valo asi 🙂 ", "a\x00b", "meetingটা ", "\xff"}
	var texts []string
	for i := range 3000 {
		texts = append(texts, strings.Repeat(parts[i%len(parts)], i%37))
	}
	texts = append(texts, strings.Repeat("আমি ab 🙂 ", 20000))
	return texts
}

const bundledPath = "../../src/banglatok/pretrained/bn-bpe-28k.json"

func bundledModel(tb testing.TB) *tokenizer.Tokenizer {
	tb.Helper()
	model, err := tokenizer.Load(bundledPath)
	if err != nil {
		tb.Skip(err)
	}
	return model
}

func testModels(t *testing.T) map[string]*tokenizer.Tokenizer {
	t.Helper()
	_, small := loadTestModel(t, "bpe")
	models := map[string]*tokenizer.Tokenizer{"test": small}
	if model, err := tokenizer.Load(bundledPath); err == nil {
		models["bundled"] = model
	} else {
		t.Log(err)
	}
	return models
}

func TestParallelMatchesSerial(t *testing.T) {
	for name, model := range testModels(t) {
		t.Run(name, func(t *testing.T) {
			r := Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
			texts := mixedBatch()
			want, err := encodeTexts(&r, 1, texts, 1)
			if err != nil {
				t.Fatal(err)
			}
			for i, text := range texts[:50] {
				if !slices.Equal(want[i], model.Encode(text)) {
					t.Fatalf("serial text %d differs from Encode", i)
				}
			}
			for _, threads := range []int{0, 2, 3, 8, 64} {
				got, err := encodeTexts(&r, 1, texts, threads)
				if err != nil {
					t.Fatal(err)
				}
				for i := range want {
					if !slices.Equal(got[i], want[i]) {
						t.Fatalf("threads=%d text %d: parallel IDs differ", threads, i)
					}
				}
			}
		})
	}
}

func TestParallelConcurrentCalls(t *testing.T) {
	_, model := loadTestModel(t, "bpe")
	r := Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	texts := mixedBatch()
	want, err := encodeTexts(&r, 1, texts, 1)
	if err != nil {
		t.Fatal(err)
	}
	var workers sync.WaitGroup
	for worker := range 8 {
		workers.Add(1)
		go func() {
			defer workers.Done()
			got, err := encodeTexts(&r, 1, texts, 1+worker)
			if err != nil || !slices.EqualFunc(got, want, slices.Equal) {
				t.Errorf("worker %d: concurrent parallel result differs", worker)
			}
		}()
	}
	workers.Wait()
}

func TestSplit(t *testing.T) {
	texts := mixedBatch()
	for _, threads := range []int{1, 2, 7, 10, 1000} {
		t.Run(fmt.Sprint(threads), func(t *testing.T) {
			chunks, workers := split(texts, threads)
			next := 0
			for _, c := range chunks {
				if c.first != next || c.last <= c.first {
					t.Fatalf("chunk %d..%d does not follow %d", c.first, c.last, next)
				}
				next = c.last
			}
			if next != len(texts) || (threads == 1) != (len(chunks) == 1) || workers < 1 || workers > min(threads, len(chunks)) {
				t.Fatalf("threads=%d: %d workers, %d chunks end at %d", threads, workers, len(chunks), next)
			}
		})
	}
	if chunks, workers := split([]string{strings.Repeat("a", minParallelBytes-2), "b"}, 8); len(chunks) != 1 || workers != 1 {
		t.Fatal("small batch was split")
	}
	if chunks, _ := split(nil, 8); len(chunks) != 1 || chunks[0].last != 0 {
		t.Fatal("empty batch must be one empty chunk")
	}
}

func TestParallelForRunsEachTaskOnce(t *testing.T) {
	for _, n := range []int{0, 1, 2, 7, 100} {
		for _, workers := range []int{-1, 0, 1, 2, 8, 200} {
			runs := make([]atomic.Int32, n)
			parallelFor(n, workers, func(i int) { runs[i].Add(1) })
			for i := range runs {
				if got := runs[i].Load(); got != 1 {
					t.Fatalf("n=%d workers=%d: task %d ran %d times", n, workers, i, got)
				}
			}
		}
	}
	if got := activeWorkers.Load(); got != 0 {
		t.Fatalf("activeWorkers leaked: %d", got)
	}
}

func TestThreadsRespectsGOMAXPROCS(t *testing.T) {
	prev := runtime.GOMAXPROCS(0)
	defer runtime.GOMAXPROCS(prev)
	_, model := loadTestModel(t, "bpe")
	r := Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	texts := mixedBatch()
	for _, p := range []int{1, 3} {
		runtime.GOMAXPROCS(p)
		if got := Threads(0); got != p {
			t.Fatalf("GOMAXPROCS=%d: Threads(0)=%d", p, got)
		}
		if _, err := encodeTexts(&r, 1, texts, 0); err != nil {
			t.Fatal(err)
		}
		if got := runtime.GOMAXPROCS(0); got != p {
			t.Fatalf("encodeTexts mutated GOMAXPROCS from %d to %d", p, got)
		}
		if got := activeWorkers.Load(); got != 0 {
			t.Fatalf("GOMAXPROCS=%d: activeWorkers leaked: %d", p, got)
		}
	}
}

func TestShouldYieldMatchesSaturation(t *testing.T) {
	prev := runtime.GOMAXPROCS(2)
	defer runtime.GOMAXPROCS(prev)
	activeWorkers.Store(0)
	defer activeWorkers.Store(0)
	for _, want := range []struct {
		active int64
		yield  bool
	}{
		{0, false},
		{1, false},
		{2, true},
		{3, true},
	} {
		activeWorkers.Store(want.active)
		if got := shouldYield(); got != want.yield {
			t.Fatalf("active=%d GOMAXPROCS=2: shouldYield()=%v, want %v", want.active, got, want.yield)
		}
	}
}

func TestEncodeChunksYieldsWhenSaturated(t *testing.T) {
	prev := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(prev)
	_, model := loadTestModel(t, "bpe")
	texts := make([]string, 32)
	for i := range texts {
		texts[i] = strings.Repeat("a", 2048)
	}
	counts := make([]int, len(texts))

	// With GOMAXPROCS=1, an unyielding single worker would finish before a runnable waiter ever executes.
	var waiterRan atomic.Bool
	var yieldedBeforeDone atomic.Bool
	ready := make(chan struct{})
	go func() {
		<-ready
		waiterRan.Store(true)
	}()
	forceUnlocked := len(texts) > 1 && textsAtLeast(texts, 2*yieldBytes)
	parallelWork(1, 1, forceUnlocked, func(_ int, canYield bool) {
		if !canYield {
			t.Error("expected canYield=true when saturated")
		}
		close(ready)
		sinceYield := 0
		ids := make([]int, 0, 256)
		for i, text := range texts {
			ids = model.AppendEncodeLimit(ids[:0], text, 0)
			counts[i] = len(ids)
			if i+1 < len(texts) && waiterRan.Load() {
				yieldedBeforeDone.Store(true)
			}
			if canYield {
				yieldAfter(&sinceYield, len(text), yieldBytes, i+1 < len(texts))
			}
		}
	})
	if !yieldedBeforeDone.Load() {
		t.Fatal("saturated worker did not yield to runnable goroutine before finishing")
	}
	if got := activeWorkers.Load(); got != 0 {
		t.Fatalf("activeWorkers leaked: %d", got)
	}
}

func TestParallelWorkRestoresActiveWorkersOnPanic(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
		if got := activeWorkers.Load(); got != 0 {
			t.Fatalf("activeWorkers leaked after panic: %d", got)
		}
	}()
	parallelWork(1, 1, false, func(_ int, _ bool) {
		panic("boom")
	})
}

func TestYieldingMatchesSerialAtGOMAXPROCS1(t *testing.T) {
	prev := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(prev)
	_, model := loadTestModel(t, "bpe")
	r := Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	texts := mixedBatch()
	want, err := encodeTexts(&r, 1, texts, 1)
	if err != nil {
		t.Fatal(err)
	}
	got, err := encodeTexts(&r, 1, texts, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.EqualFunc(got, want, slices.Equal) {
		t.Fatal("GOMAXPROCS=1 yielded encode differs from serial")
	}
	var flat []uint32
	counts := make([]uint32, len(want))
	for i, ids := range want {
		counts[i] = uint32(len(ids))
		for _, id := range ids {
			flat = append(flat, uint32(id))
		}
	}
	dec1, err := r.DecodeBatch(1, flat, counts, false, 1)
	if err != nil {
		t.Fatal(err)
	}
	out1 := make([]byte, dec1.Size())
	lens1 := make([]uint32, len(counts))
	dec1.Write(out1, lens1)

	dec0, err := r.DecodeBatch(1, flat, counts, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	out0 := make([]byte, dec0.Size())
	lens0 := make([]uint32, len(counts))
	dec0.Write(out0, lens0)
	if string(out0) != string(out1) || !slices.Equal(lens0, lens1) {
		t.Fatal("GOMAXPROCS=1 yielded decode differs from serial")
	}

	off1 := make([]int32, 2*len(flat))
	off0 := make([]int32, 2*len(flat))
	if err := r.ComputeOffsets(1, flat, counts, nil, 0, false, false, 1, off1); err != nil {
		t.Fatal(err)
	}
	if err := r.ComputeOffsets(1, flat, counts, nil, 0, false, false, 0, off0); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(off0, off1) {
		t.Fatal("GOMAXPROCS=1 yielded offsets differ from serial")
	}
	if got := activeWorkers.Load(); got != 0 {
		t.Fatalf("activeWorkers leaked: %d", got)
	}
}
