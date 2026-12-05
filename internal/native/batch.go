package native

import (
	"errors"
	"math"
	"sync"
	"sync/atomic"

	"github.com/iamaber/banglatok/tokenizer"
)

// Control IDs added by Layout.Special, matching Python's BOS_ID and EOS_ID;
// padding uses PAD_ID 0.
const (
	bosID = 2
	eosID = 3
)

// ErrBatchLengths reports byte lengths that do not partition the text.
var ErrBatchLengths = errors.New("batch lengths do not match the text")

// ErrLayout reports a Layout that Python never sends.
var ErrLayout = errors.New("invalid batch layout")

// ErrBatchSize reports output larger than the native interface can return.
var ErrBatchSize = errors.New("encoded batch is too large")

// Layout shapes output rows the way Python's Tokenizer.__call__ documents.
type Layout struct {
	MaxLength int  // keep at most this many IDs per row, controls included; 0 keeps all
	Special   bool // wrap each row in <s> ... </s>
	Width     int  // 0: unpadded rows; -1: pad to the longest row; n: pad to n
	LeftPad   bool
}

// Batch holds encoded IDs until Write copies them out in Layout order.
type Batch struct {
	chunks  []chunk
	counts  []int
	layout  Layout
	workers int
	width   int
	size    int
}

// EncodeBatch splits text into len(lengths) texts of lengths[i] bytes and
// encodes them with up to threads workers. text may alias caller-owned memory
// until the Batch is written or released.
func (r *Registry) EncodeBatch(handle uint64, text string, lengths []uint32, threads int, layout Layout) (*Batch, error) {
	model, err := r.model(handle)
	if err != nil {
		return nil, err
	}
	if !layout.valid() {
		return nil, ErrLayout
	}
	texts, ok := splitBytes(text, lengths)
	if !ok {
		return nil, ErrBatchLengths
	}
	return encodeBatch(model, texts, Threads(threads), layout)
}

func (r *Registry) CountBatch(handle uint64, text string, lengths []uint32, threads int) error {
	model, err := r.model(handle)
	if err != nil {
		return err
	}
	texts, ok := splitBytes(text, lengths)
	if !ok {
		return ErrBatchLengths
	}
	counts := make([]int, len(texts))
	chunks, _ := encodeChunks(model, texts, counts, Threads(threads), 0)
	releaseChunks(chunks)
	for i, n := range counts {
		lengths[i] = uint32(n)
	}
	return nil
}

func encodeBatch(model *tokenizer.Tokenizer, texts []string, threads int, layout Layout) (*Batch, error) {
	b := &Batch{counts: make([]int, len(texts)), layout: layout}
	limit := 0
	if layout.MaxLength > 0 {
		reserve := 0
		if layout.Special {
			reserve = 2
		}
		limit = layout.MaxLength - reserve
		if limit == 0 {
			// Rows hold only control IDs, and limit 0 would mean no limit.
			texts = make([]string, len(texts))
		}
	}
	b.chunks, b.workers = encodeChunks(model, texts, b.counts, threads, limit)
	size := 0
	for i := range b.counts {
		n := b.row(i)
		size += n
		b.width = max(b.width, n)
	}
	switch {
	case layout.Width > 0:
		b.width = layout.Width
		fallthrough
	case layout.Width < 0:
		if b.width > 0 && len(texts) > math.MaxInt32/b.width {
			b.Release()
			return nil, ErrBatchSize
		}
		size = len(texts) * b.width
	}
	if size > math.MaxInt32 {
		b.Release()
		return nil, ErrBatchSize
	}
	b.size = size
	return b, nil
}

func (l Layout) valid() bool {
	least := 1
	if l.Special {
		least = 2
	}
	if l.MaxLength < 0 || (l.MaxLength > 0 && l.MaxLength < least) || l.Width < -1 {
		return false
	}
	// A fixed width must hold every truncated row.
	return l.Width <= 0 || (l.MaxLength > 0 && l.MaxLength <= l.Width)
}

// row returns the unpadded output length of text i.
func (b *Batch) row(i int) int {
	n, reserve := b.counts[i], 0
	if b.layout.Special {
		reserve = 2
	}
	if b.layout.MaxLength > 0 {
		n = min(n, b.layout.MaxLength-reserve)
	}
	return n + reserve
}

// Size is the number of IDs Write needs, padding included.
func (b *Batch) Size() int { return b.size }

// Write fills out (len >= Size) with the rows and rows[i] with the unpadded
// length of row i, then releases the batch.
func (b *Batch) Write(out []uint32, rows []uint32) {
	var starts []int
	if b.layout.Width == 0 {
		starts = make([]int, len(b.counts))
		offset := 0
		for i := range b.counts {
			n := b.row(i)
			rows[i] = uint32(n)
			starts[i] = offset
			offset += n
		}
	} else {
		for i := range b.counts {
			rows[i] = uint32(b.row(i))
		}
	}
	write := func(c *chunk) {
		ids := c.ids
		for i := c.first; i < c.last; i++ {
			raw := ids[:b.counts[i]]
			ids = ids[len(raw):]
			n := int(rows[i])
			rowStart := i * b.width
			if b.layout.Width == 0 {
				rowStart = starts[i]
			}
			destStart := rowStart
			if b.layout.Width != 0 && b.layout.LeftPad {
				pad := b.width - n
				clear(out[destStart : destStart+pad])
				destStart += pad
			}
			row := out[destStart:]
			if b.layout.Special {
				row[0], row[n-1] = bosID, eosID
				raw = raw[:n-2]
				row = row[1:]
			} else {
				raw = raw[:n]
			}
			for j, id := range raw {
				row[j] = uint32(id)
			}
			if b.layout.Width != 0 && !b.layout.LeftPad {
				clear(out[rowStart+n : rowStart+b.width])
			}
		}
	}
	parallel(b.chunks, b.workers, write)
	b.Release()
}

// Release returns scratch buffers; the Batch must not be used afterwards.
func (b *Batch) Release() {
	releaseChunks(b.chunks)
	b.chunks = nil
}

// PairBatch holds encoded text pairs until Write packs them out in Layout order.
type PairBatch struct {
	chunks  []chunk
	slices  [][]int
	keptA   []int
	keptB   []int
	count   int
	layout  Layout
	workers int
	width   int
	size    int
}

func (l Layout) validPair() bool {
	least := 1
	if l.Special {
		least = 4
	}
	if l.MaxLength < 0 || (l.MaxLength > 0 && l.MaxLength < least) || l.Width < -1 {
		return false
	}
	return l.Width <= 0 || (l.MaxLength > 0 && l.MaxLength <= l.Width)
}

func truncatePairLengths(la, lb, budget int) (int, int) {
	excess := la + lb - budget
	if excess <= 0 {
		return la, lb
	}
	if la > lb {
		take := min(excess, la-lb)
		la -= take
		excess -= take
	} else if lb > la {
		take := min(excess, lb-la)
		lb -= take
		excess -= take
	}
	if excess > 0 {
		half := excess / 2
		la -= half + (excess & 1)
		lb -= half
	}
	return la, lb
}

// EncodePairBatch encodes len(lengthsA) text pairs (textA[i], textB[i]) using
// longest-first truncation when layout.MaxLength > 0, wrapping each pair as
// <s> A </s> </s> B </s> when layout.Special is true.
func (r *Registry) EncodePairBatch(
	handle uint64,
	textA string, lengthsA []uint32,
	textB string, lengthsB []uint32,
	threads int,
	layout Layout,
) (*PairBatch, error) {
	model, err := r.model(handle)
	if err != nil {
		return nil, err
	}
	if !layout.validPair() {
		return nil, ErrLayout
	}
	if len(lengthsA) != len(lengthsB) {
		return nil, ErrBatchLengths
	}
	textsA, ok := splitBytes(textA, lengthsA)
	if !ok {
		return nil, ErrBatchLengths
	}
	textsB, ok := splitBytes(textB, lengthsB)
	if !ok {
		return nil, ErrBatchLengths
	}
	return encodePairBatch(model, textsA, textsB, Threads(threads), layout)
}

func encodePairBatch(model *tokenizer.Tokenizer, textsA, textsB []string, threads int, layout Layout) (*PairBatch, error) {
	count := len(textsA)
	b := &PairBatch{
		keptA:  make([]int, count),
		keptB:  make([]int, count),
		count:  count,
		layout: layout,
	}
	if count == 0 {
		if layout.Width > 0 {
			b.width = layout.Width
		}
		return b, nil
	}
	reserve := 0
	if layout.Special {
		reserve = 4
	}
	limit := 0
	zeroBudget := false
	if layout.MaxLength > 0 {
		limit = layout.MaxLength - reserve
		if limit == 0 {
			zeroBudget = true
		}
	}
	if !zeroBudget {
		allTexts := make([]string, 2*count)
		copy(allTexts, textsA)
		copy(allTexts[count:], textsB)
		allCounts := make([]int, 2*count)
		b.chunks, b.workers = encodeChunks(model, allTexts, allCounts, threads, limit)
		b.slices = make([][]int, 2*count)
		for i := range b.chunks {
			ids := b.chunks[i].ids
			for k := b.chunks[i].first; k < b.chunks[i].last; k++ {
				n := allCounts[k]
				b.slices[k] = ids[:n]
				ids = ids[n:]
			}
		}
		for i := range count {
			la, lb := allCounts[i], allCounts[count+i]
			if layout.MaxLength > 0 {
				la, lb = truncatePairLengths(la, lb, layout.MaxLength-reserve)
			}
			b.keptA[i] = la
			b.keptB[i] = lb
		}
	} else {
		b.workers = 1
	}

	size := 0
	for i := range count {
		n := b.keptA[i] + b.keptB[i] + reserve
		size += n
		b.width = max(b.width, n)
	}
	switch {
	case layout.Width > 0:
		b.width = layout.Width
		fallthrough
	case layout.Width < 0:
		if b.width > 0 && count > math.MaxInt32/b.width {
			b.Release()
			return nil, ErrBatchSize
		}
		size = count * b.width
	}
	if size > math.MaxInt32 {
		b.Release()
		return nil, ErrBatchSize
	}
	b.size = size
	return b, nil
}

// Size is the total number of IDs Write needs, padding included.
func (b *PairBatch) Size() int { return b.size }

// Write fills out (len >= Size) with packed pair rows, rows[i] with row i's
// unpadded length, and (if non-nil) firstLengths[i] with len(A) for row i,
// then releases scratch buffers.
func (b *PairBatch) Write(out []uint32, rows []uint32, firstLengths []uint32) {
	reserve := 0
	if b.layout.Special {
		reserve = 4
	}
	var starts []int
	if b.layout.Width == 0 {
		starts = make([]int, b.count)
		offset := 0
		for i := range b.count {
			n := b.keptA[i] + b.keptB[i] + reserve
			rows[i] = uint32(n)
			if firstLengths != nil {
				firstLengths[i] = uint32(b.keptA[i])
			}
			starts[i] = offset
			offset += n
		}
	} else {
		for i := range b.count {
			rows[i] = uint32(b.keptA[i] + b.keptB[i] + reserve)
			if firstLengths != nil {
				firstLengths[i] = uint32(b.keptA[i])
			}
		}
	}

	writeRange := func(first, last int) {
		for i := first; i < last; i++ {
			n := int(rows[i])
			rowStart := i * b.width
			if b.layout.Width == 0 {
				rowStart = starts[i]
			}
			destStart := rowStart
			if b.layout.Width != 0 && b.layout.LeftPad {
				pad := b.width - n
				clear(out[destStart : destStart+pad])
				destStart += pad
			}
			row := out[destStart:]
			la, lb := b.keptA[i], b.keptB[i]
			var rawA, rawB []int
			if b.slices != nil {
				rawA = b.slices[i][:la]
				rawB = b.slices[b.count+i][:lb]
			}
			pos := 0
			if b.layout.Special {
				row[pos] = bosID
				pos++
				for _, id := range rawA {
					row[pos] = uint32(id)
					pos++
				}
				row[pos] = eosID
				row[pos+1] = eosID
				pos += 2
				for _, id := range rawB {
					row[pos] = uint32(id)
					pos++
				}
				row[pos] = eosID
			} else {
				for _, id := range rawA {
					row[pos] = uint32(id)
					pos++
				}
				for _, id := range rawB {
					row[pos] = uint32(id)
					pos++
				}
			}
			if b.layout.Width != 0 && !b.layout.LeftPad {
				clear(out[rowStart+n : rowStart+b.width])
			}
		}
	}

	if b.workers <= 1 || b.count < 256 {
		writeRange(0, b.count)
	} else {
		chunkSize := max(b.count/(4*b.workers), 64)
		numChunks := (b.count + chunkSize - 1) / chunkSize
		var next atomic.Int64
		var done sync.WaitGroup
		for range min(b.workers, numChunks) {
			done.Add(1)
			go func() {
				defer done.Done()
				for c := int(next.Add(1) - 1); c < numChunks; c = int(next.Add(1) - 1) {
					first := c * chunkSize
					last := min(first+chunkSize, b.count)
					writeRange(first, last)
				}
			}()
		}
		done.Wait()
	}
	b.Release()
}

// Release returns scratch buffers; the PairBatch must not be used afterwards.
func (b *PairBatch) Release() {
	releaseChunks(b.chunks)
	b.chunks = nil
	b.slices = nil
}

// splitBytes cuts text into consecutive texts of the given byte lengths; it
// reports false unless they cover text exactly.
func splitBytes(text string, lengths []uint32) ([]string, bool) {
	texts := make([]string, len(lengths))
	start := 0
	for i, n := range lengths {
		if uint64(n) > uint64(len(text)-start) {
			return nil, false
		}
		end := start + int(n)
		texts[i] = text[start:end]
		start = end
	}
	return texts, start == len(text)
}
