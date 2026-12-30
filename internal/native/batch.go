package native

import (
	"errors"
	"math"
	"slices"

	"github.com/iamaber/banglatok/tokenizer"
)

const (
	bosID              = 2
	eosID              = 3
	minRowsParallelIDs = 1 << 16
)

var ErrBatchLengths = errors.New("batch lengths do not match the text")

var ErrLayout = errors.New("invalid batch layout")

var ErrBatchSize = errors.New("encoded batch is too large")

var ErrNeedText = errors.New("a cut row ended before its IDs were final")

// RowCut in a batch length marks a row that is only the start of its text, cut before ASCII
// whitespace.
const RowCut = 1 << 31

type Layout struct {
	MaxLength int // 0 keeps all; includes control IDs
	Special   bool
	Width     int // 0: unpadded; -1: longest row; n: fixed width
	LeftPad   bool
}

// Pair rows use <s> a </s> </s> b </s> (4); singles use <s> a </s> (2).
func (l Layout) controls(pair bool) int {
	switch {
	case !l.Special:
		return 0
	case pair:
		return 4
	default:
		return 2
	}
}

func (l Layout) valid(pair bool) bool {
	if l.MaxLength < 0 || (l.MaxLength > 0 && l.MaxLength < max(1, l.controls(pair))) || l.Width < -1 {
		return false
	}
	return l.Width <= 0 || (l.MaxLength > 0 && l.MaxLength <= l.Width)
}

type Batch struct {
	chunks []chunk
	// Pair batches store the second text of row i in parts[rows+i].
	parts   [][]int
	rows    int
	pair    bool
	layout  Layout
	workers int
	width   int
	size    int
}

type PairBatch struct{ Batch }

// text may alias caller-owned memory until Write or Release. ErrNeedText sets lengths to 1 for the
// cut rows that need more text and to 0 for the others.
func (r *Registry) EncodeBatch(handle uint64, text string, lengths []uint32, threads int, layout Layout) (*Batch, error) {
	model, err := r.model(handle)
	if err != nil {
		return nil, err
	}
	if !layout.valid(false) {
		return nil, ErrLayout
	}
	var open []bool
	for i, n := range lengths {
		if n&RowCut != 0 {
			if open == nil {
				open = make([]bool, len(lengths))
			}
			open[i] = true
			lengths[i] = n &^ RowCut
		}
	}
	texts, ok := splitBytes(text, lengths)
	if !ok {
		return nil, ErrBatchLengths
	}
	batch, err := encodeBatch(model, texts, open, Threads(threads), layout)
	if errors.Is(err, ErrNeedText) {
		clear(lengths)
		for i, needed := range open {
			if needed {
				lengths[i] = 1
			}
		}
	}
	return batch, err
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
	chunks, _ := encodeChunks(model, texts, counts, nil, Threads(threads), 0)
	releaseChunks(chunks)
	for i, n := range counts {
		lengths[i] = uint32(n)
	}
	return nil
}

func encodeBatch(model *tokenizer.Tokenizer, texts []string, open []bool, threads int, layout Layout) (*Batch, error) {
	b := &Batch{rows: len(texts), layout: layout, workers: 1}
	b.encode(model, texts, open, threads)
	if slices.Contains(open, true) {
		b.Release()
		return nil, ErrNeedText
	}
	if err := b.shape(); err != nil {
		return nil, err
	}
	return b, nil
}

func (b *Batch) encode(model *tokenizer.Tokenizer, texts []string, open []bool, threads int) (budget int) {
	b.parts = make([][]int, len(texts))
	if b.layout.MaxLength > 0 {
		budget = b.layout.MaxLength - b.layout.controls(b.pair)
		if budget == 0 {
			clear(open)
			return 0
		}
	}
	counts := make([]int, len(texts))
	b.chunks, b.workers = encodeChunks(model, texts, counts, open, threads, budget)
	for _, c := range b.chunks {
		ids := c.ids
		for i := c.first; i < c.last; i++ {
			n := counts[i]
			b.parts[i], ids = ids[:n:n], ids[n:]
		}
	}
	return budget
}

func (b *Batch) shape() error {
	size := 0
	for i := range b.rows {
		n := b.rowLen(i)
		size += n
		b.width = max(b.width, n)
	}
	if b.layout.Width != 0 {
		if b.layout.Width > 0 {
			b.width = b.layout.Width
		}
		if b.width > 0 && b.rows > math.MaxInt32/b.width {
			b.Release()
			return ErrBatchSize
		}
		size = b.rows * b.width
	}
	if size > math.MaxInt32 {
		b.Release()
		return ErrBatchSize
	}
	b.size = size
	return nil
}

func (b *Batch) rowLen(i int) int {
	n := len(b.parts[i]) + b.layout.controls(b.pair)
	if b.pair {
		n += len(b.parts[b.rows+i])
	}
	return n
}

func (b *Batch) Size() int { return b.size }

func (b *Batch) Write(out []uint32, rows []uint32) { b.write(out, rows, nil) }

func (p *PairBatch) Write(out []uint32, rows []uint32, firstLengths []uint32) {
	p.write(out, rows, firstLengths)
}

func (b *Batch) write(out, rows, firstLengths []uint32) {
	var starts []int
	if b.layout.Width == 0 {
		starts = make([]int, b.rows)
	}
	offset := 0
	for i := range b.rows {
		n := b.rowLen(i)
		rows[i] = uint32(n)
		if firstLengths != nil {
			firstLengths[i] = uint32(len(b.parts[i]))
		}
		if starts != nil {
			starts[i] = offset
			offset += n
		}
	}
	forRows(b.rows, b.size, b.workers, func(i int) {
		n := int(rows[i])
		var row []uint32
		switch {
		case b.layout.Width == 0:
			row = out[starts[i] : starts[i]+n]
		case b.layout.LeftPad:
			padded := out[i*b.width : (i+1)*b.width]
			clear(padded[:b.width-n])
			row = padded[b.width-n:]
		default:
			padded := out[i*b.width : (i+1)*b.width]
			clear(padded[n:])
			row = padded[:n]
		}
		pos := 0
		control := func(id uint32) {
			if b.layout.Special {
				row[pos] = id
				pos++
			}
		}
		control(bosID)
		pos += copyIDs(row[pos:], b.parts[i])
		control(eosID)
		if b.pair {
			control(eosID)
			pos += copyIDs(row[pos:], b.parts[b.rows+i])
			control(eosID)
		}
	})
	b.Release()
}

func (b *Batch) Release() {
	releaseChunks(b.chunks)
	b.chunks, b.parts = nil, nil
}

func forRows(n, ids, workers int, row func(int)) {
	if ids < minRowsParallelIDs {
		workers = 1
	}
	grain := max(1, n/(4*workers))
	parallelFor((n+grain-1)/grain, workers, func(c int) {
		for i := c * grain; i < min(n, (c+1)*grain); i++ {
			row(i)
		}
	})
}

func WidenBatch(ids, rows []uint32, width int, leftPad bool, threads int, outIDs, mask []int64) error {
	if width < 0 || len(ids) != len(rows)*width || len(outIDs) < len(ids) || len(mask) < len(ids) {
		return ErrLayout
	}
	for _, n := range rows {
		if uint64(n) > uint64(width) {
			return ErrBatchLengths
		}
	}
	forRows(len(rows), len(ids), Threads(threads), func(i int) {
		start := i * width
		wide := outIDs[start : start+width]
		for j, id := range ids[start : start+width] {
			wide[j] = int64(id)
		}
		n, pad := int(rows[i]), 0
		if leftPad {
			pad = width - n
		}
		row := mask[start : start+width]
		clear(row)
		ones := row[pad : pad+n]
		for j := range ones {
			ones[j] = 1
		}
	})
	return nil
}

// Matches Hugging Face longest_first; on odd-budget tie, the second text keeps the spare ID.
func truncatePairLengths(la, lb, budget int) (int, int) {
	if la+lb <= budget {
		return la, lb
	}
	short := min(la, lb, budget/2)
	if la > lb {
		return budget - short, short
	}
	return short, budget - short
}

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
	if !layout.valid(true) {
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
	b := &PairBatch{Batch{rows: count, pair: true, layout: layout, workers: 1}}
	if budget := b.encode(model, slices.Concat(textsA, textsB), nil, threads); budget > 0 {
		parallelFor(count, b.workers, func(i int) {
			first, second := b.parts[i], b.parts[count+i]
			la, lb := len(first), len(second)
			if budget%2 == 1 && la == budget && lb == budget {
				// Encoding stopped at the budget, which hides the longer text.
				la, lb = len(model.Encode(textsA[i])), len(model.Encode(textsB[i]))
			}
			la, lb = truncatePairLengths(la, lb, budget)
			b.parts[i], b.parts[count+i] = first[:la], second[:lb]
		})
	}
	if err := b.shape(); err != nil {
		return nil, err
	}
	return b, nil
}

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
