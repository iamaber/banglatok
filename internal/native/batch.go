package native

import (
	"errors"
	"math"
	"slices"

	"github.com/iamaber/banglatok/tokenizer"
)

const (
	bosID = 2
	eosID = 3
	// minRowsParallelIDs is the smallest output copied by more than one worker.
	minRowsParallelIDs = 1 << 16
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

// controls is the number of control IDs in a row: <s> </s> around a text, or
// <s> </s> </s> </s> around and between a pair.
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

// Batch holds encoded IDs until Write copies them out in Layout order.
type Batch struct {
	chunks []chunk
	// parts[i] holds the IDs row i keeps. A pair batch keeps the second text of
	// row i in parts[rows+i].
	parts   [][]int
	rows    int
	pair    bool
	layout  Layout
	workers int
	width   int
	size    int
}

// PairBatch is a Batch of text pairs.
type PairBatch struct{ Batch }

// EncodeBatch splits text into len(lengths) texts of lengths[i] bytes and
// encodes them with up to threads workers. text may alias caller-owned memory
// until the Batch is written or released.
func (r *Registry) EncodeBatch(handle uint64, text string, lengths []uint32, threads int, layout Layout) (*Batch, error) {
	model, err := r.model(handle)
	if err != nil {
		return nil, err
	}
	if !layout.valid(false) {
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
	b := &Batch{rows: len(texts), layout: layout, workers: 1}
	b.encode(model, texts, threads)
	if err := b.shape(); err != nil {
		return nil, err
	}
	return b, nil
}

// encode fills parts with each text's IDs. With MaxLength set it stops each text
// at the returned budget, the IDs a row keeps besides its controls.
func (b *Batch) encode(model *tokenizer.Tokenizer, texts []string, threads int) (budget int) {
	b.parts = make([][]int, len(texts))
	if b.layout.MaxLength > 0 {
		budget = b.layout.MaxLength - b.layout.controls(b.pair)
		if budget == 0 {
			return 0 // the controls fill every row
		}
	}
	counts := make([]int, len(texts))
	b.chunks, b.workers = encodeChunks(model, texts, counts, threads, budget)
	for _, c := range b.chunks {
		ids := c.ids
		for i := c.first; i < c.last; i++ {
			n := counts[i]
			b.parts[i], ids = ids[:n:n], ids[n:]
		}
	}
	return budget
}

// shape computes the padded width and output size, releasing the batch if the
// output would be too large.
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

// Size is the number of IDs Write needs, padding included.
func (b *Batch) Size() int { return b.size }

// Write fills out (len >= Size) with the rows and rows[i] with the unpadded
// length of row i, then releases the batch.
func (b *Batch) Write(out []uint32, rows []uint32) { b.write(out, rows, nil) }

// Write is Batch.Write, also filling firstLengths[i], when non-nil, with the
// IDs row i keeps from its first text.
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

// Release returns scratch buffers; the Batch must not be used afterwards.
func (b *Batch) Release() {
	releaseChunks(b.chunks)
	b.chunks, b.parts = nil, nil
}

// forRows calls row for each of n rows holding ids IDs in total, splitting
// large outputs across workers.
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

// WidenBatch converts len(rows) rows of width IDs, padded as Write pads them,
// into int64 input IDs and their attention mask. The mask is 1 over the rows[i]
// real IDs of row i and 0 over its padding.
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

// truncatePairLengths matches longest_first in Hugging Face tokenizers: only the
// longer text shrinks until both reach half the budget. The longer text keeps the
// spare ID of an odd budget, and the second text keeps it on a tie.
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
	if budget := b.encode(model, slices.Concat(textsA, textsB), threads); budget > 0 {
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
