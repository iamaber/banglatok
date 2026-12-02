package native

import (
	"errors"
	"math"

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
	starts := make([]int, len(b.counts))
	offset := 0
	for i := range b.counts {
		rows[i] = uint32(b.row(i))
		starts[i] = offset
		if b.layout.Width != 0 {
			offset += b.width
		} else {
			offset += int(rows[i])
		}
	}
	write := func(c *chunk) {
		ids := c.ids
		for i := c.first; i < c.last; i++ {
			raw := ids[:b.counts[i]]
			ids = ids[len(raw):]
			n := int(rows[i])
			rowStart := starts[i]
			if b.layout.Width != 0 && b.layout.LeftPad {
				pad := b.width - n
				clear(out[rowStart : rowStart+pad])
				rowStart += pad
			}
			row := out[rowStart:]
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
				clear(out[starts[i]+n : starts[i]+b.width])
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
