package native

import (
	"fmt"
	"sync"
	"sync/atomic"
	"unicode/utf8"

	"github.com/iamaber/banglatok/tokenizer"
)

const (
	minOffsetsParallelIDs = 4096
	minOffsetsWorkerIDs   = 1024
	minOffsetsChunkIDs    = 512
)

// offsetTable caches per-piece rune lengths and space-fusion metadata for a
// loaded tokenizer handle so ComputeOffsets needs no allocations per token.
type offsetTable struct {
	pieceRuneLens    []int32
	pieceStartsSpace []bool
	fusion           []int32
	base             uint32
	vocab            uint32
	stripLeadSpace   bool
}

func newOffsetTable(model *tokenizer.Tokenizer) *offsetTable {
	pieces, fusion := model.Vocabulary()
	lens := make([]int32, len(pieces))
	startsSpace := make([]bool, len(pieces))
	for i, p := range pieces {
		lens[i] = int32(utf8.RuneCountInString(p))
		startsSpace[i] = len(p) > 0 && p[0] == ' '
	}
	fus := make([]int32, len(fusion))
	for i, f := range fusion {
		fus[i] = int32(f)
	}
	base := uint32(tokenizer.PieceOffset + len(pieces))
	return &offsetTable{
		pieceRuneLens:    lens,
		pieceStartsSpace: startsSpace,
		fusion:           fus,
		base:             base,
		vocab:            base + uint32(len(fusion)),
		stripLeadSpace:   model.Version() == 3,
	}
}

func utf8SeqLen(lead uint32) int {
	if lead < 0x80 {
		return 1
	}
	if lead < 0xE0 {
		return 2
	}
	if lead < 0xF0 {
		return 3
	}
	return 4
}

// sequenceOffsets writes (start, end) character spans in normalized text for
// each ID in ids into out (which must have length >= 2*len(ids)).
func (t *offsetTable) sequenceOffsets(ids []uint32, out []int32) error {
	var pos int32
	pendingCount := 0
	pendingExpected := 0
	pendingSpaceStart := int32(-1)
	firstTextSeen := false
	outIdx := 0

	flushPending := func() {
		if pendingCount == 0 {
			return
		}
		if pendingSpaceStart >= 0 {
			out[outIdx] = pendingSpaceStart
			out[outIdx+1] = pos + 1
			outIdx += 2
			for k := 1; k < pendingCount; k++ {
				out[outIdx] = pos
				out[outIdx+1] = pos + 1
				outIdx += 2
			}
			pendingSpaceStart = -1
		} else {
			for k := 0; k < pendingCount; k++ {
				out[outIdx] = pos
				out[outIdx+1] = pos + 1
				outIdx += 2
			}
		}
		pos++
		pendingCount = 0
		pendingExpected = 0
	}

	for idx, id := range ids {
		if id < tokenizer.ByteOffset {
			flushPending()
			out[outIdx] = 0
			out[outIdx+1] = 0
			outIdx += 2
			continue
		}
		if id < tokenizer.PieceOffset {
			b := id - tokenizer.ByteOffset
			if !firstTextSeen {
				firstTextSeen = true
				if t.stripLeadSpace && b == 0x20 {
					hasNext := false
					for _, nextID := range ids[idx+1:] {
						if nextID >= tokenizer.ByteOffset {
							hasNext = true
							break
						}
					}
					out[outIdx] = 0
					if hasNext {
						out[outIdx+1] = 1
					} else {
						out[outIdx+1] = 0
					}
					outIdx += 2
					continue
				}
			}
			if b < 0x80 {
				flushPending()
				out[outIdx] = pos
				out[outIdx+1] = pos + 1
				outIdx += 2
				pos++
			} else if pendingCount == 0 || (b&0xC0) != 0x80 {
				flushPending()
				pendingCount = 1
				pendingExpected = utf8SeqLen(b)
				if pendingCount >= pendingExpected {
					flushPending()
				}
			} else {
				pendingCount++
				if pendingCount >= pendingExpected {
					flushPending()
				}
			}
			continue
		}
		flushPending()
		if id < t.base {
			pieceIdx := id - tokenizer.PieceOffset
			span := t.pieceRuneLens[pieceIdx]
			if !firstTextSeen && span > 0 {
				firstTextSeen = true
				if t.stripLeadSpace && t.pieceStartsSpace[pieceIdx] {
					span--
					if span == 0 {
						hasNext := false
						for _, nextID := range ids[idx+1:] {
							if nextID >= tokenizer.ByteOffset {
								hasNext = true
								break
							}
						}
						out[outIdx] = 0
						if hasNext {
							out[outIdx+1] = 1
						} else {
							out[outIdx+1] = 0
						}
						outIdx += 2
						continue
					}
				}
			}
			out[outIdx] = pos
			out[outIdx+1] = pos + span
			outIdx += 2
			pos += span
			continue
		}
		if id >= t.vocab {
			return fmt.Errorf("%w %d", tokenizer.ErrInvalidTokenID, id)
		}
		firstTextSeen = true
		fusedBase := uint32(t.fusion[id-t.base])
		if fusedBase >= tokenizer.PieceOffset {
			span := 1 + t.pieceRuneLens[fusedBase-tokenizer.PieceOffset]
			out[outIdx] = pos
			out[outIdx+1] = pos + span
			outIdx += 2
			pos += span
		} else {
			b := fusedBase - tokenizer.ByteOffset
			if b < 0x80 {
				out[outIdx] = pos
				out[outIdx+1] = pos + 2
				outIdx += 2
				pos += 2
			} else {
				pendingSpaceStart = pos
				pos++
				pendingCount = 1
				pendingExpected = utf8SeqLen(b)
				if pendingCount >= pendingExpected {
					flushPending()
				}
			}
		}
	}
	flushPending()
	return nil
}

type offsetsChunk struct {
	first, last int
	idStart     int
	err         error
}

// ComputeOffsets computes (start, end) character spans in normalized text for
// every token ID in ids and writes 2*len(ids) int32 values to out.
//
// When width > 0, ids is a padded matrix of len(rowLengths) rows of stride
// width and rowLengths[i] holds row i's unpadded length. When width == 0, ids
// is ragged and rowLengths[i] is row i's length.
//
// When splitLengths != nil, each row represents a text pair whose first
// segment has splitLengths[i] tokens (excluding special tokens). If special is
// true, each unpadded row has layout [BOS, A..., EOS, EOS, B..., EOS];
// otherwise [A..., B...].
func (r *Registry) ComputeOffsets(
	handle uint64,
	ids []uint32,
	rowLengths []uint32,
	splitLengths []uint32,
	width int,
	leftPad bool,
	special bool,
	threads int,
	out []int32,
) error {
	tbl, err := r.offsetTable(handle)
	if err != nil {
		return err
	}
	if width < 0 || len(out) < 2*len(ids) {
		return ErrLayout
	}
	count := len(rowLengths)
	if splitLengths != nil && len(splitLengths) != count {
		return ErrBatchLengths
	}
	reserve := 0
	if special {
		reserve = 4
	}
	if width > 0 {
		if count > 0 && (len(ids)%width != 0 || len(ids)/width != count) {
			return ErrBatchLengths
		}
		if count == 0 && len(ids) != 0 {
			return ErrBatchLengths
		}
		if splitLengths != nil {
			for i := range count {
				unpadded := int(rowLengths[i])
				if unpadded > width || unpadded < reserve || int(splitLengths[i]) > unpadded-reserve {
					return ErrBatchLengths
				}
			}
		}
	} else {
		if !validateCounts(len(ids), rowLengths) {
			return ErrBatchLengths
		}
		if splitLengths != nil {
			for i := range count {
				unpadded := int(rowLengths[i])
				if unpadded < reserve || int(splitLengths[i]) > unpadded-reserve {
					return ErrBatchLengths
				}
			}
		}
	}
	if count == 0 || len(ids) == 0 {
		return nil
	}

	chunks, workers := splitOffsets(len(ids), rowLengths, width, Threads(threads))
	runChunk := func(c *offsetsChunk) {
		pos := c.idStart
		for i := c.first; i < c.last; i++ {
			rowLen := width
			if width == 0 {
				rowLen = int(rowLengths[i])
			}
			rowIDs := ids[pos : pos+rowLen]
			rowOut := out[2*pos : 2*(pos+rowLen)]
			if splitLengths == nil {
				if err := tbl.sequenceOffsets(rowIDs, rowOut); err != nil {
					c.err = err
					return
				}
			} else {
				unpadded := int(rowLengths[i])
				activeStart := 0
				if width > 0 {
					pad := width - unpadded
					if leftPad {
						clear(rowOut[:2*pad])
						activeStart = pad
					} else {
						clear(rowOut[2*unpadded : 2*width])
					}
				}
				activeIDs := rowIDs[activeStart : activeStart+unpadded]
				activeOut := rowOut[2*activeStart : 2*(activeStart+unpadded)]
				la := int(splitLengths[i])
				if special {
					activeOut[0], activeOut[1] = 0, 0
					if err := tbl.sequenceOffsets(activeIDs[1:1+la], activeOut[2:2*(1+la)]); err != nil {
						c.err = err
						return
					}
					sep := 2 * (1 + la)
					activeOut[sep], activeOut[sep+1] = 0, 0
					activeOut[sep+2], activeOut[sep+3] = 0, 0
					lb := unpadded - 4 - la
					bStart := 3 + la
					if err := tbl.sequenceOffsets(activeIDs[bStart:bStart+lb], activeOut[2*bStart:2*(bStart+lb)]); err != nil {
						c.err = err
						return
					}
					end := 2 * (unpadded - 1)
					activeOut[end], activeOut[end+1] = 0, 0
				} else {
					if err := tbl.sequenceOffsets(activeIDs[:la], activeOut[:2*la]); err != nil {
						c.err = err
						return
					}
					if err := tbl.sequenceOffsets(activeIDs[la:unpadded], activeOut[2*la:2*unpadded]); err != nil {
						c.err = err
						return
					}
				}
			}
			pos += rowLen
		}
	}

	if workers <= 1 {
		for i := range chunks {
			runChunk(&chunks[i])
		}
	} else {
		var next atomic.Int64
		var done sync.WaitGroup
		for range workers {
			done.Add(1)
			go func() {
				defer done.Done()
				for i := int(next.Add(1) - 1); i < len(chunks); i = int(next.Add(1) - 1) {
					runChunk(&chunks[i])
				}
			}()
		}
		done.Wait()
	}
	for i := range chunks {
		if chunks[i].err != nil {
			return chunks[i].err
		}
	}
	return nil
}

func splitOffsets(total int, rowLengths []uint32, width int, threads int) ([]offsetsChunk, int) {
	count := len(rowLengths)
	if count == 0 {
		return nil, 1
	}
	workers := min(threads, total/minOffsetsWorkerIDs, count)
	if workers <= 1 || total < minOffsetsParallelIDs {
		return []offsetsChunk{{first: 0, last: count, idStart: 0}}, 1
	}
	target := max(total/(4*workers), minOffsetsChunkIDs)
	chunks := make([]offsetsChunk, 0, total/target+1)
	first, size, pos, chunkStart := 0, 0, 0, 0
	for i := range count {
		n := width
		if width == 0 {
			n = int(rowLengths[i])
		}
		size += n
		pos += n
		if size >= target {
			chunks = append(chunks, offsetsChunk{first: first, last: i + 1, idStart: chunkStart})
			first, size, chunkStart = i+1, 0, pos
		}
	}
	if first < count {
		chunks = append(chunks, offsetsChunk{first: first, last: count, idStart: chunkStart})
	}
	return chunks, min(workers, len(chunks))
}
