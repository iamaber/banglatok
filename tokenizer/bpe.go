package tokenizer

import (
	"fmt"
	"io"
	"math"
	"math/bits"
	"slices"
	"sort"
	"unicode/utf8"
)

// Merge contains piece indexes (not external IDs) and is applied in list order.
type Merge struct {
	Left   int `json:"left"`
	Right  int `json:"right"`
	Result int `json:"result"`
}

const denseRunes = 0x2100

const (
	s2EndLeft uint8 = 1 << iota
	s2StartRight
)

func (t *Tokenizer) initBPE(merges []mergeRule) error {
	pieces := t.pieceCount()
	vocabSize := PieceOffset + pieces
	stage1Count := len(merges)
	if t.model.Version == 3 && t.model.Stage1Merges > 0 {
		stage1Count = t.model.Stage1Merges
		t.stage2Ranks = newMergeTable(len(merges)-stage1Count, vocabSize, len(merges))
		t.stage2Flags = make([]uint8, vocabSize)
	}
	t.mergeRanks = newMergeTable(stage1Count, vocabSize, stage1Count)
	t.characters = map[rune]int{}
	t.denseCharacters = make([]int32, denseRunes)
	for i := range t.denseCharacters {
		t.denseCharacters[i] = -1
	}
	available, reachable := make([]bool, pieces), 0
	for i := range pieces {
		text := t.piece(i)
		if r, size := utf8.DecodeRuneInString(text); size > 0 && size == len(text) {
			if r < denseRunes {
				t.denseCharacters[r] = int32(i)
			} else {
				t.characters[r] = i
			}
			available[i] = true
			reachable++
		}
	}
	isAvailable := func(i uint32) bool { return i < uint32(len(available)) && available[i] }
	for rank, m := range merges {
		if !isAvailable(m[0]) || !isAvailable(m[1]) || m[2] >= uint32(pieces) {
			return fmt.Errorf("invalid BPE merge")
		}
		left, right, result := t.piece(int(m[0])), t.piece(int(m[1])), t.piece(int(m[2]))
		if len(result) != len(left)+len(right) || result[:len(left)] != left || result[len(left):] != right {
			return fmt.Errorf("BPE merge text mismatch")
		}
		l, r, res := PieceOffset+int(m[0]), PieceOffset+int(m[1]), PieceOffset+int(m[2])
		table := &t.mergeRanks
		if rank >= stage1Count {
			table = &t.stage2Ranks
			t.stage2Flags[l] |= s2EndLeft
			t.stage2Flags[r] |= s2StartRight
		}
		if !table.insert(pairKey(l, r), uint64(rank)<<32|uint64(res)) {
			return fmt.Errorf("duplicate BPE merge")
		}
		if !available[m[2]] {
			available[m[2]] = true
			reachable++
		}
	}
	if reachable != pieces {
		return fmt.Errorf("BPE vocabulary contains unreachable pieces")
	}
	if len(t.stage2Flags) > 0 {
		s2Merges := merges[stage1Count:]
		flags := t.stage2Flags
		for changed := true; changed; {
			changed = false
			for i := len(s2Merges) - 1; i >= 0; i-- {
				m := s2Merges[i]
				rf := flags[PieceOffset+m[2]]
				if rf&s2EndLeft != 0 && flags[PieceOffset+m[1]]&s2EndLeft == 0 {
					flags[PieceOffset+m[1]] |= s2EndLeft
					changed = true
				}
				if rf&s2StartRight != 0 && flags[PieceOffset+m[0]]&s2StartRight == 0 {
					flags[PieceOffset+m[0]] |= s2StartRight
					changed = true
				}
			}
		}
	}
	return nil
}

func pairKey(left, right int) uint64 {
	return uint64(uint32(left))<<32 | uint64(uint32(right))
}

const (
	noMerge   = math.MaxUint64
	noMerge32 = math.MaxUint32
)

type mergeTable struct {
	slots32 []mergeSlot32
	slots   []mergeSlot
	shift   uint
}

type mergeSlot32 struct{ key, merge uint32 }
type mergeSlot struct{ key, merge uint64 }

// newMergeTable keeps the load factor at or below one quarter: at one half,
// longer probes cost 3% of validation-corpus encode throughput.
func newMergeTable(n, vocabSize, maxMerges int) mergeTable {
	b := uint(3)
	for 1<<b < 4*n {
		b++
	}
	if vocabSize <= 65536 && maxMerges <= 65535 {
		return mergeTable{slots32: make([]mergeSlot32, 1<<b), shift: 32 - b}
	}
	return mergeTable{slots: make([]mergeSlot, 1<<b), shift: 64 - b}
}

func (m *mergeTable) home64(key uint64) uint64 { return key * 0x9e3779b97f4a7c15 >> m.shift }
func (m *mergeTable) home32(key uint32) uint32 { return key * 0x9e3779b1 >> m.shift }

func (m *mergeTable) insert(key, merge uint64) bool {
	if len(m.slots32) > 0 {
		left, right := uint32(key>>32), uint32(key)
		rank, res := uint32(merge>>32), uint32(merge)
		k := left<<16 | right
		v := rank<<16 | res
		mask := uint32(len(m.slots32) - 1)
		for i := m.home32(k); ; i = (i + 1) & mask {
			switch m.slots32[i].key {
			case 0:
				m.slots32[i] = mergeSlot32{k, v}
				return true
			case k:
				return false
			}
		}
	}
	mask := uint64(len(m.slots) - 1)
	for i := m.home64(key); ; i = (i + 1) & mask {
		switch m.slots[i].key {
		case 0:
			m.slots[i] = mergeSlot{key, merge}
			return true
		case key:
			return false
		}
	}
}

func (m *mergeTable) find32(left, right int) uint32 {
	if uint(left)|uint(right) > math.MaxUint16 {
		return noMerge32
	}
	k := uint32(left)<<16 | uint32(right)
	mask := uint32(len(m.slots32) - 1)
	slots := m.slots32
	for i := (k * 0x9e3779b1) >> m.shift; ; i = (i + 1) & mask {
		s := slots[i]
		if s.key == k {
			return s.merge
		}
		if s.key == 0 {
			return noMerge32
		}
	}
}

func (m *mergeTable) find(key uint64) uint64 {
	if len(m.slots32) > 0 {
		left, right := key>>32, uint64(uint32(key))
		if left|right > math.MaxUint16 {
			return noMerge
		}
		k := uint32(left)<<16 | uint32(right)
		mask := uint32(len(m.slots32) - 1)
		slots := m.slots32
		for i := (k * 0x9e3779b1) >> m.shift; ; i = (i + 1) & mask {
			s := slots[i]
			if s.key == k {
				return uint64(s.merge>>16)<<32 | uint64(s.merge&0xffff)
			}
			if s.key == 0 {
				return noMerge
			}
		}
	}
	mask := uint64(len(m.slots) - 1)
	for i := m.home64(key); ; i = (i + 1) & mask {
		switch s := &m.slots[i]; s.key {
		case key:
			return s.merge
		case 0:
			return noMerge
		}
	}
}

func (m *mergeTable) each(visit func(left, right, rank, result int)) {
	for _, s := range m.slots32 {
		if s.key != 0 {
			visit(int(s.key>>16), int(s.key&0xffff), int(s.merge>>16), int(s.merge&0xffff))
		}
	}
	for _, s := range m.slots {
		if s.key != 0 {
			visit(int(s.key>>32), int(uint32(s.key)), int(s.merge>>32), int(uint32(s.merge)))
		}
	}
}

func (t *Tokenizer) character(r rune) (int, bool) {
	if r < denseRunes {
		id := t.denseCharacters[r]
		return int(id), id >= 0
	}
	id, ok := t.characters[r]
	return id, ok
}

func (t *Tokenizer) appendRunesAsTokens(ids []int, s string) []int {
	dense := t.denseCharacters
	for i := 0; i < len(s); {
		b := s[i]
		if b < utf8.RuneSelf {
			if id := dense[b]; id >= 0 {
				ids = append(ids, PieceOffset+int(id))
			} else {
				ids = append(ids, ByteOffset+int(b))
			}
			i++
			continue
		}
		if b == 0xE0 {
			if r, ok := decodeThreeBytes(s[i:]); ok {
				if id := dense[r]; id >= 0 {
					ids = append(ids, PieceOffset+int(id))
				} else {
					ids = append(ids, ByteOffset+int(b), ByteOffset+int(s[i+1]), ByteOffset+int(s[i+2]))
				}
				i += 3
				continue
			}
		}
		r, w := utf8.DecodeRuneInString(s[i:])
		if id, ok := t.character(r); ok {
			ids = append(ids, PieceOffset+id)
		} else {
			var encoded [utf8.UTFMax]byte
			for _, eb := range encoded[:utf8.EncodeRune(encoded[:], r)] {
				ids = append(ids, ByteOffset+int(eb))
			}
		}
		i += w
	}
	return ids
}

func (t *Tokenizer) appendBPESpaced(ids []int, s string) []int {
	start := len(ids)
	if id := t.denseCharacters[' ']; id >= 0 {
		ids = append(ids, PieceOffset+int(id))
	} else {
		ids = append(ids, ByteOffset+32)
	}
	ids = t.appendRunesAsTokens(ids, s)
	return applyBPETable(ids, start, &t.mergeRanks)
}

func flushStage2Island(ids []int, start, end int, table *mergeTable) int {
	n := end - start
	if n <= 1 {
		return end
	}
	if n == 2 {
		if len(table.slots32) > 0 {
			if m := table.find32(ids[start], ids[start+1]); m != noMerge32 {
				ids[start] = int(uint16(m))
				return start + 1
			}
			return end
		}
		if m := table.find(pairKey(ids[start], ids[start+1])); m != noMerge {
			ids[start] = int(uint32(m))
			return start + 1
		}
		return end
	}
	return applyBPETableRange(ids, start, end, table)
}

func (t *Tokenizer) advanceStage2(ids []int, pending, oldLen int) ([]int, int) {
	flags := t.stage2Flags
	table := &t.stage2Ranks
	w := oldLen
	for i := oldLen; i < len(ids); i++ {
		tok := ids[i]
		f := flags[tok]
		if w > pending && f&s2StartRight == 0 {
			w = flushStage2Island(ids, pending, w, table)
			pending = w
		}
		ids[w] = tok
		w++
		if f&s2EndLeft == 0 {
			if w-pending > 1 {
				w = flushStage2Island(ids, pending, w, table)
			}
			pending = w
		}
	}
	return ids[:w], pending
}

func (t *Tokenizer) finishStage2(ids []int, pending int) []int {
	if len(ids)-pending > 1 {
		end := flushStage2Island(ids, pending, len(ids), &t.stage2Ranks)
		return ids[:end]
	}
	return ids
}

func (t *Tokenizer) applyStage2BPE(ids []int, start int) []int {
	if len(ids)-start < 2 {
		return ids
	}
	ids, pending := t.advanceStage2(ids, start, start)
	return t.finishStage2(ids, pending)
}

type stage2Edge struct {
	other uint32
	res   uint32
}

type stage2Barrier struct {
	tokenToNode []int32
	leftOff     []uint32
	leftEdges   []stage2Edge
	rightOff    []uint32
	rightEdges  []stage2Edge
	nodes       int
}

type s2Scratch struct {
	rStamp []uint32
	lStamp []uint32
	rQueue []int32
	lQueue []int32
	gen    uint32
}

func (t *Tokenizer) buildStage2Barrier() {
	n := len(t.stage2Flags)
	tokenToNode := make([]int32, n)
	for i := range tokenToNode {
		tokenToNode[i] = -1
	}
	var nodes int32
	intern := func(id int) int32 {
		if id < 0 || id >= n {
			return -1
		}
		if idx := tokenToNode[id]; idx >= 0 {
			return idx
		}
		idx := nodes
		nodes++
		tokenToNode[id] = idx
		return idx
	}
	type rawEdge struct{ src, other, res int32 }
	var leftRaw, rightRaw []rawEdge
	t.stage2Ranks.each(func(left, right, _, result int) {
		l := intern(left)
		r := intern(right)
		res := intern(result)
		if l < 0 || r < 0 || res < 0 {
			return
		}
		leftRaw = append(leftRaw, rawEdge{l, r, res})
		rightRaw = append(rightRaw, rawEdge{r, l, res})
	})
	buildCSR := func(edges []rawEdge) ([]uint32, []stage2Edge) {
		off := make([]uint32, nodes+1)
		for _, e := range edges {
			off[e.src+1]++
		}
		for i := range nodes {
			off[i+1] += off[i]
		}
		out := make([]stage2Edge, len(edges))
		pos := make([]uint32, nodes)
		copy(pos, off[:nodes])
		for _, e := range edges {
			p := pos[e.src]
			out[p] = stage2Edge{other: uint32(e.other), res: uint32(e.res)}
			pos[e.src] = p + 1
		}
		return off, out
	}
	leftOff, leftEdges := buildCSR(leftRaw)
	rightOff, rightEdges := buildCSR(rightRaw)
	t.s2Barrier = &stage2Barrier{
		tokenToNode: tokenToNode,
		leftOff:     leftOff,
		leftEdges:   leftEdges,
		rightOff:    rightOff,
		rightEdges:  rightEdges,
		nodes:       int(nodes),
	}
}

func (g *stage2Barrier) canCross(a, b int, sc *s2Scratch) bool {
	if a < 0 || a >= len(g.tokenToNode) || b < 0 || b >= len(g.tokenToNode) {
		return false
	}
	na, nb := g.tokenToNode[a], g.tokenToNode[b]
	if na < 0 || nb < 0 {
		return false
	}
	if sc.gen == math.MaxUint32 {
		clear(sc.rStamp)
		clear(sc.lStamp)
		sc.gen = 1
	} else {
		sc.gen++
	}
	gen := sc.gen
	rQueue := sc.rQueue[:0]
	lQueue := sc.lQueue[:0]

	sc.rStamp[na] = gen
	rQueue = append(rQueue, na)
	for head := 0; head < len(rQueue); head++ {
		x := rQueue[head]
		for _, e := range g.rightEdges[g.rightOff[x]:g.rightOff[x+1]] {
			res := int32(e.res)
			if sc.rStamp[res] != gen {
				sc.rStamp[res] = gen
				rQueue = append(rQueue, res)
			}
		}
	}

	sc.lStamp[nb] = gen
	lQueue = append(lQueue, nb)
	for head := 0; head < len(lQueue); head++ {
		y := lQueue[head]
		for _, e := range g.leftEdges[g.leftOff[y]:g.leftOff[y+1]] {
			res := int32(e.res)
			if sc.lStamp[res] != gen {
				sc.lStamp[res] = gen
				lQueue = append(lQueue, res)
			}
		}
	}

	cross := false
	for _, x := range rQueue {
		for _, e := range g.leftEdges[g.leftOff[x]:g.leftOff[x+1]] {
			if sc.lStamp[e.other] == gen {
				cross = true
				break
			}
		}
		if cross {
			break
		}
	}
	sc.rQueue = rQueue
	sc.lQueue = lQueue
	return cross
}

func (t *Tokenizer) splitStage2Island(ids []int, pending int) ([]int, int, bool) {
	if len(ids)-pending < 2 {
		return ids, pending, false
	}
	t.s2BarrierOnce.Do(t.buildStage2Barrier)
	g := t.s2Barrier
	sc := t.s2Scratch.Swap(nil)
	if sc == nil {
		sc = &s2Scratch{
			rStamp: make([]uint32, g.nodes),
			lStamp: make([]uint32, g.nodes),
			rQueue: make([]int32, 0, 64),
			lQueue: make([]int32, 0, 64),
		}
	}
	defer t.s2Scratch.Store(sc)

	// Cap the backward scan per check so non-splittable islands stay O(1) per doubling step.
	const maxStage2Scan = 256
	cut := -1
	stop := max(pending, len(ids)-1-maxStage2Scan)
	var recent [4]uint64
	var seen map[uint64]struct{}
	distinct := 0
	for j := len(ids) - 1; j > stop; j-- {
		a, b := ids[j-1], ids[j]
		key := pairKey(a, b)
		skip := false
		for k := range min(distinct, len(recent)) {
			if recent[k] == key {
				skip = true
				break
			}
		}
		if skip {
			continue
		}
		if seen != nil {
			if _, ok := seen[key]; ok {
				continue
			}
		}
		if !g.canCross(a, b, sc) {
			cut = j
			break
		}
		if distinct < len(recent) {
			recent[distinct] = key
		} else {
			if seen == nil {
				seen = make(map[uint64]struct{}, 16)
			}
			seen[key] = struct{}{}
		}
		distinct++
	}
	if cut < 0 {
		return ids, pending, false
	}
	newEnd := flushStage2Island(ids, pending, cut, &t.stage2Ranks)
	if newEnd != cut {
		copy(ids[newEnd:], ids[cut:])
		ids = ids[:newEnd+len(ids)-cut]
	}
	return ids, newEnd, true
}

func nextS2Threshold(limit, finalized, open int) int {
	need := limit - finalized
	if need <= 0 {
		return math.MaxInt
	}
	if need < math.MaxInt {
		need++
	}
	if open <= math.MaxInt/2 && open*2 > need {
		return open * 2
	}
	return need
}

func (t *Tokenizer) trySplitStage2(ids []int, first, pending, limit int) ([]int, int, int) {
	var cut bool
	ids, pending, cut = t.splitStage2Island(ids, pending)
	open := len(ids) - pending
	if !cut {
		if open <= math.MaxInt/2 {
			return ids, pending, open * 2
		}
		return ids, pending, math.MaxInt
	}
	return ids, pending, nextS2Threshold(limit, pending-first, open)
}

func (t *Tokenizer) appendBPE(ids []int, s string) []int {
	start := len(ids)
	ids = t.appendRunesAsTokens(ids, s)
	return applyBPETable(ids, start, &t.mergeRanks)
}

func applyBPETable(ids []int, start int, table *mergeTable) []int {
	end := applyBPETableRange(ids, start, len(ids), table)
	return ids[:end]
}

func applyBPETableRange(ids []int, start, end int, table *mergeTable) int {
	if end-start < 2 {
		return end
	}
	if len(table.slots32) > 0 {
		return applyBPETableRange32(ids, start, end, table)
	}
	// 64-bit tables only serve vocabularies past 65,536 IDs; the heap merger
	// applies the same rank order exactly.
	return appendBPELongRange(ids, start, end-start, table)
}

func applyBPETableRange32(ids []int, start, end int, table *mergeTable) int {
	word := ids[start:end]
	if len(word) == 2 {
		if m := table.find32(word[0], word[1]); m != noMerge32 {
			word[0] = int(uint16(m))
			return start + 1
		}
		return end
	}
	var local [64]uint32
	merges := local[:]
	best := uint32(noMerge32)
	p, i := 0, 0
	if len(word) > len(merges) {
		for ; i+1 < len(word); i++ {
			best = table.find32(word[i], word[i+1])
			if best != noMerge32 {
				break
			}
		}
		if best == noMerge32 {
			return end
		}
		merges = make([]uint32, len(word))
		for j := range merges[:i] {
			merges[j] = noMerge32
		}
		merges[i] = best
		p = i
		i++
	}
	for ; i+1 < len(word); i++ {
		m := table.find32(word[i], word[i+1])
		merges[i] = m
		if m < best {
			best = m
			p = i
		}
	}
	if best == noMerge32 {
		return end
	}
	for steps := 0; len(word) > 1; steps++ {
		if steps > 0 {
			if steps == longBPESteps && len(word) > longBPEThreshold && len(word) <= math.MaxInt32 {
				return appendBPELongRange(ids, start, len(word), table)
			}
			var ok bool
			p, ok = bestMerge32(merges[:len(word)-1])
			if !ok {
				break
			}
			best = merges[p]
		}
		result := int(uint16(best))
		word[p] = result
		n, again := p+1, false
		for i := p + 2; i < len(word); i++ {
			if merges[i] == best && i+1 < len(word) {
				word[n] = result
				i++
				again = true
			} else {
				word[n], merges[n] = word[i], merges[i]
			}
			n++
		}
		word = word[:n]
		if p > 0 {
			merges[p-1] = table.find32(word[p-1], result)
		}
		if p+1 < n {
			merges[p] = table.find32(result, word[p+1])
		}
		if !again {
			continue
		}
		for i := p + 1; i < n; i++ {
			if word[i] != result {
				continue
			}
			merges[i-1] = table.find32(word[i-1], result)
			if i+1 < n {
				merges[i] = table.find32(result, word[i+1])
			}
		}
	}
	return start + len(word)
}

func bestMerge32(merges []uint32) (int, bool) {
	first := uint64(0xffff)<<32 | math.MaxUint32
	for i, m := range merges {
		key := uint64(m>>16)<<32 | uint64(i)
		_, less := bits.Sub64(key, first, 0)
		first ^= (key ^ first) & -less
	}
	return int(uint32(first)), first>>32 != 0xffff
}

const (
	longBPEThreshold = 256
	longBPESteps     = 16
)

func appendBPELongRange(ids []int, start, wordLen int, table *mergeTable) int {
	const deadNode = -2
	word := ids[start : start+wordLen]
	n := len(word)
	prev := make([]int32, n)
	next := make([]int32, n)
	h := make([]uint64, 0, n)
	for i := range n {
		prev[i] = int32(i - 1)
		next[i] = int32(i + 1)
	}
	next[n-1] = -1
	for i := 0; i+1 < n; i++ {
		if m := table.find(pairKey(word[i], word[i+1])); m != noMerge {
			h = append(h, m&^math.MaxUint32|uint64(i))
		}
	}
	bpeHeapInit(h)
	var batch []uint64
	var merged []int
	for len(h) > 0 {
		rank := h[0] >> 32
		batch = batch[:0]
		for len(h) > 0 && h[0]>>32 == rank {
			var entry uint64
			h, entry = bpeHeapPop(h)
			batch = append(batch, entry)
		}
		slices.Sort(batch)
		merged = merged[:0]
		for _, entry := range batch {
			pos := int(uint32(entry))
			if prev[pos] == deadNode {
				continue
			}
			right := int(next[pos])
			if right < 0 {
				continue
			}
			m := table.find(pairKey(word[pos], word[right]))
			if m>>32 != rank {
				continue
			}
			word[pos] = int(uint32(m))
			after := next[right]
			next[pos] = after
			if after >= 0 {
				prev[after] = int32(pos)
			}
			prev[right] = deadNode
			merged = append(merged, pos)
		}
		for _, pos := range merged {
			if left := int(prev[pos]); left >= 0 {
				if lm := table.find(pairKey(word[left], word[pos])); lm != noMerge {
					h = bpeHeapPush(h, lm&^math.MaxUint32|uint64(left))
				}
			}
			if after := int(next[pos]); after >= 0 {
				if rm := table.find(pairKey(word[pos], word[after])); rm != noMerge {
					h = bpeHeapPush(h, rm&^math.MaxUint32|uint64(pos))
				}
			}
		}
	}
	out := 0
	for i := 0; i >= 0; i = int(next[i]) {
		word[out] = word[i]
		out++
	}
	return start + out
}

func bpeHeapInit(h []uint64) {
	for i := len(h)/2 - 1; i >= 0; i-- {
		bpeHeapDown(h, i)
	}
}

func bpeHeapPush(h []uint64, v uint64) []uint64 {
	h = append(h, v)
	i := len(h) - 1
	for i > 0 {
		p := (i - 1) / 2
		if h[p] <= h[i] {
			break
		}
		h[p], h[i] = h[i], h[p]
		i = p
	}
	return h
}

func bpeHeapPop(h []uint64) ([]uint64, uint64) {
	v := h[0]
	last := len(h) - 1
	h[0] = h[last]
	h = h[:last]
	if len(h) > 0 {
		bpeHeapDown(h, 0)
	}
	return h, v
}

func bpeHeapDown(h []uint64, i int) {
	n := len(h)
	for {
		left := 2*i + 1
		if left >= n {
			return
		}
		smallest := left
		if right := left + 1; right < n && h[right] < h[left] {
			smallest = right
		}
		if h[i] <= h[smallest] {
			return
		}
		h[i], h[smallest] = h[smallest], h[i]
		i = smallest
	}
}

type pairItem struct {
	pair     [2]int
	count    float64
	revision int
}

// Same sift steps as container/heap, so tied items pop in the same order.
type pairHeap []pairItem

func (h pairHeap) less(i, j int) bool {
	a, b := &h[i], &h[j]
	if a.count != b.count {
		return a.count > b.count
	}
	if a.pair[0] != b.pair[0] {
		return a.pair[0] < b.pair[0]
	}
	return a.pair[1] < b.pair[1]
}

func (h *pairHeap) push(item pairItem) {
	*h = append(*h, item)
	s := *h
	for j := len(s) - 1; j > 0; {
		i := (j - 1) / 2
		if !s.less(j, i) {
			break
		}
		s[i], s[j] = s[j], s[i]
		j = i
	}
}

func (h *pairHeap) pop() pairItem {
	s := *h
	n := len(s) - 1
	s[0], s[n] = s[n], s[0]
	for i := 0; ; {
		j := 2*i + 1
		if j >= n {
			break
		}
		if j2 := j + 1; j2 < n && s.less(j2, j) {
			j = j2
		}
		if !s.less(j, i) {
			break
		}
		s[i], s[j] = s[j], s[i]
		i = j
	}
	*h = s[:n]
	return s[n]
}

// TrainBPE shares Train's normalization, corpus weights, characters and byte fallback.
func TrainBPE(counts map[string]float64, vocab, maxPieceRunes int, log io.Writer) (Model, error) {
	m := Model{Version: 1, Algorithm: "bpe", Normalization: Normalization}
	if vocab <= PieceOffset || maxPieceRunes < 1 {
		return m, fmt.Errorf("invalid BPE configuration")
	}
	input, valid := prepareTrainingInput(counts)
	if !valid {
		return m, fmt.Errorf("invalid word")
	}
	err := trainBPE(&m, input, vocab, maxPieceRunes, 0, nil, log)
	return m, err
}

// WeightedTokens.IDs are 0-based indexes into Model.Pieces, not token IDs.
type WeightedTokens struct {
	IDs    []int
	Weight float64
}

func TrainBPEv3(counts map[string]float64, preTokenizer string, vocab, maxPieceRunes int, log io.Writer) (Model, error) {
	return TrainBPEv3Config(counts, BPEConfig{PreTokenizer: preTokenizer, VocabSize: vocab, MaxPieceRunes: maxPieceRunes, Log: log})
}

type BPEConfig struct {
	PreTokenizer  string
	VocabSize     int
	MaxPieceRunes int
	// MinCharCount > 0 drops rarer characters (by RawCounts, else by weight), except ASCII, Bengali,
	// dandas and ZWNJ/ZWJ; dropped ones encode as UTF-8 bytes and never merge.
	MinCharCount int
	RawCounts    map[string]int
	Log          io.Writer
}

func TrainBPEv3Config(counts map[string]float64, cfg BPEConfig) (Model, error) {
	m := Model{Version: 3, Algorithm: "bpe", Normalization: Normalization, PreTokenizer: cfg.PreTokenizer}
	if !ValidPreTokenizer(cfg.PreTokenizer) || cfg.VocabSize <= PieceOffset || cfg.MaxPieceRunes < 1 || cfg.MinCharCount < 0 {
		return m, fmt.Errorf("invalid v3 BPE configuration")
	}
	input, valid := prepareV3TrainingInput(counts)
	if !valid {
		return m, fmt.Errorf("invalid v3 training chunk")
	}
	err := trainBPE(&m, input, cfg.VocabSize, cfg.MaxPieceRunes, cfg.MinCharCount, cfg.RawCounts, cfg.Log)
	return m, err
}

func trainBPE(m *Model, input trainingInput, vocab, maxPieceRunes, minCharCount int, rawCounts map[string]int, log io.Writer) error {
	alphabet := input.alphabet()
	if minCharCount > 0 {
		alphabet = frequentCharacters(input, alphabet, float64(minCharCount), rawCounts)
	}
	if len(alphabet)+PieceOffset > vocab {
		return fmt.Errorf("vocabulary too small")
	}
	index := make(map[string]int, len(alphabet))
	for _, s := range alphabet {
		index[s] = len(m.Pieces)
		m.Pieces = append(m.Pieces, Piece{s, 0})
	}
	words := make([][]int, len(input.words))
	freq := make([]float64, len(input.words))
	for i, w := range input.words {
		freq[i] = w.count
		for _, r := range w.text {
			id, ok := index[string(r)]
			if !ok {
				id = -1
			}
			words[i] = append(words[i], id)
		}
	}
	var allow func(a, b int) bool
	if len(alphabet) < len(input.characters) {
		allow = func(a, b int) bool { return a >= 0 && b >= 0 }
	}
	return runBPEMerges(m, index, words, freq, vocab, maxPieceRunes, allow, log)
}

func frequentCharacters(input trainingInput, alphabet []string, minCount float64, rawCounts map[string]int) []string {
	counts := make(map[rune]float64, len(alphabet))
	for _, w := range input.words {
		weight := w.count
		if rawCounts != nil {
			weight = float64(rawCounts[w.text])
		}
		for _, r := range w.text {
			counts[r] += weight
		}
	}
	kept := alphabet[:0:0]
	for _, s := range alphabet {
		r, _ := utf8.DecodeRuneInString(s)
		if r < utf8.RuneSelf || (r >= 0x0980 && r <= 0x09ff) || r == 0x0964 || r == 0x0965 ||
			r == 0x200c || r == 0x200d || counts[r] >= minCount {
			kept = append(kept, s)
		}
	}
	return kept
}

type Stage2Mode int

const (
	Stage2Unrestricted Stage2Mode = iota
	Stage2WordOnly
	Stage2WordPunct
)

func TrainSuperBPEStage2(stage1 Model, weighted []WeightedTokens, vocab, maxPieceRunes int, wordOnly bool, log io.Writer) (Model, error) {
	mode := Stage2Unrestricted
	if wordOnly {
		mode = Stage2WordOnly
	}
	return TrainSuperBPEStage2Mode(stage1, weighted, vocab, maxPieceRunes, mode, log)
}

func TrainSuperBPEStage2Mode(stage1 Model, weighted []WeightedTokens, vocab, maxPieceRunes int, mode Stage2Mode, log io.Writer) (Model, error) {
	if stage1.Version != 3 || stage1.Algorithm != "bpe" {
		return Model{}, fmt.Errorf("stage 2 requires a version 3 BPE stage 1 model")
	}
	// Stage1Merges == 0 means a model without Stage 2, so Stage 2 needs at
	// least one Stage-1 merge to mark its start.
	if len(stage1.Merges) == 0 {
		return Model{}, fmt.Errorf("stage 2 requires a stage 1 model with merges")
	}
	if stage1.Stage1Merges > 0 {
		return Model{}, fmt.Errorf("stage 1 model already has stage 2 merges")
	}
	if mode != Stage2Unrestricted && mode != Stage2WordOnly && mode != Stage2WordPunct {
		return Model{}, fmt.Errorf("unknown stage 2 mode %d", mode)
	}
	if vocab <= len(stage1.Pieces)+PieceOffset || maxPieceRunes < 1 {
		return Model{}, fmt.Errorf("invalid stage 2 SuperBPE configuration")
	}
	for _, item := range weighted {
		for _, id := range item.IDs {
			if id < 0 || id >= len(stage1.Pieces) {
				return Model{}, fmt.Errorf("stage 2 sequence has piece index %d outside [0, %d)", id, len(stage1.Pieces))
			}
		}
	}
	m := stage1
	m.Pieces = append([]Piece(nil), stage1.Pieces...)
	m.Merges = append([]Merge(nil), stage1.Merges...)
	m.Stage1Merges = len(stage1.Merges)

	index := make(map[string]int, len(m.Pieces))
	for i, p := range m.Pieces {
		index[p.Text] = i
	}
	seqs := make([][]int, 0, len(weighted))
	freq := make([]float64, 0, len(weighted))
	for _, item := range weighted {
		if len(item.IDs) < 2 || item.Weight <= 0 {
			continue
		}
		cp := append([]int(nil), item.IDs...)
		seqs = append(seqs, cp)
		freq = append(freq, item.Weight)
	}
	var allow func(a, b int) bool
	switch mode {
	case Stage2WordOnly:
		wordOK := make([]bool, len(m.Pieces))
		for i, p := range m.Pieces {
			wordOK[i] = PieceIsStrictWordOnly(p.Text)
		}
		allow = func(a, b int) bool {
			for len(wordOK) <= max(a, b) {
				wordOK = append(wordOK, PieceIsStrictWordOnly(m.Pieces[len(wordOK)].Text))
			}
			return wordOK[a] && wordOK[b]
		}
	case Stage2WordPunct:
		leftOK := make([]bool, len(m.Pieces))
		rightOK := make([]bool, len(m.Pieces))
		for i, p := range m.Pieces {
			leftOK[i] = PieceIsStrictWordOnly(p.Text)
			rightOK[i], _ = PieceIsWordOrTrailingPunct(p.Text)
		}
		allow = func(a, b int) bool {
			for len(leftOK) <= max(a, b) {
				text := m.Pieces[len(leftOK)].Text
				leftOK = append(leftOK, PieceIsStrictWordOnly(text))
				rok, _ := PieceIsWordOrTrailingPunct(text)
				rightOK = append(rightOK, rok)
			}
			return leftOK[a] && rightOK[b]
		}
	}
	if err := runBPEMerges(&m, index, seqs, freq, vocab, maxPieceRunes, allow, log); err != nil {
		return m, err
	}
	return m, nil
}

func runBPEMerges(m *Model, index map[string]int, words [][]int, freq []float64, vocab, maxPieceRunes int, allow func(a, b int) bool, log io.Writer) error {
	totals := map[[2]int]float64{}
	members := map[[2]int]map[int]struct{}{}
	revisions := map[[2]int]int{}
	done := map[[2]int]bool{}
	countPairs := func(out map[[2]int]int, ids []int) {
		clear(out)
		for i := 0; i+1 < len(ids); i++ {
			if allow != nil && !allow(ids[i], ids[i+1]) {
				continue
			}
			out[[2]int{ids[i], ids[i+1]}]++
		}
	}
	before := map[[2]int]int{}
	after := map[[2]int]int{}
	changed := map[[2]int]struct{}{}
	var affected []int
	for i, ids := range words {
		countPairs(before, ids)
		for p, n := range before {
			totals[p] += float64(n) * freq[i]
			if members[p] == nil {
				members[p] = map[int]struct{}{}
			}
			members[p][i] = struct{}{}
		}
	}
	h := make(pairHeap, 0, len(totals))
	for p, n := range totals {
		h.push(pairItem{p, n, 0})
	}
	for len(m.Pieces)+PieceOffset < vocab {
		if len(h) == 0 {
			if m.Version == 1 {
				return fmt.Errorf("insufficient merge candidates for vocabulary %d", vocab)
			}
			return fmt.Errorf("insufficient merge candidates for vocabulary %d (reached %d)", vocab, len(m.Pieces)+PieceOffset)
		}
		item := h.pop()
		p := item.pair
		if item.revision != revisions[p] || done[p] || item.count <= 1e-12 {
			continue
		}
		text := m.Pieces[p[0]].Text + m.Pieces[p[1]].Text
		if utf8.RuneCountInString(text) > maxPieceRunes {
			done[p] = true
			delete(members, p)
			continue
		}
		result, ok := index[text]
		if !ok {
			result = len(m.Pieces)
			index[text] = result
			m.Pieces = append(m.Pieces, Piece{text, 0})
		}
		m.Merges = append(m.Merges, Merge{p[0], p[1], result})
		done[p] = true
		affected = affected[:0]
		for i := range members[p] {
			affected = append(affected, i)
		}
		delete(members, p)
		sort.Ints(affected)
		clear(changed)
		for _, i := range affected {
			old := words[i]
			countPairs(before, old)
			out := 0
			for j := 0; j < len(old); j++ {
				if j+1 < len(old) && old[j] == p[0] && old[j+1] == p[1] {
					old[out] = result
					j++
				} else {
					old[out] = old[j]
				}
				out++
			}
			afterIDs := old[:out]
			words[i] = afterIDs
			countPairs(after, afterIDs)
			for q, nb := range before {
				na := after[q]
				if na == nb {
					continue
				}
				totals[q] -= float64(nb) * freq[i]
				if na > 0 {
					totals[q] += float64(na) * freq[i]
				}
				changed[q] = struct{}{}
				if na == 0 {
					if mset := members[q]; mset != nil {
						delete(mset, i)
						if len(mset) == 0 {
							delete(members, q)
						}
					}
				}
			}
			for q, na := range after {
				if _, existed := before[q]; existed {
					continue
				}
				totals[q] += float64(na) * freq[i]
				changed[q] = struct{}{}
				if members[q] == nil {
					members[q] = map[int]struct{}{}
				}
				members[q][i] = struct{}{}
			}
		}
		for q := range changed {
			revisions[q]++
			if !done[q] && totals[q] > 1e-12 {
				h.push(pairItem{q, totals[q], revisions[q]})
			}
		}
		if log != nil && len(m.Merges)%1000 == 0 {
			fmt.Fprintf(log, "merges=%d vocabulary=%d\n", len(m.Merges), len(m.Pieces)+PieceOffset)
		}
	}
	return nil
}
