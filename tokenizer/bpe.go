package tokenizer

import (
	"container/heap"
	"fmt"
	"io"
	"math"
	"math/bits"
	"sort"
	"unicode/utf8"
)

// Merge contains piece indexes (not external IDs) and is applied in list order.
type Merge struct {
	Left   int `json:"left"`
	Right  int `json:"right"`
	Result int `json:"result"`
}

// denseRunes covers Latin, Bengali and general punctuation with a slice lookup.
const denseRunes = 0x2100

func (t *Tokenizer) initBPE() error {
	t.mergeRanks = newMergeTable(len(t.model.Merges))
	t.characters = map[rune]int{}
	t.denseCharacters = make([]int32, denseRunes)
	for i := range t.denseCharacters {
		t.denseCharacters[i] = -1
	}
	available, reachable := make([]bool, len(t.model.Pieces)), 0
	for i, p := range t.model.Pieces {
		if r, size := utf8.DecodeRuneInString(p.Text); size > 0 && size == len(p.Text) {
			if r < denseRunes {
				t.denseCharacters[r] = int32(i)
			} else {
				t.characters[r] = i
			}
			available[i] = true
			reachable++
		}
	}
	isAvailable := func(i int) bool { return i >= 0 && i < len(available) && available[i] }
	for rank, m := range t.model.Merges {
		if !isAvailable(m.Left) || !isAvailable(m.Right) || m.Result < 0 || m.Result >= len(t.model.Pieces) {
			return fmt.Errorf("invalid BPE merge")
		}
		left, right, result := t.model.Pieces[m.Left].Text, t.model.Pieces[m.Right].Text, t.model.Pieces[m.Result].Text
		if len(result) != len(left)+len(right) || result[:len(left)] != left || result[len(left):] != right {
			return fmt.Errorf("BPE merge text mismatch")
		}
		if !t.mergeRanks.insert(pairKey(PieceOffset+m.Left, PieceOffset+m.Right), uint64(rank)<<32|uint64(PieceOffset+m.Result)) {
			return fmt.Errorf("duplicate BPE merge")
		}
		if !available[m.Result] {
			available[m.Result] = true
			reachable++
		}
	}
	if reachable != len(t.model.Pieces) {
		return fmt.Errorf("BPE vocabulary contains unreachable pieces")
	}
	return nil
}

func pairKey(left, right int) uint64 {
	return uint64(uint32(left))<<32 | uint64(uint32(right))
}

// noMerge sorts after every packed merge.
const noMerge = math.MaxUint64

// mergeTable maps a packed ID pair to rank<<32 | result ID with linear-probing
// open addressing. Key 0 marks an empty slot; no pair of real IDs packs to 0.
type mergeTable struct {
	slots []mergeSlot
	shift uint
}

type mergeSlot struct{ key, merge uint64 }

func newMergeTable(n int) mergeTable {
	bits := uint(3)
	for 1<<bits < 4*n {
		bits++
	}
	return mergeTable{make([]mergeSlot, 1<<bits), 64 - bits}
}

// home is the first probed slot: a multiplicative (Fibonacci) hash.
func (m *mergeTable) home(key uint64) uint64 { return key * 0x9e3779b97f4a7c15 >> m.shift }

func (m *mergeTable) insert(key, merge uint64) bool {
	mask := uint64(len(m.slots) - 1)
	for i := m.home(key); ; i = (i + 1) & mask {
		switch m.slots[i].key {
		case 0:
			m.slots[i] = mergeSlot{key, merge}
			return true
		case key:
			return false
		}
	}
}

func (m *mergeTable) find(key uint64) uint64 {
	mask := uint64(len(m.slots) - 1)
	for i := m.home(key); ; i = (i + 1) & mask {
		switch s := &m.slots[i]; s.key {
		case key:
			return s.merge
		case 0:
			return noMerge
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

// merge returns rank<<32 | result ID for a pair, or noMerge.
func (t *Tokenizer) merge(left, right int) uint64 {
	return t.mergeRanks.find(pairKey(left, right))
}

func (t *Tokenizer) appendBPE(ids []int, s string) []int {
	start := len(ids)
	for _, r := range s {
		if id, ok := t.character(r); ok {
			ids = append(ids, PieceOffset+id)
		} else {
			var encoded [utf8.UTFMax]byte
			for _, b := range encoded[:utf8.EncodeRune(encoded[:], r)] {
				ids = append(ids, ByteOffset+int(b))
			}
		}
	}
	word := ids[start:]
	if len(word) < 2 {
		return ids
	}
	// merges[i] packs the rank and result of the pair at i, so the minimum is
	// the next merge and equal values mark its occurrences.
	var local [64]uint64
	merges := local[:]
	if len(word) > len(merges) {
		merges = make([]uint64, len(word))
	}
	for i := 0; i+1 < len(word); i++ {
		merges[i] = t.merge(word[i], word[i+1])
	}
	for len(word) > 1 {
		p, ok := bestMerge(merges[:len(word)-1])
		if !ok {
			break
		}
		// Compact in place; an unmerged token keeps its old right-pair merge,
		// which stays valid unless its right neighbour was merged.
		best := merges[p]
		result := int(uint32(best))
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
			merges[p-1] = t.merge(word[p-1], result)
		}
		if p+1 < n {
			merges[p] = t.merge(result, word[p+1])
		}
		if !again {
			continue
		}
		for i := p + 1; i < n; i++ {
			if word[i] != result {
				continue
			}
			merges[i-1] = t.merge(word[i-1], result)
			if i+1 < n {
				merges[i] = t.merge(result, word[i+1])
			}
		}
	}
	return ids[:start+len(word)]
}

// bestMerge returns the position of the lowest-ranked merge, the first one if
// several share that rank, without a data-dependent branch.
func bestMerge(merges []uint64) (int, bool) {
	first := uint64(noMerge)
	for i, m := range merges {
		key := m&^math.MaxUint32 | uint64(i)
		_, less := bits.Sub64(key, first, 0)
		first ^= (key ^ first) & -less
	}
	return int(uint32(first)), first>>32 != noMerge>>32
}

type pairItem struct {
	pair     [2]int
	count    float64
	revision int
}
type pairHeap []pairItem

func (h pairHeap) Len() int { return len(h) }
func (h pairHeap) Less(i, j int) bool {
	a, b := h[i], h[j]
	if a.count != b.count {
		return a.count > b.count
	}
	if a.pair[0] != b.pair[0] {
		return a.pair[0] < b.pair[0]
	}
	return a.pair[1] < b.pair[1]
}
func (h pairHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *pairHeap) Push(v any)   { *h = append(*h, v.(pairItem)) }
func (h *pairHeap) Pop() any     { a := *h; v := a[len(a)-1]; *h = a[:len(a)-1]; return v }

// TrainBPE updates only words affected by a merge. Corpus weights, normalization,
// word boundaries, all observed characters and fallback match the Unigram run.
func TrainBPE(counts map[string]float64, vocab, maxPieceRunes int, log io.Writer) (Model, error) {
	m := Model{Version: 1, Algorithm: "bpe", Normalization: Normalization}
	if vocab <= PieceOffset || maxPieceRunes < 1 {
		return m, fmt.Errorf("invalid BPE configuration")
	}
	input, valid := prepareTrainingInput(counts)
	if !valid {
		return m, fmt.Errorf("invalid word")
	}
	alphabet := input.alphabet()
	if len(alphabet)+PieceOffset > vocab {
		return m, fmt.Errorf("vocabulary too small")
	}
	index := map[string]int{}
	for _, s := range alphabet {
		index[s] = len(m.Pieces)
		m.Pieces = append(m.Pieces, Piece{s, 0})
	}
	words := make([][]int, len(input.words))
	freq := make([]float64, len(input.words))
	for i, w := range input.words {
		freq[i] = w.count
		for _, r := range w.text {
			words[i] = append(words[i], index[string(r)])
		}
	}
	totals := map[[2]int]float64{}
	members := map[[2]int]map[int]struct{}{}
	revisions := map[[2]int]int{}
	done := map[[2]int]bool{}
	countPairs := func(out map[[2]int]int, ids []int) {
		clear(out)
		for i := 0; i+1 < len(ids); i++ {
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
	h := &pairHeap{}
	for p, n := range totals {
		heap.Push(h, pairItem{p, n, 0})
	}
	for len(m.Pieces)+PieceOffset < vocab {
		if h.Len() == 0 {
			return m, fmt.Errorf("insufficient merge candidates for vocabulary %d", vocab)
		}
		item := heap.Pop(h).(pairItem)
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
				totals[q] -= float64(nb) * freq[i]
				changed[q] = struct{}{}
				if after[q] == 0 {
					if mset := members[q]; mset != nil {
						delete(mset, i)
						if len(mset) == 0 {
							delete(members, q)
						}
					}
				}
			}
			for q, na := range after {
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
				heap.Push(h, pairItem{q, totals[q], revisions[q]})
			}
		}
		if log != nil && len(m.Merges)%1000 == 0 {
			fmt.Fprintf(log, "merges=%d vocabulary=%d\n", len(m.Merges), len(m.Pieces)+PieceOffset)
		}
	}
	return m, nil
}
