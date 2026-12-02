package tokenizer

import (
	"container/heap"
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

// denseRunes covers Latin, Bengali and general punctuation with a slice lookup.
const denseRunes = 0x2100

func (t *Tokenizer) initBPE() error {
	stage1Count := len(t.model.Merges)
	if t.model.Version == 3 && t.model.Stage1Merges > 0 {
		stage1Count = t.model.Stage1Merges
		t.stage2Ranks = newMergeTable(len(t.model.Merges) - stage1Count)
		t.stage2HasLeft = make([]bool, PieceOffset+len(t.model.Pieces))
	}
	t.mergeRanks = newMergeTable(stage1Count)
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
		table := &t.mergeRanks
		if rank >= stage1Count {
			table = &t.stage2Ranks
			t.stage2HasLeft[PieceOffset+m.Left] = true
		}
		if !table.insert(pairKey(PieceOffset+m.Left, PieceOffset+m.Right), uint64(rank)<<32|uint64(PieceOffset+m.Result)) {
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

func (t *Tokenizer) appendBPEChunk(ids []int, s string) []int {
	return t.appendBPE(ids, s)
}

// appendBPESpaced encodes " " + s without allocating a concatenated string.
func (t *Tokenizer) appendBPESpaced(ids []int, s string) []int {
	start := len(ids)
	if id, ok := t.character(' '); ok {
		ids = append(ids, PieceOffset+id)
	} else {
		ids = append(ids, ByteOffset+32)
	}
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
	return applyBPETable(ids, start, &t.mergeRanks)
}

func (t *Tokenizer) applyStage2BPE(ids []int, start int) []int {
	word := ids[start:]
	if len(word) < 2 {
		return ids
	}
	// Quick scan using stage2HasLeft so sequences with no Stage-2 pairs return immediately.
	hasLeft := t.stage2HasLeft
	anyMerge := false
	for i := 0; i+1 < len(word); i++ {
		if hasLeft[word[i]] && t.stage2Ranks.find(pairKey(word[i], word[i+1])) != noMerge {
			anyMerge = true
			break
		}
	}
	if !anyMerge {
		return ids
	}
	return applyBPETable(ids, start, &t.stage2Ranks)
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
	return applyBPETable(ids, start, &t.mergeRanks)
}

func applyBPETable(ids []int, start int, table *mergeTable) []int {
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
		merges[i] = table.find(pairKey(word[i], word[i+1]))
	}
	for steps := 0; len(word) > 1; steps++ {
		if steps == longBPESteps && len(word) > longBPEThreshold && len(word) <= math.MaxInt32 {
			return appendBPELongTable(ids, start, len(word), table)
		}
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
			merges[p-1] = table.find(pairKey(word[p-1], result))
		}
		if p+1 < n {
			merges[p] = table.find(pairKey(result, word[p+1]))
		}
		if !again {
			continue
		}
		for i := p + 1; i < n; i++ {
			if word[i] != result {
				continue
			}
			merges[i-1] = table.find(pairKey(word[i-1], result))
			if i+1 < n {
				merges[i] = table.find(pairKey(result, word[i+1]))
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

const (
	longBPEThreshold = 256
	longBPESteps     = 16
)

func (t *Tokenizer) appendBPELong(ids []int, start, wordLen int) []int {
	return appendBPELongTable(ids, start, wordLen, &t.mergeRanks)
}

func appendBPELongTable(ids []int, start, wordLen int, table *mergeTable) []int {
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
		// Apply every occurrence of the lowest rank, left to right, before any
		// pair it creates competes; a new pair never repeats the current rank.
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
	return ids[:start+out]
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

// WeightedTokens is a sequence of Stage-1 piece indexes (0-based into Model.Pieces)
// with a training weight, used for Stage-2 cross-word SuperBPE training.
type WeightedTokens struct {
	IDs    []int
	Weight float64
}

// TrainBPEv3 trains a Version 3 BPE model with native leading-space pieces
// under the given pre-tokenizer ("leadspace" or "unicode-v1").
func TrainBPEv3(counts map[string]float64, preTokenizer string, vocab, maxPieceRunes int, log io.Writer) (Model, error) {
	m := Model{Version: 3, Algorithm: "bpe", Normalization: Normalization, PreTokenizer: preTokenizer}
	if !ValidPreTokenizer(preTokenizer) || vocab <= PieceOffset || maxPieceRunes < 1 {
		return m, fmt.Errorf("invalid v3 BPE configuration")
	}
	input, valid := prepareV3TrainingInput(counts)
	if !valid {
		return m, fmt.Errorf("invalid v3 training chunk")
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
	seqs := make([][]int, len(input.words))
	freq := make([]float64, len(input.words))
	for i, w := range input.words {
		freq[i] = w.count
		for _, r := range w.text {
			seqs[i] = append(seqs[i], index[string(r)])
		}
	}
	if err := runBPEMerges(&m, index, seqs, freq, vocab, maxPieceRunes, nil, log); err != nil {
		return m, err
	}
	return m, nil
}

// TrainSuperBPEStage2 extends a Version 3 Stage-1 BPE model with cross-word
// Stage-2 merges up to vocab. When wordOnly is true, merges involving
// punctuation, symbols, or digits are skipped.
func TrainSuperBPEStage2(stage1 Model, weighted []WeightedTokens, vocab, maxPieceRunes int, wordOnly bool, log io.Writer) (Model, error) {
	if stage1.Version != 3 || stage1.Algorithm != "bpe" {
		return Model{}, fmt.Errorf("stage 2 requires a version 3 BPE stage 1 model")
	}
	if vocab <= len(stage1.Pieces)+PieceOffset || maxPieceRunes < 1 {
		return Model{}, fmt.Errorf("invalid stage 2 SuperBPE configuration")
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
	if wordOnly {
		wordOK := make([]bool, len(m.Pieces))
		for i, p := range m.Pieces {
			wordOK[i] = PieceIsWordOnly(p.Text)
		}
		allow = func(a, b int) bool {
			for len(wordOK) <= max(a, b) {
				wordOK = append(wordOK, PieceIsWordOnly(m.Pieces[len(wordOK)].Text))
			}
			return wordOK[a] && wordOK[b]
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
	h := &pairHeap{}
	for p, n := range totals {
		heap.Push(h, pairItem{p, n, 0})
	}
	for len(m.Pieces)+PieceOffset < vocab {
		if h.Len() == 0 {
			return fmt.Errorf("insufficient merge candidates for vocabulary %d (reached %d)", vocab, len(m.Pieces)+PieceOffset)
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
	return nil
}
