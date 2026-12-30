package tokenizer

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"testing"
)

type refMergeRule struct {
	rank   int
	result int
}

func buildRefStage2Map(m Model) map[[2]int]refMergeRule {
	ranks := make(map[[2]int]refMergeRule, len(m.Merges)-m.Stage1Merges)
	for i, merge := range m.Merges[m.Stage1Merges:] {
		ranks[[2]int{PieceOffset + merge.Left, PieceOffset + merge.Right}] = refMergeRule{
			rank:   m.Stage1Merges + i,
			result: PieceOffset + merge.Result,
		}
	}
	return ranks
}

// An independent oracle: it must not share the production code's barrier partitioning.
func refGlobalStage2BPE(ranks map[[2]int]refMergeRule, ids []int) []int {
	cur := append([]int(nil), ids...)
	for len(cur) >= 2 {
		bestRank := -1
		var bestPair [2]int
		var bestRes int
		for i := 0; i+1 < len(cur); i++ {
			pair := [2]int{cur[i], cur[i+1]}
			if rule, ok := ranks[pair]; ok && (bestRank < 0 || rule.rank < bestRank) {
				bestRank = rule.rank
				bestPair = pair
				bestRes = rule.result
			}
		}
		if bestRank < 0 {
			return cur
		}
		out := 0
		for i := 0; i < len(cur); i++ {
			if i+1 < len(cur) && cur[i] == bestPair[0] && cur[i+1] == bestPair[1] {
				cur[out] = bestRes
				i++
			} else {
				cur[out] = cur[i]
			}
			out++
		}
		cur = cur[:out]
	}
	return cur
}

func baseStage1Model(includeCompounds bool) (Model, map[string]int) {
	// Tests use piece indexes: 6-10 are " a" " b" " c" " d" " x"; 11-13 are " a b" " a b c" " b c".
	pieces := []Piece{
		{Text: " "},
		{Text: "a"},
		{Text: "b"},
		{Text: "c"},
		{Text: "d"},
		{Text: "x"},
	}
	merges := []Merge{
		{Left: 0, Right: 1, Result: 6},
		{Left: 0, Right: 2, Result: 7},
		{Left: 0, Right: 3, Result: 8},
		{Left: 0, Right: 4, Result: 9},
		{Left: 0, Right: 5, Result: 10},
	}
	pieces = append(pieces,
		Piece{Text: " a"},
		Piece{Text: " b"},
		Piece{Text: " c"},
		Piece{Text: " d"},
		Piece{Text: " x"},
	)
	if includeCompounds {
		merges = append(merges,
			Merge{Left: 6, Right: 7, Result: 11},
			Merge{Left: 11, Right: 8, Result: 12},
			Merge{Left: 7, Right: 8, Result: 13},
		)
		pieces = append(pieces,
			Piece{Text: " a b"},
			Piece{Text: " a b c"},
			Piece{Text: " b c"},
		)
	}
	index := make(map[string]int, len(pieces))
	for i, p := range pieces {
		index[p.Text] = i
	}
	return Model{
		Version:       3,
		Algorithm:     "bpe",
		Normalization: Normalization,
		PreTokenizer:  PreTokenizerUnicodeV1,
		Stage1Merges:  len(merges),
		Pieces:        pieces,
		Merges:        merges,
	}, index
}

func appendStage2Merge(m *Model, index map[string]int, left, right int) (int, bool) {
	for _, existing := range m.Merges[m.Stage1Merges:] {
		if existing.Left == left && existing.Right == right {
			return -1, false
		}
	}
	text := m.Pieces[left].Text + m.Pieces[right].Text
	res, ok := index[text]
	if !ok {
		res = len(m.Pieces)
		index[text] = res
		m.Pieces = append(m.Pieces, Piece{Text: text})
	}
	m.Merges = append(m.Merges, Merge{Left: left, Right: right, Result: res})
	return res, true
}

func cloneModelAndIndex(m Model, index map[string]int) (Model, map[string]int) {
	cp := m
	cp.Pieces = append([]Piece(nil), m.Pieces...)
	cp.Merges = append([]Merge(nil), m.Merges...)
	idx := make(map[string]int, len(index))
	for k, v := range index {
		idx[k] = v
	}
	return cp, idx
}

func allStreamsOver(alphabet []int, minLen, maxLen int) [][]int {
	total := 0
	pow := 1
	for l := 1; l <= maxLen; l++ {
		pow *= len(alphabet)
		if l >= minLen {
			total += pow
		}
	}
	streams := make([][]int, 0, total)
	buf := make([]int, maxLen)
	var gen func(depth, target int)
	gen = func(depth, target int) {
		if depth == target {
			s := make([]int, target)
			copy(s, buf[:target])
			streams = append(streams, s)
			return
		}
		for _, tok := range alphabet {
			buf[depth] = tok
			gen(depth+1, target)
		}
	}
	for l := minLen; l <= maxLen; l++ {
		gen(0, l)
	}
	return streams
}

func TestVerifyStage2BarriersAllDAGsAndStreams(t *testing.T) {
	baseM, baseIdx := baseStage1Model(false)
	baseCandidates := []int{6, 7, 8}

	streams4Len24 := allStreamsOver([]int{PieceOffset + 6, PieceOffset + 7, PieceOffset + 8, PieceOffset + 10}, 2, 4)
	streams5Len24 := allStreamsOver([]int{PieceOffset + 6, PieceOffset + 7, PieceOffset + 8, PieceOffset + 10, ByteOffset + '!'}, 2, 4)
	streams4Len5 := allStreamsOver([]int{PieceOffset + 6, PieceOffset + 7, PieceOffset + 8, PieceOffset + 10}, 5, 5)

	type dagState struct {
		m     Model
		index map[string]int
		pool  []int
	}

	expandLayer := func(prev []dagState) []dagState {
		var next []dagState
		for _, st := range prev {
			for _, l := range st.pool {
				for _, r := range st.pool {
					m2, idx2 := cloneModelAndIndex(st.m, st.index)
					res, ok := appendStage2Merge(&m2, idx2, l, r)
					if !ok {
						continue
					}
					pool2 := append([]int(nil), st.pool...)
					if !slices.Contains(pool2, res) {
						pool2 = append(pool2, res)
					}
					next = append(next, dagState{m: m2, index: idx2, pool: pool2})
				}
			}
		}
		return next
	}

	root := []dagState{{m: baseM, index: baseIdx, pool: baseCandidates}}
	depth1 := expandLayer(root)
	depth2 := expandLayer(depth1)
	depth3 := expandLayer(depth2)

	verifyDAG := func(t *testing.T, m Model, streams [][]int) {
		t.Helper()
		tok, err := newOwned(m)
		if err != nil {
			t.Fatalf("newOwned failed: %v", err)
		}
		ranks := buildRefStage2Map(m)
		var buf []int
		for _, s := range streams {
			buf = append(buf[:0], s...)
			got := tok.applyStage2BPE(buf, 0)
			want := refGlobalStage2BPE(ranks, s)
			if !slices.Equal(got, want) {
				t.Fatalf("Stage-2 mismatch\nmerges=%+v\nstream=%v\ngot =%v\nwant=%v",
					m.Merges[m.Stage1Merges:], s, got, want)
			}
		}
	}

	t.Run("Depth1And2Exhaustive", func(t *testing.T) {
		for _, st := range depth1 {
			verifyDAG(t, st.m, streams5Len24)
			verifyDAG(t, st.m, streams4Len5)
		}
		for _, st := range depth2 {
			verifyDAG(t, st.m, streams5Len24)
			verifyDAG(t, st.m, streams4Len5)
		}
	})

	t.Run("Depth3Exhaustive", func(t *testing.T) {
		for _, st := range depth3 {
			verifyDAG(t, st.m, streams4Len24)
		}
	})

	t.Run("NonTopologicalMultiPassChains", func(t *testing.T) {
		// Force multiple iterations of initBPE's backward fixed-point loop by
		// placing compound-consuming Stage-2 merges BEFORE compound-producing merges.
		compM, compIdx := baseStage1Model(true)
		streamsComp := allStreamsOver([]int{PieceOffset + 6, PieceOffset + 7, PieceOffset + 8, PieceOffset + 9, PieceOffset + 10}, 2, 4)
		streamsComp5 := allStreamsOver([]int{PieceOffset + 6, PieceOffset + 7, PieceOffset + 8, PieceOffset + 9}, 5, 5)

		outerPairs := [][2]int{{9, 12}, {12, 9}, {10, 12}, {12, 10}}
		midPairs := [][2]int{{11, 8}, {6, 13}}
		innerPairs := [][2]int{{6, 7}, {7, 8}}
		for _, outer := range outerPairs {
			for _, mid := range midPairs {
				for _, inner := range innerPairs {
					m, idx := cloneModelAndIndex(compM, compIdx)
					appendStage2Merge(&m, idx, outer[0], outer[1])
					appendStage2Merge(&m, idx, mid[0], mid[1])
					appendStage2Merge(&m, idx, inner[0], inner[1])
					verifyDAG(t, m, streamsComp)
					verifyDAG(t, m, streamsComp5)
				}
			}
		}
	})
}

func makeAdversarialStage2Models(t *testing.T) []struct {
	name string
	m    Model
} {
	t.Helper()
	var out []struct {
		name string
		m    Model
	}

	// Consumers precede producers, forcing 3 reverse passes for s2StartRight.
	{
		m, idx := baseStage1Model(true)
		appendStage2Merge(&m, idx, 9, 12)
		appendStage2Merge(&m, idx, 11, 8)
		appendStage2Merge(&m, idx, 6, 7)
		appendStage2Merge(&m, idx, 10, 11)
		out = append(out, struct {
			name string
			m    Model
		}{"left_spine_multipass", m})
	}

	// Consumers precede producers, forcing 3 reverse passes for s2EndLeft.
	{
		m, idx := baseStage1Model(true)
		appendStage2Merge(&m, idx, 12, 9)
		appendStage2Merge(&m, idx, 6, 13)
		appendStage2Merge(&m, idx, 7, 8)
		out = append(out, struct {
			name string
			m    Model
		}{"right_spine_multipass", m})
	}

	{
		m, idx := baseStage1Model(false)
		rAB, _ := appendStage2Merge(&m, idx, 6, 7)
		rBC, _ := appendStage2Merge(&m, idx, 7, 8)
		appendStage2Merge(&m, idx, 6, rBC)
		appendStage2Merge(&m, idx, rAB, 8)
		rCD, _ := appendStage2Merge(&m, idx, 8, 9)
		appendStage2Merge(&m, idx, rAB, rCD)
		out = append(out, struct {
			name string
			m    Model
		}{"diamond_competing", m})
	}

	{
		m, idx := baseStage1Model(false)
		aa, _ := appendStage2Merge(&m, idx, 6, 6)
		appendStage2Merge(&m, idx, aa, 6)
		appendStage2Merge(&m, idx, aa, aa)
		appendStage2Merge(&m, idx, 7, 6)
		out = append(out, struct {
			name string
			m    Model
		}{"self_merge_chain", m})
	}

	return out
}

func TestVerifyStage2BarriersStreamingChunksAndEarlyStop(t *testing.T) {
	models := makeAdversarialStage2Models(t)
	streams15 := allStreamsOver([]int{PieceOffset + 6, PieceOffset + 7, PieceOffset + 8, PieceOffset + 9, PieceOffset + 10}, 1, 5)
	streams6 := allStreamsOver([]int{PieceOffset + 6, PieceOffset + 7, PieceOffset + 8, PieceOffset + 10}, 6, 6)
	prefix := []int{999, 888}

	runStreamed := func(tok *Tokenizer, stream []int, mask int, limit int) []int {
		ids := append([]int(nil), prefix...)
		first := len(prefix)
		pending := first
		stopped := false
		start := 0
		for i := 0; i < len(stream); i++ {
			isEnd := i == len(stream)-1 || (mask&(1<<i)) != 0
			if !isEnd {
				continue
			}
			oldLen := len(ids)
			ids = append(ids, stream[start:i+1]...)
			ids, pending = tok.advanceStage2(ids, pending, oldLen)
			start = i + 1
			if limit > 0 && pending-first >= limit {
				ids = ids[:first+limit]
				stopped = true
				break
			}
		}
		if !stopped {
			ids = tok.finishStage2(ids, pending)
			if limit > 0 && len(ids)-first > limit {
				ids = ids[:first+limit]
			}
		}
		return ids
	}

	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			tok, err := newOwned(tc.m)
			if err != nil {
				t.Fatal(err)
			}
			ranks := buildRefStage2Map(tc.m)

			for _, stream := range streams15 {
				want := refGlobalStage2BPE(ranks, stream)
				numSplits := 1 << (len(stream) - 1)
				for mask := range numSplits {
					gotFull := runStreamed(tok, stream, mask, 0)
					if !slices.Equal(gotFull[:len(prefix)], prefix) || !slices.Equal(gotFull[len(prefix):], want) {
						t.Fatalf("stream=%v mask=%b full mismatch:\ngot =%v\nwant=%v+%v",
							stream, mask, gotFull, prefix, want)
					}
					for lim := 1; lim <= len(want)+1; lim++ {
						wantLim := want
						if len(wantLim) > lim {
							wantLim = wantLim[:lim]
						}
						gotLim := runStreamed(tok, stream, mask, lim)
						if !slices.Equal(gotLim[:len(prefix)], prefix) || !slices.Equal(gotLim[len(prefix):], wantLim) {
							t.Fatalf("stream=%v mask=%b limit=%d mismatch:\ngot =%v\nwant=%v+%v",
								stream, mask, lim, gotLim, prefix, wantLim)
						}
					}
				}
			}

			for _, stream := range streams6 {
				want := refGlobalStage2BPE(ranks, stream)
				for _, mask := range []int{0x1f, 0x0a, 0x04} {
					gotFull := runStreamed(tok, stream, mask, 0)
					if !slices.Equal(gotFull[len(prefix):], want) {
						t.Fatalf("len6 stream=%v mask=%b mismatch: got=%v want=%v", stream, mask, gotFull[len(prefix):], want)
					}
					for lim := 1; lim <= len(want)+1; lim++ {
						wantLim := want
						if len(wantLim) > lim {
							wantLim = wantLim[:lim]
						}
						gotLim := runStreamed(tok, stream, mask, lim)
						if !slices.Equal(gotLim[len(prefix):], wantLim) {
							t.Fatalf("len6 stream=%v mask=%b limit=%d mismatch: got=%v want=%v", stream, mask, lim, gotLim[len(prefix):], wantLim)
						}
					}
				}
			}
		})
	}
}

func TestVerifyStage2BarriersEndToEndV3Paths(t *testing.T) {
	baseModels := makeAdversarialStage2Models(t)
	words := []string{"a", "b", "c", "d", "x", "aa", "a!", "!a"}

	var texts []string
	var buildTexts func(depth, target int, cur string)
	buildTexts = func(depth, target int, cur string) {
		if depth == target {
			texts = append(texts, cur)
			return
		}
		for _, w := range words {
			next := w
			if cur != "" {
				next = cur + " " + w
			}
			buildTexts(depth+1, target, next)
		}
	}
	for l := 1; l <= 3; l++ {
		buildTexts(0, l, "")
	}
	coreWords := []string{"a", "b", "c", "d", "aa", "!a"}
	var buildCore4 func(depth int, cur string)
	buildCore4 = func(depth int, cur string) {
		if depth == 4 {
			texts = append(texts, cur)
			return
		}
		for _, w := range coreWords {
			next := w
			if cur != "" {
				next = cur + " " + w
			}
			buildCore4(depth+1, next)
		}
	}
	buildCore4(0, "")

	refV3GlobalEncode := func(tok *Tokenizer, m Model, text string) []int {
		norm := Normalize(text)
		if len(norm) == 0 {
			return nil
		}
		var stage1 []int
		PreTokenize(tok.model.PreTokenizer, norm, func(hasSpace bool, chunk string) {
			if hasSpace {
				stage1 = tok.appendBPESpaced(stage1, chunk)
			} else {
				stage1 = tok.appendBPE(stage1, chunk)
			}
		})
		return refGlobalStage2BPE(buildRefStage2Map(m), stage1)
	}

	for _, mode := range []string{PreTokenizerUnicodeV1, PreTokenizerLeadSpace} {
		for _, base := range baseModels {
			t.Run(fmt.Sprintf("%s/%s", mode, base.name), func(t *testing.T) {
				m := base.m
				m.PreTokenizer = mode
				// Cached " aa" covers multi-ID cache hits, beside single-ID hits and misses ("!").
				m.CacheWords = []string{" aa", "aa"}
				raw, err := json.Marshal(m)
				if err != nil {
					t.Fatal(err)
				}
				tok, _, _, err := loadJSON(raw)
				if err != nil {
					t.Fatal(err)
				}

				for _, text := range texts {
					want := refV3GlobalEncode(tok, m, text)
					got := tok.Encode(text)
					if !slices.Equal(got, want) {
						t.Fatalf("Encode(%q) mismatch:\ngot =%v\nwant=%v", text, got, want)
					}
					for _, variant := range []string{text, text + " ", text + "  x", text + "\tx", text + "\nx", text + "\rx", text + " e\u0301"} {
						wantVar := refV3GlobalEncode(tok, m, variant)
						if gotVar := tok.Encode(variant); !slices.Equal(gotVar, wantVar) {
							t.Fatalf("Encode(%q) mismatch:\ngot =%v\nwant=%v", variant, gotVar, wantVar)
						}
						for lim := 1; lim <= len(wantVar)+1; lim++ {
							wantLim := wantVar
							if len(wantLim) > lim {
								wantLim = wantLim[:lim]
							}
							gotLim := tok.AppendEncodeLimit(nil, variant, lim)
							if !slices.Equal(gotLim, wantLim) {
								t.Fatalf("AppendEncodeLimit(%q, %d) mismatch:\ngot =%v\nwant=%v",
									variant, lim, gotLim, wantLim)
							}
						}
					}
				}
			})
		}
	}
}

func TestVerifyStage2Barriers64BitMergeTable(t *testing.T) {
	models := makeAdversarialStage2Models(t)
	streams := allStreamsOver([]int{PieceOffset + 6, PieceOffset + 7, PieceOffset + 8, PieceOffset + 9, PieceOffset + 10}, 2, 5)

	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			tok, err := newOwned(tc.m)
			if err != nil {
				t.Fatal(err)
			}
			// A vocabulary size above 65536 forces 64-bit slots.
			s2 := tc.m.Merges[tc.m.Stage1Merges:]
			tok.stage2Ranks = newMergeTable(len(s2), 70000, 70000)
			if len(tok.stage2Ranks.slots32) != 0 {
				t.Fatal("expected 64-bit mergeTable")
			}
			for i, m := range s2 {
				rank := tc.m.Stage1Merges + i
				key := pairKey(PieceOffset+m.Left, PieceOffset+m.Right)
				val := uint64(rank)<<32 | uint64(PieceOffset+m.Result)
				if !tok.stage2Ranks.insert(key, val) {
					t.Fatal("64-bit insert failed")
				}
			}
			ranks := buildRefStage2Map(tc.m)
			var buf []int
			for _, s := range streams {
				buf = append(buf[:0], s...)
				got := tok.applyStage2BPE(buf, 0)
				want := refGlobalStage2BPE(ranks, s)
				if !slices.Equal(got, want) {
					t.Fatalf("64-bit Stage-2 mismatch on %v:\ngot =%v\nwant=%v", s, got, want)
				}
			}
		})
	}
}

func TestVerifyStage2PairwiseBarrierExhaustive(t *testing.T) {
	models := makeAdversarialStage2Models(t)
	streams := allStreamsOver([]int{PieceOffset + 6, PieceOffset + 7, PieceOffset + 8, PieceOffset + 9, PieceOffset + 10}, 2, 5)
	alphabet := []int{PieceOffset + 6, PieceOffset + 7, PieceOffset + 8, PieceOffset + 9, PieceOffset + 10}

	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			tok, err := newOwned(tc.m)
			if err != nil {
				t.Fatal(err)
			}
			tok.s2BarrierOnce.Do(tok.buildStage2Barrier)
			g := tok.s2Barrier
			sc := &s2Scratch{rStamp: make([]uint32, g.nodes), lStamp: make([]uint32, g.nodes)}
			ranks := buildRefStage2Map(tc.m)

			var buf []int
			for _, s := range streams {
				buf = append(buf[:0], s...)
				got, pending, cut := tok.splitStage2Island(buf, 0)
				if cut && (pending < 0 || pending > len(got)) {
					t.Fatalf("invalid pending=%d len=%d on %v", pending, len(got), s)
				}
				got = tok.finishStage2(got, pending)
				want := refGlobalStage2BPE(ranks, s)
				if !slices.Equal(got, want) {
					t.Fatalf("splitStage2Island mismatch on %v (cut=%v pending=%d):\ngot =%v\nwant=%v", s, cut, pending, got, want)
				}
			}

			// Verify every pair where !canCross(a, b) never merges across arbitrary 1..2 token contexts.
			for _, a := range alphabet {
				for _, b := range alphabet {
					if g.canCross(a, b, sc) {
						continue
					}
					for _, l0 := range alphabet {
						left := []int{l0, a}
						leftOut := refGlobalStage2BPE(ranks, left)
						for _, r0 := range alphabet {
							right := []int{b, r0}
							rightOut := refGlobalStage2BPE(ranks, right)
							want := append(append([]int(nil), leftOut...), rightOut...)
							got := refGlobalStage2BPE(ranks, append(append([]int(nil), left...), right...))
							if !slices.Equal(got, want) {
								t.Fatalf("false barrier (%d, %d) under context (%v | %v): got=%v want=%v", a, b, left, right, got, want)
							}
						}
					}
				}
			}
		})
	}
}

func TestVerifyStage2PairwiseBarrierTransitiveGuards(t *testing.T) {
	// Left-context 2-hop merge: (w, a) -> wa, (wa, b) -> wab, with NO direct (a, b) merge.
	{
		m, idx := baseStage1Model(false)
		wa, _ := appendStage2Merge(&m, idx, 9, 6) // " d" + " a" -> " d a"
		appendStage2Merge(&m, idx, wa, 7)         // " d a" + " b" -> " d a b"
		tok, err := newOwned(m)
		if err != nil {
			t.Fatal(err)
		}
		tok.s2BarrierOnce.Do(tok.buildStage2Barrier)
		g := tok.s2Barrier
		sc := &s2Scratch{rStamp: make([]uint32, g.nodes), lStamp: make([]uint32, g.nodes)}
		if !g.canCross(PieceOffset+6, PieceOffset+7, sc) {
			t.Fatal("left-context transitive merge (d+a)->da, (da+b)->dab must return canCross(a,b)=true")
		}
	}

	// Right-context 2-hop merge: (b, c) -> bc, (a, bc) -> abc, with NO direct (a, b) merge.
	{
		m, idx := baseStage1Model(false)
		bc, _ := appendStage2Merge(&m, idx, 7, 8) // " b" + " c" -> " b c"
		appendStage2Merge(&m, idx, 6, bc)         // " a" + " b c" -> " a b c"
		tok, err := newOwned(m)
		if err != nil {
			t.Fatal(err)
		}
		tok.s2BarrierOnce.Do(tok.buildStage2Barrier)
		g := tok.s2Barrier
		sc := &s2Scratch{rStamp: make([]uint32, g.nodes), lStamp: make([]uint32, g.nodes)}
		if !g.canCross(PieceOffset+6, PieceOffset+7, sc) {
			t.Fatal("right-context transitive merge (b+c)->bc, (a+bc)->abc must return canCross(a,b)=true")
		}
	}

	// Non-crossing pair where both s2EndLeft(a) and s2StartRight(a) are set.
	{
		m, idx := baseStage1Model(false)
		appendStage2Merge(&m, idx, 6, 7) // " a" + " b" -> " a b" (sets EndLeft(a))
		appendStage2Merge(&m, idx, 8, 6) // " c" + " a" -> " c a" (sets StartRight(a))
		for _, mode := range []string{PreTokenizerUnicodeV1, PreTokenizerLeadSpace} {
			m2 := m
			m2.PreTokenizer = mode
			tok, err := newOwned(m2)
			if err != nil {
				t.Fatal(err)
			}
			text := strings.TrimRight(strings.Repeat("a ", 300), " ")
			want := tok.Encode(text)
			for _, lim := range []int{1, 2, 16, 128} {
				got := tok.AppendEncodeLimit(nil, text, lim)
				if !slices.Equal(got, want[:lim]) {
					t.Fatalf("%s limit=%d mismatch: got=%v want=%v", mode, lim, got, want[:lim])
				}
			}
			// Exercise appendV3From fallback via leading non-NFC mark.
			fbText := "e\u0301 " + text
			wantFB := tok.Encode(fbText)
			gotFB := tok.AppendEncodeLimit(nil, fbText, 128)
			if !slices.Equal(gotFB, wantFB[:128]) {
				t.Fatalf("%s appendV3From mismatch: got=%v want=%v", mode, gotFB, wantFB[:128])
			}
			// Verify barrier actually splits " a a ...".
			tok.s2BarrierOnce.Do(tok.buildStage2Barrier)
			g := tok.s2Barrier
			sc := &s2Scratch{rStamp: make([]uint32, g.nodes), lStamp: make([]uint32, g.nodes)}
			if g.canCross(PieceOffset+6, PieceOffset+6, sc) {
				t.Fatalf("%s expected canCross(a, a)=false", mode)
			}
		}
	}
}

func TestVerifyStage2LimitBarrierBundledModels(t *testing.T) {
	for _, path := range []string{
		"../src/banglatok/pretrained/bn-bpe-58k.bntok",
		"../src/banglatok/pretrained/bn-bpe-28k.bntok",
	} {
		t.Run(path, func(t *testing.T) {
			tok, err := Load(path)
			if err != nil {
				t.Fatal(err)
			}
			units := []string{
				"করে ", "এবং ", "the ", "a ", "হয় ", "হয় ",
				"করে এবং ", "the a ", "করে না ", "না ", "বাংলা ",
			}
			var texts []string
			for _, u := range units {
				texts = append(texts, strings.TrimRight(strings.Repeat(u, 400), " "))
			}
			// Merging prefix followed by non-merging tail.
			texts = append(texts, strings.Repeat("না ", 160)+strings.Repeat("করে ", 400))
			// Non-NFC prefix forcing appendV3From.
			texts = append(texts, "e\u0301 "+strings.Repeat("করে ", 400))
			// Random mix of active words (fixed seed).
			rng := rand.New(rand.NewPCG(10, 2026))
			words := []string{"করে", "এবং", "the", "a", "হয়", "না", "বাংলা", "এর", "জন্য", "ও"}
			var b strings.Builder
			for range 600 {
				b.WriteString(words[rng.IntN(len(words))])
				b.WriteByte(' ')
			}
			texts = append(texts, strings.TrimRight(b.String(), " "))

			for i, text := range texts {
				want := tok.Encode(text)
				for _, lim := range []int{1, 2, 16, 126, 128, 512} {
					if lim > len(want) {
						continue
					}
					got := tok.AppendEncodeLimit(nil, text, lim)
					if !slices.Equal(got, want[:lim]) {
						t.Fatalf("text[%d] limit=%d mismatch (len got=%d want=%d)", i, lim, len(got), lim)
					}
				}
			}

			// Concurrent barrier init + scratch pool reuse sanity check.
			tok2, err := Load(path)
			if err != nil {
				t.Fatal(err)
			}
			rep := strings.Repeat("করে ", 400)
			want := tok2.Encode(rep)[:128]
			var wg sync.WaitGroup
			for range 8 {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for range 10 {
						got := tok2.AppendEncodeLimit(nil, rep, 128)
						if !slices.Equal(got, want) {
							t.Errorf("concurrent mismatch: got=%v want=%v", got, want)
						}
					}
				}()
			}
			wg.Wait()
		})
	}
}
