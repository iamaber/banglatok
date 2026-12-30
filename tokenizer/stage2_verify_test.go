package tokenizer

import (
	"encoding/json"
	"fmt"
	"slices"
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
					for _, variant := range []string{text, text + " ", text + "  x", text + "\tx", text + "\nx", text + "\rx", text + " e\u0301", "\u00a0" + text, text + "\u00a0 " + text} {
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

func TestVerifyStage2BarriersIncrementalNormalizeLoop(t *testing.T) {
	// Direct resumeV3 contract: spaced failures keep an open island; unspaced failures roll back
	// to the last run that started with no open island.
	if ids, pending, resume, done := resumeV3([]int{99, 10, 11, 12}, 2, 7, true, v3Run{start: 3, ids: 2}); done || resume != 7 || pending != 2 || !slices.Equal(ids, []int{99, 10, 11, 12}) {
		t.Fatalf("resumeV3 spaced mismatch: ids=%v pending=%d resume=%d done=%v", ids, pending, resume, done)
	}
	if ids, pending, resume, done := resumeV3([]int{99, 10, 11, 12}, 2, 7, false, v3Run{start: 3, ids: 2}); done || resume != 3 || pending != 2 || !slices.Equal(ids, []int{99, 10}) {
		t.Fatalf("resumeV3 rollback mismatch: ids=%v pending=%d resume=%d done=%v", ids, pending, resume, done)
	}

	baseModels := makeAdversarialStage2Models(t)
	prefix := []int{999, 888}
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

	// Sequences exercise: leaving fast path with an open island (both spaced and unspaced via
	// resumeV3 rollback), staying on slow path across consecutive normalized runs, re-entering fast
	// path after an island closes, leaving again, ending on the slow path with an open island, and
	// advancing > minFastBytes between failures so window resets.
	cases := []string{
		// Leave with open island (spaced), end on slow path.
		"a  b",
		"a  b  c",
		"a  b  c  d",
		"a é b",
		"a	b c",
		"a	 b c",
		// Leave with open island (unspaced -> resumeV3 rollback across open island).
		"a bé",
		"a bé c",
		"a b cé d",
		"a b!bé c",
		"aa bé c",
		"a b c",
		"a b cé d",
		// Leave, close island, re-enter fast path, leave again.
		"a  b d c  b",
		"a  b x c  b x a  b",
		"a bé x c  b x",
		"a  b x d d d d d d d d d  a bé c",
		// Dense bad runs alternating with open-island boundaries.
		"é a b é c d é",
		"a b é é c d",
		" a  b  c  d ",
		"a b ",
		"a b  c d",
		"a b   c d",
		// Multi-byte combining mark / NFC trigger right after island tokens.
		"a ́ b c",
		"á b c",
		"a b́ c",
		"a b ć",
		"a b ć d",
		"a b!á c d",
		"x a b!á c d x  a b c",
	}

	// Exhaustive 3-token combinations with an injected mid-run or spaced break at every boundary.
	atoms := []string{"a", "b", "c", "d", "aa", "x"}
	breaks := []string{" ", "  ", " ", "	", " é ", "é "}
	for _, a0 := range atoms[:4] {
		for _, a1 := range atoms[:4] {
			for _, a2 := range atoms[:4] {
				for _, br := range breaks {
					cases = append(cases, a0+br+a1+" "+a2)
					cases = append(cases, a0+" "+a1+br+a2)
				}
			}
		}
	}

	for _, mode := range []string{PreTokenizerUnicodeV1, PreTokenizerLeadSpace} {
		for _, base := range baseModels {
			t.Run(fmt.Sprintf("%s/%s", mode, base.name), func(t *testing.T) {
				m := base.m
				m.PreTokenizer = mode
				m.CacheWords = []string{" aa", "aa", " a", " b", " c", " d", "a", "b", "c", "d"}
				raw, err := json.Marshal(m)
				if err != nil {
					t.Fatal(err)
				}
				tok, _, _, err := loadJSON(raw)
				if err != nil {
					t.Fatal(err)
				}
				for _, text := range cases {
					want := refV3GlobalEncode(tok, m, text)
					got := tok.AppendEncodeLimit(append([]int(nil), prefix...), text, 0)
					if !slices.Equal(got[:len(prefix)], prefix) || !slices.Equal(got[len(prefix):], want) {
						t.Fatalf("full mismatch %+q:\ngot =%v\nwant=%v+%v", text, got, prefix, want)
					}
					for lim := 1; lim <= len(want)+1; lim++ {
						wantLim := want
						if len(wantLim) > lim {
							wantLim = wantLim[:lim]
						}
						gotLim := tok.AppendEncodeLimit(append([]int(nil), prefix...), text, lim)
						if !slices.Equal(gotLim[:len(prefix)], prefix) || !slices.Equal(gotLim[len(prefix):], wantLim) {
							t.Fatalf("limit=%d mismatch %+q:\ngot =%v\nwant=%v+%v", lim, text, gotLim, prefix, wantLim)
						}
					}
				}
			})
		}
	}
}
