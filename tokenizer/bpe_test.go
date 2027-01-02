package tokenizer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"sort"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestBPERankAndFallback(t *testing.T) {
	m := Model{Version: 1, Algorithm: "bpe", Normalization: Normalization, Pieces: []Piece{{"a", 0}, {"b", 0}, {"c", 0}, {"bc", 0}, {"ab", 0}}, Merges: []Merge{{1, 2, 3}, {0, 1, 4}}}
	tok, err := New(m)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.Encode("abc"); !reflect.DeepEqual(got, []int{PieceOffset, PieceOffset + 3}) {
		t.Fatal(got)
	}
	for _, s := range []string{"আমি 🦊 abc", "<unk> ▁", "ক্\u200dষ", "e\u0301"} {
		got, err := tok.Decode(tok.Encode(s))
		if err != nil || got != Normalize(s) {
			t.Fatal(got, err)
		}
	}
}

func TestRejectUnreachableBPEPiece(t *testing.T) {
	m := Model{Version: 1, Algorithm: "bpe", Normalization: Normalization, Pieces: []Piece{{"a", 0}, {"b", 0}, {"ab", 0}, {"unreachable", 0}}, Merges: []Merge{{0, 1, 2}}}
	if _, err := New(m); err == nil {
		t.Fatal("accepted unreachable vocabulary")
	}
}

func BenchmarkBPERepeatedWord(b *testing.B) {
	tok, err := New(Model{Version: 1, Algorithm: "bpe", Normalization: Normalization, Pieces: []Piece{{"a", 0}, {"aa", 0}, {"aaaa", 0}}, Merges: []Merge{{0, 0, 1}, {1, 1, 2}}})
	if err != nil {
		b.Fatal(err)
	}
	for _, n := range []int{1000, 10000, 100000} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			s := strings.Repeat("a", n)
			b.SetBytes(int64(n))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				tok.Encode(s)
			}
		})
	}
}

func TestBPETrainDeterministic(t *testing.T) {
	counts := map[string]float64{"low": 5, "lower": 2, "newest": 6, "widest": 3}
	a, err := TrainBPE(counts, 280, 12, nil)
	if err != nil {
		t.Fatal(err)
	}
	b, err := TrainBPE(counts, 280, 12, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) {
		t.Fatal("BPE training not deterministic")
	}
	tok, err := New(a)
	if err != nil {
		t.Fatal(err)
	}
	if tok.VocabSize() != 280 {
		t.Fatal("wrong vocabulary")
	}
	for s := range counts {
		got, err := tok.Decode(tok.Encode(s))
		if err != nil || got != s {
			t.Fatal(got, err)
		}
	}
}

func TestBPEEncodesTrainingWordsAsTrained(t *testing.T) {
	m, err := TrainBPE(map[string]float64{"abab": 5, "abc": 1}, PieceOffset+3+2, 12, nil)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := New(m)
	if err != nil {
		t.Fatal(err)
	}
	pieces, _ := tok.Vocabulary()
	for word, want := range map[string][]string{"abab": {"abab"}, "abc": {"ab", "c"}} {
		var got []string
		for _, id := range tok.Encode(word) {
			got = append(got, pieces[id-PieceOffset])
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%q: %v, want %v", word, got, want)
		}
	}
}

func referenceRunBPEMerges(m *Model, index map[string]int, words [][]int, freq []float64, vocab, maxPieceRunes int, allow func(a, b int) bool) error {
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
	}
	return nil
}

func cloneModelAndWords(base Model, words [][]int) (Model, map[string]int, [][]int) {
	m := base
	m.Pieces = append([]Piece(nil), base.Pieces...)
	m.Merges = append([]Merge(nil), base.Merges...)
	index := make(map[string]int, len(m.Pieces))
	for i, p := range m.Pieces {
		index[p.Text] = i
	}
	cp := make([][]int, len(words))
	for i, w := range words {
		cp[i] = append([]int(nil), w...)
	}
	return m, index, cp
}

func assertRunBPEMergesEqual(t *testing.T, name string, base Model, words [][]int, freq []float64, vocab, maxPieceRunes int, allow func(a, b int) bool) {
	t.Helper()
	wantM, wantIdx, wantWords := cloneModelAndWords(base, words)
	gotM, gotIdx, gotWords := cloneModelAndWords(base, words)
	wantErr := referenceRunBPEMerges(&wantM, wantIdx, wantWords, freq, vocab, maxPieceRunes, allow)
	gotErr := runBPEMerges(&gotM, gotIdx, gotWords, freq, vocab, maxPieceRunes, allow, nil)
	if (wantErr == nil) != (gotErr == nil) {
		t.Fatalf("%s: err mismatch: got=%v want=%v", name, gotErr, wantErr)
	}
	if wantErr != nil && gotErr.Error() != wantErr.Error() {
		t.Fatalf("%s: err text mismatch: got=%q want=%q", name, gotErr.Error(), wantErr.Error())
	}
	wantJSON, err := json.Marshal(wantM)
	if err != nil {
		t.Fatal(err)
	}
	gotJSON, err := json.Marshal(gotM)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(gotJSON, wantJSON) {
		for i := 0; i < min(len(wantM.Merges), len(gotM.Merges)); i++ {
			if wantM.Merges[i] != gotM.Merges[i] {
				t.Fatalf("%s: first merge diff at %d: got=%v want=%v (len got=%d want=%d)",
					name, i, gotM.Merges[i], wantM.Merges[i], len(gotM.Merges), len(wantM.Merges))
			}
		}
		t.Fatalf("%s: model JSON mismatch (merges=%d vs %d, pieces=%d vs %d)",
			name, len(gotM.Merges), len(wantM.Merges), len(gotM.Pieces), len(wantM.Pieces))
	}
}

func TestRunBPEMergesMatchesReference(t *testing.T) {
	alphabet := []Piece{
		{"a", 0}, {"b", 0}, {"c", 0}, {"d", 0}, {"e", 0}, {"f", 0},
	}
	base := Model{Version: 3, Algorithm: "bpe", Normalization: Normalization, Pieces: alphabet}

	cases := []struct {
		name          string
		version       int
		words         [][]int
		freq          []float64
		addVocab      int
		maxPieceRunes int
		allow         func(a, b int) bool
		pieces        []Piece
	}{
		{
			name:          "overlapping_runs",
			version:       1,
			words:         [][]int{{0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0, 0}, {3, 0, 0, 0, 0, 4}, {0, 1, 0, 1}, {0, 1, 0, 1, 0}, {0, 1, 2, 0, 1, 2}},
			freq:          []float64{3, 2, 1, 4, 3, 2, 1},
			addVocab:      12,
			maxPieceRunes: 16,
		},
		{
			name:          "tie_heavy_exact_order",
			version:       3,
			words:         [][]int{{2, 3}, {1, 2}, {0, 1}, {3, 4}, {0, 2}, {1, 3}, {0, 1, 2, 3, 4}},
			freq:          []float64{5, 5, 5, 5, 5, 5, 1},
			addVocab:      10,
			maxPieceRunes: 12,
		},
		{
			name:          "empty_single_and_zero_weight",
			version:       3,
			words:         [][]int{{}, {0}, {0, 1, 0, 1}, {1, 2, 3}, {2, 3, 4}},
			freq:          []float64{10, 10, 0, 2, 2},
			addVocab:      5,
			maxPieceRunes: 12,
		},
		{
			name:          "dropped_char_minus_one",
			version:       3,
			words:         [][]int{{0, -1, 1, 2}, {-1, 0, 1, -1, 0, 1}, {0, 1, 2, 1, 2, -1}},
			freq:          []float64{3, 2, 4},
			addVocab:      6,
			maxPieceRunes: 12,
			allow:         func(a, b int) bool { return a >= 0 && b >= 0 },
		},
		{
			name:          "max_piece_runes_rejection",
			version:       3,
			words:         [][]int{{0, 0, 0, 0, 0, 0}, {1, 2, 1, 2, 3, 4}},
			freq:          []float64{20, 3},
			addVocab:      6,
			maxPieceRunes: 3,
		},
		{
			name:          "existing_piece_reuse",
			version:       3,
			pieces:        []Piece{{"a", 0}, {"b", 0}, {"c", 0}, {"ab", 0}, {"bc", 0}, {"abc", 0}},
			words:         [][]int{{3, 2, 3, 2}, {0, 4, 0, 4}, {5, 0, 5, 0}, {0, 1, 2, 5}},
			freq:          []float64{4, 4, 2, 3},
			addVocab:      5,
			maxPieceRunes: 12,
		},
		{
			name:          "fractional_rounding_tie_0_8",
			version:       3,
			words:         [][]int{{0, 1, 0, 1, 0, 1}, {1, 0, 1, 0, 1}, {0, 1, 2, 0, 1, 2}, {2, 1, 0, 2, 1, 0}},
			freq:          []float64{0.8, 0.8, 1.0 / 7.0, 0.1},
			addVocab:      10,
			maxPieceRunes: 16,
		},
		{
			name:          "insufficient_v1",
			version:       1,
			words:         [][]int{{0, 1}, {2, 3}},
			freq:          []float64{1, 1},
			addVocab:      10,
			maxPieceRunes: 12,
		},
		{
			name:          "insufficient_v3",
			version:       3,
			words:         [][]int{{0, 1}, {2, 3}},
			freq:          []float64{1, 1},
			addVocab:      10,
			maxPieceRunes: 12,
		},
		{
			name:          "large_integer_weight_fallback",
			version:       3,
			words:         [][]int{{0, 1, 0, 1, 2}, {1, 2, 1, 2, 0}},
			freq:          []float64{1 << 42, 1 << 42},
			addVocab:      6,
			maxPieceRunes: 12,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := base
			m.Version = tc.version
			if tc.pieces != nil {
				m.Pieces = tc.pieces
			}
			assertRunBPEMergesEqual(t, tc.name, m, tc.words, tc.freq, PieceOffset+len(m.Pieces)+tc.addVocab, tc.maxPieceRunes, tc.allow)
		})
	}

	t.Run("random_int_and_frac_fuzz", func(t *testing.T) {
		rng := rand.New(rand.NewSource(20261230))
		syms := make([]Piece, 10)
		for i := range syms {
			syms[i] = Piece{Text: string(rune('a' + i))}
		}
		m := Model{Version: 3, Algorithm: "bpe", Normalization: Normalization, Pieces: syms}
		fracWeights := []float64{0.8, 1.0 / 7.0, 1.0 / 3.0, 0.1, 0.2, 0.3, 1e6 / 777.0 / 13.0}
		for trial := range 20 {
			useFrac := trial%2 == 1
			useAllow := trial%4 == 2
			nSeqs := 15 + rng.Intn(40)
			words := make([][]int, nSeqs)
			freq := make([]float64, nSeqs)
			for i := range words {
				l := rng.Intn(32)
				ids := make([]int, l)
				for j := range ids {
					if useAllow && rng.Intn(10) == 0 {
						ids[j] = -1
					} else {
						ids[j] = rng.Intn(6) // dense overlaps & ties
					}
				}
				words[i] = ids
				if useFrac {
					freq[i] = fracWeights[rng.Intn(len(fracWeights))]
				} else {
					freq[i] = float64(1 + rng.Intn(4))
				}
			}
			var allow func(a, b int) bool
			if useAllow {
				allow = func(a, b int) bool { return a >= 0 && b >= 0 }
			}
			assertRunBPEMergesEqual(t, fmt.Sprintf("trial_%d", trial), m, words, freq, PieceOffset+len(syms)+25, 8, allow)
		}
	})

	t.Run("stage2_modes_fractional", func(t *testing.T) {
		counts := map[string]float64{
			"আমি": 12.5, " বাংলা": 18.2, " করে": 11.7, " এবং": 9.3, "।": 14.1,
			" the": 16.4, " cat": 7.8, " sat": 5.9, ".": 10.2, " 123": 6.6,
		}
		s1, err := TrainBPEv3Config(counts, BPEConfig{
			PreTokenizer:  PreTokenizerUnicodeV1,
			VocabSize:     PieceOffset + 45,
			MaxPieceRunes: 12,
		})
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewSource(99))
		seqs := make([][]int, 60)
		freq := make([]float64, 60)
		for i := range seqs {
			l := 12 + rng.Intn(20)
			ids := make([]int, l)
			for j := range ids {
				ids[j] = rng.Intn(len(s1.Pieces))
			}
			seqs[i] = ids
			freq[i] = 0.4 * 1e6 / 60.0 / float64(l)
		}
		for _, mode := range []Stage2Mode{Stage2Unrestricted, Stage2WordOnly, Stage2WordPunct} {
			weighted := make([]WeightedTokens, len(seqs))
			for i := range seqs {
				weighted[i] = WeightedTokens{IDs: seqs[i], Weight: freq[i]}
			}
			got, errG := TrainSuperBPEStage2Mode(s1, weighted, PieceOffset+len(s1.Pieces)+20, 24, mode, nil)
			wantM, wantIdx, wantWords := cloneModelAndWords(s1, seqs)
			wantM.Stage1Merges = len(s1.Merges)
			var allow func(a, b int) bool
			if mode == Stage2WordOnly {
				wordOK := make([]bool, len(wantM.Pieces))
				for i, p := range wantM.Pieces {
					wordOK[i] = PieceIsStrictWordOnly(p.Text)
				}
				allow = func(a, b int) bool {
					for len(wordOK) <= max(a, b) {
						wordOK = append(wordOK, PieceIsStrictWordOnly(wantM.Pieces[len(wordOK)].Text))
					}
					return wordOK[a] && wordOK[b]
				}
			} else if mode == Stage2WordPunct {
				leftOK := make([]bool, len(wantM.Pieces))
				rightOK := make([]bool, len(wantM.Pieces))
				for i, p := range wantM.Pieces {
					leftOK[i] = PieceIsStrictWordOnly(p.Text)
					rightOK[i], _ = PieceIsWordOrTrailingPunct(p.Text)
				}
				allow = func(a, b int) bool {
					for len(leftOK) <= max(a, b) {
						text := wantM.Pieces[len(leftOK)].Text
						leftOK = append(leftOK, PieceIsStrictWordOnly(text))
						rok, _ := PieceIsWordOrTrailingPunct(text)
						rightOK = append(rightOK, rok)
					}
					return leftOK[a] && rightOK[b]
				}
			} else {
				allow = nil
			}
			errW := referenceRunBPEMerges(&wantM, wantIdx, wantWords, freq, PieceOffset+len(s1.Pieces)+20, 24, allow)
			if (errG == nil) != (errW == nil) {
				t.Fatalf("mode %d: err mismatch got=%v want=%v", mode, errG, errW)
			}
			if errG == nil {
				gb, _ := json.Marshal(got)
				wb, _ := json.Marshal(wantM)
				if !bytes.Equal(gb, wb) {
					t.Fatalf("mode %d: TrainSuperBPEStage2Mode JSON mismatch vs reference", mode)
				}
			}
		}
	})
}

func TestBPEMergeLimits(t *testing.T) {
	if err := checkBPEMergeLimits(0, 0); err != nil {
		t.Fatalf("expected nil for zero limits, got %v", err)
	}
	if err := checkBPEMergeLimits(math.MaxInt32, math.MaxInt32); err != nil {
		t.Fatalf("expected nil at MaxInt32 boundary, got %v", err)
	}
	if math.MaxInt <= math.MaxInt32 {
		t.Skip("int cannot exceed math.MaxInt32 on 32-bit platforms")
	}
	if err := checkBPEMergeLimits(math.MaxInt32+1, 0); err == nil || !strings.Contains(err.Error(), "word count") {
		t.Fatalf("expected word count overflow error, got %v", err)
	}
	if err := checkBPEMergeLimits(0, math.MaxInt32+1); err == nil || !strings.Contains(err.Error(), "node count") {
		t.Fatalf("expected node count overflow error, got %v", err)
	}
}
