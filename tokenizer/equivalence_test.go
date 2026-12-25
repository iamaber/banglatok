package tokenizer

import (
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"
)

var bundledModels = []string{
	"../src/banglatok/pretrained/bn-bpe-58k.json",
	"../src/banglatok/pretrained/bn-bpe-28k.json",
}

func readModel(t testing.TB, path string) Model {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Skip(err)
	}
	var m Model
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

// referenceBPE is the plain map-based merge loop the fast path must match.
func referenceBPE(m Model, word string) []int {
	ranks := map[[2]int]int{}
	for rank, merge := range m.Merges {
		ranks[[2]int{PieceOffset + merge.Left, PieceOffset + merge.Right}] = rank
	}
	chars := map[string]int{}
	for i, p := range m.Pieces {
		if utf8.RuneCountInString(p.Text) == 1 {
			chars[p.Text] = PieceOffset + i
		}
	}
	var ids []int
	for _, r := range word {
		if id, ok := chars[string(r)]; ok {
			ids = append(ids, id)
		} else {
			for _, b := range []byte(string(r)) {
				ids = append(ids, ByteOffset+int(b))
			}
		}
	}
	for {
		best := math.MaxInt
		for i := 0; i+1 < len(ids); i++ {
			if rank, ok := ranks[[2]int{ids[i], ids[i+1]}]; ok && rank < best {
				best = rank
			}
		}
		if best == math.MaxInt {
			return ids
		}
		merge := m.Merges[best]
		var next []int
		for i := 0; i < len(ids); i++ {
			if i+1 < len(ids) && ids[i] == PieceOffset+merge.Left && ids[i+1] == PieceOffset+merge.Right {
				next = append(next, PieceOffset+merge.Result)
				i++
			} else {
				next = append(next, ids[i])
			}
		}
		ids = next
	}
}

func TestMergeTableMatchesMap(t *testing.T) {
	for _, path := range bundledModels {
		m := readModel(t, path)
		tok, err := New(m)
		if err != nil {
			t.Fatal(err)
		}
		stage1 := len(m.Merges)
		if m.Version == 3 && m.Stage1Merges > 0 {
			stage1 = m.Stage1Merges
		}
		want1 := map[uint64]uint64{}
		want2 := map[uint64]uint64{}
		for rank, merge := range m.Merges {
			key := pairKey(PieceOffset+merge.Left, PieceOffset+merge.Right)
			val := uint64(rank)<<32 | uint64(PieceOffset+merge.Result)
			if rank < stage1 {
				want1[key] = val
			} else {
				want2[key] = val
			}
		}
		for key, merge := range want1 {
			if got := tok.mergeRanks.find(key); got != merge {
				t.Fatalf("%s: stage1 pair %x = %x, want %x", path, key, got, merge)
			}
		}
		for key, merge := range want2 {
			if got := tok.stage2Ranks.find(key); got != merge {
				t.Fatalf("%s: stage2 pair %x = %x, want %x", path, key, got, merge)
			}
		}
		if got := tok.Merges(); !reflect.DeepEqual(got, m.Merges) && len(got)+len(m.Merges) > 0 {
			t.Fatalf("%s: Merges() does not rebuild the model's merges", path)
		}
		rng := rand.New(rand.NewSource(1))
		limit := PieceOffset + len(m.Pieces)
		for range 1_000_000 {
			left, right := rng.Intn(limit), rng.Intn(limit)
			merge, ok := want1[pairKey(left, right)]
			if !ok {
				merge = noMerge
			}
			if got := tok.mergeRanks.find(pairKey(left, right)); got != merge {
				t.Fatalf("%s: pair %d,%d = %x, want %x", path, left, right, got, merge)
			}
		}
	}
}

func smallBPE(t testing.TB) Model {
	m, err := TrainBPE(map[string]float64{"aaaaaaaa": 9, "abababab": 7, "আমিআমি": 5, "বাংলা": 4, "banglish": 3, "🙂🙂🙂": 2}, 290, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func randomWord(rng *rand.Rand, pieces []Piece) string {
	var b strings.Builder
	for n := rng.Intn(12); n >= 0; n-- {
		switch rng.Intn(10) {
		case 0:
			b.WriteRune(rune(0x80 + rng.Intn(0x2ff80)))
		case 1:
			b.WriteString(strings.Repeat(pieces[rng.Intn(len(pieces))].Text, 1+rng.Intn(40)))
		default:
			b.WriteString(pieces[rng.Intn(len(pieces))].Text)
		}
	}
	return strings.ReplaceAll(b.String(), " ", "")
}

// Words of every length, including runs far beyond the 64-entry stack buffer,
// must segment exactly as the reference loop does.
func TestBPEMatchesReference(t *testing.T) {
	models := map[string]func(testing.TB) Model{
		"bundled": func(tb testing.TB) Model { return readModel(tb, bundledModels[1]) },
		"small":   smallBPE,
	}
	for name, load := range models {
		t.Run(name, func(t *testing.T) {
			m := load(t)
			m.CacheWords, m.SpaceFusion, m.PreTokenizer, m.Stage1Merges, m.Version = nil, nil, "", 0, 1
			tok, err := New(m)
			if err != nil {
				t.Fatal(err)
			}
			rng := rand.New(rand.NewSource(2))
			for range 3000 {
				word := randomWord(rng, m.Pieces)
				if got, want := tok.appendBPE(nil, word), referenceBPE(m, word); !reflect.DeepEqual(got, want) && len(got)+len(want) > 0 {
					t.Fatalf("%q: %v, want %v", word, got, want)
				}
			}
			n := longBPEThreshold + 1
			longWords := []string{
				strings.Repeat("a", n),
				strings.Repeat("ab", n),
				strings.Repeat("আমিবাংলা", n),
				strings.Repeat("abc", n) + "🙂" + strings.Repeat("aa", n),
			}
			for _, word := range longWords {
				if got, want := tok.appendBPE(nil, word), referenceBPE(m, word); !reflect.DeepEqual(got, want) {
					t.Fatalf("long word len=%d: mismatch", len(word))
				}
				if got, want := encodeBPELongDirect(tok, word), referenceBPE(m, word); !reflect.DeepEqual(got, want) {
					t.Fatalf("direct long BPE len=%d: mismatch", len(word))
				}
			}
		})
	}
}

func encodeBPELongDirect(tok *Tokenizer, word string) []int {
	var ids []int
	for _, r := range word {
		if id, ok := tok.character(r); ok {
			ids = append(ids, PieceOffset+id)
		} else {
			var encoded [utf8.UTFMax]byte
			for _, b := range encoded[:utf8.EncodeRune(encoded[:], r)] {
				ids = append(ids, ByteOffset+int(b))
			}
		}
	}
	if len(ids) < 2 {
		return ids
	}
	return ids[:appendBPELongRange(ids, 0, len(ids), &tok.mergeRanks)]
}

func TestBPEMatchesReferenceWithRepeatedResults(t *testing.T) {
	m := Model{Version: 1, Algorithm: "bpe", Normalization: Normalization,
		Pieces: []Piece{{"a", 0}, {"b", 0}, {"c", 0}, {"ab", 0}, {"bc", 0}, {"abc", 0}, {"abcab", 0}},
		Merges: []Merge{{0, 1, 3}, {1, 2, 4}, {0, 4, 5}, {5, 3, 6}, {3, 2, 5}}}
	tok, err := New(m)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.appendBPE(nil, "abcabc"); !reflect.DeepEqual(got, []int{PieceOffset + 5, PieceOffset + 5}) {
		t.Fatalf("abcabc: %v", got)
	}
	// The long path must finish one rank before a merge it exposes runs.
	long := "abcabc" + strings.Repeat("x", longBPEThreshold)
	if got, want := tok.appendBPE(nil, long), referenceBPE(m, long); !reflect.DeepEqual(got, want) {
		t.Fatalf("long abcabc: %v, want %v", got[:4], want[:4])
	}
	if got, want := encodeBPELongDirect(tok, long), referenceBPE(m, long); !reflect.DeepEqual(got, want) {
		t.Fatalf("direct long abcabc: %v, want %v", got[:4], want[:4])
	}
	rng := rand.New(rand.NewSource(3))
	for range 200 {
		m := Model{Version: 1, Algorithm: "bpe", Normalization: Normalization, Pieces: []Piece{{"a", 0}, {"b", 0}, {"c", 0}}}
		index := map[string]int{"a": 0, "b": 1, "c": 2}
		pairs := map[[2]int]bool{}
		for range 40 {
			left, right := rng.Intn(len(m.Pieces)), rng.Intn(len(m.Pieces))
			text := m.Pieces[left].Text + m.Pieces[right].Text
			if pairs[[2]int{left, right}] || len(text) > 6 {
				continue
			}
			pairs[[2]int{left, right}] = true
			result, ok := index[text]
			if !ok {
				result = len(m.Pieces)
				index[text] = result
				m.Pieces = append(m.Pieces, Piece{text, 0})
			}
			m.Merges = append(m.Merges, Merge{left, right, result})
		}
		tok, err := New(m)
		if err != nil {
			t.Fatal(err)
		}
		for range 50 {
			word := make([]byte, 1+rng.Intn(2*longBPEThreshold))
			for i := range word {
				word[i] = "abc"[rng.Intn(3)]
			}
			if got, want := tok.appendBPE(nil, string(word)), referenceBPE(m, string(word)); !reflect.DeepEqual(got, want) {
				t.Fatalf("%q: %v, want %v", word, got, want)
			}
		}
	}
}

func FuzzBPEMatchesReference(f *testing.F) {
	m := smallBPE(f)
	tok, err := New(m)
	if err != nil {
		f.Fatal(err)
	}
	for _, s := range []string{"", "aaaaaaaaa", "ababab", "আমিবাংলা", "\xff", "🙂🙂🙂"} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, word string) {
		if got, want := tok.appendBPE(nil, word), referenceBPE(m, word); !reflect.DeepEqual(got, want) && len(got)+len(want) > 0 {
			t.Fatalf("%q: %v, want %v", word, got, want)
		}
	})
}

// appendIfNormalized skips normalizing text made of cached words because a single
// space keeps normalized words normalized; check that against full NFC.
func FuzzNormalizedWordsConcatenate(f *testing.F) {
	for _, pair := range [][2]string{{"a", "b"}, {"ক", "া"}, {"e", "́"}, {"́", "́"}, {"ে", "া"}, {"🙂", "️"}} {
		f.Add(pair[0], pair[1])
	}
	f.Fuzz(func(t *testing.T, a, b string) {
		if a == "" || b == "" || Normalize(a) != a || Normalize(b) != b {
			return
		}
		if s := a + " " + b; Normalize(s) != s {
			t.Fatalf("%+q", s)
		}
	})
}

// Encode verifies normalization while encoding; it must match normalizing first.
func FuzzEncodeMatchesNormalizeFirst(f *testing.F) {
	m := smallBPE(f)
	m.Version, m.SpaceFusion = 2, []int{PieceOffset, PieceOffset + 1, ByteOffset + 0xe0}
	m.CacheWords = []string{"aaaa", "abab", "আমি", "́", "া", "🙂🙂"}
	path := filepath.Join(f.TempDir(), "model.json")
	if err := m.Save(path); err != nil {
		f.Fatal(err)
	}
	tok, err := Load(path)
	if err != nil {
		f.Fatal(err)
	}
	for _, s := range []string{"", " ", "aaaa abab", "aaaa  abab", "aaaa ", " aaaa", "á ́", "ক া", "কা", "আমি\tআমি", "\xff aaaa", "é aaaa", "x" + strings.Repeat("\u09be", 31) + " "} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, text string) {
		want := tok.appendNormalized(nil, 0, Normalize(text), new([]viterbiState), 0)
		if got := tok.Encode(text); !reflect.DeepEqual(got, want) && len(got)+len(want) > 0 {
			t.Fatalf("%+q: %v, want %v", text, got, want)
		}
		for _, limit := range []int{1, 2, 3, 5, 11, 92, math.MaxInt} {
			expected := want
			if len(expected) > limit {
				expected = expected[:limit]
			}
			if got := tok.AppendEncodeLimit(nil, text, limit); !reflect.DeepEqual(got, expected) && len(got)+len(expected) > 0 {
				t.Fatalf("limit=%d %+q: %v, want %v", limit, text, got, expected)
			}
		}
	})
}

func TestStreamSafeNFCEncodeLimit(t *testing.T) {
	tok, err := New(Model{Version: 1, Algorithm: "unigram", Normalization: Normalization, Pieces: []Piece{{Text: "a", Score: -1}}})
	if err != nil {
		t.Fatal(err)
	}
	noSpace := "x" + strings.Repeat("\u09be", 31)
	withSpace := noSpace + " "
	if Normalize(noSpace) != Normalize(withSpace) {
		t.Fatalf("Normalize diverged: %d vs %d bytes", len(Normalize(noSpace)), len(Normalize(withSpace)))
	}
	full := tok.Encode(withSpace)
	limited := tok.AppendEncodeLimit(nil, withSpace, 92)
	if !reflect.DeepEqual(limited, full[:92]) {
		t.Fatalf("limited != full[:92]: %v != %v", limited, full[:92])
	}
}

func TestBundledCacheWordsConcatenate(t *testing.T) {
	for _, path := range bundledModels {
		m := readModel(t, path)
		words := []string{"́", "া", "্", "‍", "a", "ক"}
		for _, w := range m.CacheWords {
			words = append(words, strings.TrimPrefix(w, " "))
		}
		for _, p := range m.Pieces {
			if !strings.Contains(p.Text, " ") && Normalize(p.Text) == p.Text {
				words = append(words, p.Text)
			}
		}
		for i, w := range words {
			for _, other := range []string{words[(i*7919)%len(words)], "́", "া", "ক"} {
				if s := w + " " + other; Normalize(s) != s {
					t.Fatalf("%+q", s)
				}
				if s := other + " " + w; Normalize(s) != s {
					t.Fatalf("%+q", s)
				}
			}
		}
	}
}
