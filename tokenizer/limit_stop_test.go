package tokenizer

import (
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

func checkEveryLimit(t *testing.T, tok *Tokenizer, text string, maxLimit int) {
	t.Helper()
	want := tok.appendV3(nil, Normalize(text), 0)
	for limit := 1; limit <= min(len(want)+1, maxLimit); limit++ {
		got := tok.AppendEncodeLimit(nil, text, limit)
		if !slices.Equal(got, want[:min(limit, len(want))]) {
			t.Fatalf("limit %d of %+q: got %v, want the start of %v", limit, text, got, want)
		}
	}
}

func bundledTokenizers(t *testing.T) []*Tokenizer {
	t.Helper()
	var toks []*Tokenizer
	for _, path := range bundledModels {
		tok, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}
		toks = append(toks, tok)
	}
	return toks
}

func TestLimitStopsInsideRunWithoutWhitespace(t *testing.T) {
	for _, tok := range bundledTokenizers(t) {
		for _, unit := range []string{
			"aGVsbG8+d29ybGQ/", `{"id":1,"name":"abc"},`, "&k=v%20", "don't,", "1234567890",
			"今天天气很好，我们去公园散步。", "今日は天気がいい、公園を散歩した。", "使用Python编写",
		} {
			// The fast path gives up at the invalid byte, so done means that it stopped earlier.
			text := strings.Repeat(unit, 40) + "\xff"
			ids, _, _, done := tok.appendV3IfNormalized(nil, text, 16)
			if !done || len(ids) != 16 {
				t.Fatalf("%q: done %v with %d IDs, want a stop at 16", unit, done, len(ids))
			}
			checkEveryLimit(t, tok, text, 40)
		}
	}
}

func TestLimitDoesNotStopWhereLaterTextChangesIDs(t *testing.T) {
	joined, err := New(Model{
		Version: 3, Algorithm: "bpe", Normalization: Normalization, PreTokenizer: PreTokenizerUnicodeV1,
		Pieces: []Piece{{Text: " "}, {Text: "好"}, {Text: "\u1e30"}, {Text: "好\u1e30"}},
		Merges: []Merge{{Left: 1, Right: 2, Result: 3}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, tok := range append(bundledTokenizers(t), joined) {
		for _, text := range []string{
			"好K\u0301", "x'sK\u0301", "x'reK\u0301", "x'llK\u0301", "x's\u0301", "a\u0301", "1a\u0323",
			"か\u3099", "\u1100\u1161\u11a8", "ক\u09c7\u09be", "<\u0338", "x's<\u0338", "x'sé", "x'se\u0301",
		} {
			checkEveryLimit(t, tok, text, 64)
			checkEveryLimit(t, tok, "x,"+text+",x", 64)
		}
	}
}

func TestLimitMatchesFullEncodeWithHostileTails(t *testing.T) {
	atoms := []string{
		"a", "sK", "the", "Bangla", "é", "ḱ", "'", "''", "'s", "'re", "'LL", "'r", "'d", "7", "123", "4567",
		",", ".", "?", "<", "=", "{\"", "\":", "/", "+", "\x00", "আমি", "ভাষা", "।", "১২৩", "কো", "হয়\u09bc", "\u200d",
		"今", "天气", "，", "。", "は", "カ", "ก", "ำ", "한", "😀", "\U00020041", "×", " ", "\t", "\u00a0", "\u3000",
	}
	tails := []string{
		"", "\u0301", "\u0338", "\u0323\u0301", "\u09be", "\u09d7", "\u09bc", "\u3099", "\u1161", "\u11a8", "\u200d",
		"K\u0301", "sK\u0301", "s\u0301", "reK\u0301", "e\u0301", "<\u0338", "今\u0301", "\u212b", "\u09df", "\u0344",
		"\xff", "\xe4\xbb", "\u00a0", " \u0301", "\u2028", strings.Repeat("\u0301", 31),
	}
	r := rand.New(rand.NewPCG(10, 0))
	for _, tok := range bundledTokenizers(t) {
		for range 200 {
			var head strings.Builder
			for range 1 + r.IntN(8) {
				head.WriteString(atoms[r.IntN(len(atoms))])
			}
			for _, tail := range tails {
				checkEveryLimit(t, tok, head.String()+tail, 24)
			}
		}
	}
}

// canStopBefore relies on these properties of the active x/text tables and its UTF-8 range check.
func TestCanStopBeforeUnicodeFacts(t *testing.T) {
	var buf [utf8.UTFMax]byte
	for r := rune(utf8.RuneSelf); r <= utf8.MaxRune; r++ {
		if utf8.ValidRune(r) {
			s := "好" + string(r)
			if got, want := canStopBefore(s, len("好")), r >= 0x4E00 && r <= 0x9FFF; got != want {
				t.Fatalf("canStopBefore before %U: got %v, want %v", r, got, want)
			}
		}
		p := norm.NFC.Properties(utf8.AppendRune(buf[:0], r))
		if r >= 0x4E00 && r <= 0x9FFF && (!p.BoundaryBefore() || p.Decomposition() != nil) {
			t.Fatalf("ideograph %U is not stable under NFC", r)
		}
		base, size := utf8.DecodeRune(p.Decomposition())
		if size == len(p.Decomposition()) {
			continue
		}
		if base >= 0x4E00 && base <= 0x9FFF {
			t.Fatalf("%U composes from the ideograph %U", r, base)
		}
		if base < utf8.RuneSelf && classifyRune(base) != clsLatin && classifyRune(r) != clsOther {
			t.Fatalf("%U changes the class of %q", r, base)
		}
	}
	for _, bad := range []string{"\xe4", "\xe4\xb8", "\xe4\xb8\x7f", "\xe4\x7f\x80", "\xe9\xc0\x80", "\xff"} {
		if canStopBefore("好"+bad, len("好")) {
			t.Fatalf("canStopBefore accepted invalid UTF-8 %x", bad)
		}
	}
}
