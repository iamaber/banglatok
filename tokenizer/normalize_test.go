package tokenizer

import (
	"bytes"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

// x/text truncates composition keys to uint16 and inserts U+034F after 30
// non-starters; Normalize must give real NFC in both cases.
func TestNormalizeExactNFC(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"\U00020041\u0301", "\U00020041\u0301"},
		{"\U000209C7\u09BE", "\U000209C7\u09BE"},
		{"\U00021099\U000110BA", "\U00021099\U000110BA"},
		{"a" + strings.Repeat("\u0300", 31), "\u00e0" + strings.Repeat("\u0300", 30)},
		{"ভাল" + strings.Repeat("\u09be", 31), "ভাল" + strings.Repeat("\u09be", 31)},
		{"ক" + strings.Repeat("\u09cd", 30) + "\u09bc", "ক\u09bc" + strings.Repeat("\u09cd", 30)},
		{"a" + strings.Repeat("\u0301\u0323", 20), "\u1ea1" + strings.Repeat("\u0323", 19) + strings.Repeat("\u0301", 20)},
		{"\U00011099\U000110BA", "\U0001109A"},
		{"\U00011347\U0001133E \U00011347\U00011357", "\U0001134B \U0001134C"},
		{"\U0001D15E", "\U0001D157\U0001D165"},
		{"\U0002F800", "\u4e3d"},
		{"e\u0301\U0001F600 \u1100\u1161\u11a8", "\u00e9\U0001F600 \uac01"},
		{"\u09c7\u09be\U0001F600", "\u09cb\U0001F600"},
		{"\uac00\u11a8\U0001F600", "\uac01\U0001F600"},
		{"a\u0b57\u0308", "a\u0b57\u0308"},
		{"e\u09d7\u0329\u0302", "e\u09d7\u0329\u0302"},
		{"\u09c7\u09be\u0301", "\u09cb\u0301"},
	} {
		got := Normalize(tc.in)
		if got != tc.want {
			t.Errorf("Normalize(%+q) = %+q, want %+q", tc.in, got, tc.want)
		}
		if again := Normalize(got); again != got {
			t.Errorf("Normalize not idempotent on %+q: %+q", got, again)
		}
		for _, s := range []string{tc.in, tc.want} {
			if alreadyNormalized(s) && Normalize(s) != s {
				t.Errorf("alreadyNormalized(%+q) but Normalize changes it", s)
			}
			if !strings.Contains(s, " ") && isNormalizedNoSpaceChunk(s, false) && Normalize(s) != s {
				t.Errorf("isNormalizedNoSpaceChunk(%+q) but Normalize changes it", s)
			}
		}
	}
	if !alreadyNormalized("ভাল" + strings.Repeat("\u09be", 31)) {
		t.Error("a long run of U+09BE no longer needs the slow path")
	}
}

// nfcExact must agree with x/text wherever x/text is exact: BMP text whose
// mark runs stay below the stream-safe limit.
func TestNFCExactMatchesXText(t *testing.T) {
	var pool []rune
	for _, span := range [][2]rune{
		{'a', 'e'}, {0x0300, 0x0345}, {0x0390, 0x0391}, {0x0980, 0x09ff}, {0x0b47, 0x0b47}, {0x0b3e, 0x0b3e},
		{0x0b56, 0x0b57}, {0x0f71, 0x0f81}, {0x1025, 0x1025}, {0x102e, 0x102e}, {0x1100, 0x1102}, {0x1161, 0x1163},
		{0x11a8, 0x11aa}, {0x1b05, 0x1b06}, {0x1b35, 0x1b35}, {0x1f00, 0x1f02}, {0x1fb7, 0x1fb7}, {0x2126, 0x2126},
		{0x212b, 0x212b}, {0x3046, 0x3046}, {0x3099, 0x309a}, {0xac00, 0xac01}, {0x0958, 0x0958},
	} {
		for r := span[0]; r <= span[1]; r++ {
			pool = append(pool, r)
		}
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 50000 {
		runes := make([]rune, 1+rng.IntN(8))
		for i := range runes {
			runes[i] = pool[rng.IntN(len(pool))]
		}
		s := string(runes)
		if got, want := nfcExact(s), norm.NFC.String(s); got != want {
			t.Fatalf("nfcExact(%+q) = %+q, want %+q", s, got, want)
		}
	}
}

// getSupplementaryComposites must match the active x/text tables across Go
// versions and compose every listed pair cleanly.
func TestSupplementaryComposites(t *testing.T) {
	composites := getSupplementaryComposites()
	if len(composites) < 13 {
		t.Fatalf("expected at least 13 supplementary composites, got %d", len(composites))
	}
	var want [][3]rune
	var buf [utf8.UTFMax]byte
	for c := rune(0x10000); c <= utf8.MaxRune; c++ {
		text := utf8.AppendRune(buf[:0], c)
		d := norm.NFD.Properties(text).Decomposition()
		if utf8.RuneCount(d) < 2 || !bytes.Equal(norm.NFC.Bytes(text), text) {
			continue
		}
		b, size := utf8.DecodeLastRune(d)
		prefix := norm.NFC.Bytes(d[:len(d)-size])
		a, n := utf8.DecodeRune(prefix)
		if n != len(prefix) {
			continue
		}
		want = append(want, [3]rune{a, b, c})
	}
	if !slices.Equal(composites, want) {
		t.Fatalf("supplementary composites = %U, want %U", composites, want)
	}
	for _, c := range composites {
		if got := composePair(c[0], c[1]); got != c[2] {
			t.Fatalf("composePair(%U, %U) = %U, want %U", c[0], c[1], got, c[2])
		}
		if got := Normalize(string([]rune{c[0], c[1]})); got != string(c[2]) {
			t.Fatalf("Normalize(%U %U) = %+q, want %+q", c[0], c[1], got, string(c[2]))
		}
	}
}

// The init table skips the full check for runes without a decomposition;
// recompute every listed rune and pair from x/text.
func TestNFCFlagsAndComposingPairs(t *testing.T) {
	var maybe, listed []rune
	for _, span := range fastRanges {
		for r := span[0]; r <= span[1]; r++ {
			text := string(r)
			want := norm.NFC.String(text) == text && !(r < utf8.RuneSelf && r != ' ' && strings.TrimSpace(text) == "")
			if got := nfcFlags(r)&nfcListed != 0; got != want {
				t.Fatalf("%U listed = %v, want %v", r, got, want)
			}
			if want {
				listed = append(listed, r)
				if nfcFlags(r)&nfcStarterMaybe != 0 {
					maybe = append(maybe, r)
				}
			}
		}
	}
	var pairs [][2]rune
	for _, a := range listed {
		for _, b := range maybe {
			if s := string([]rune{a, b}); norm.NFC.String(s) != s {
				pairs = append(pairs, [2]rune{a, b})
			}
		}
	}
	if !slices.Equal(pairs, composingPairs[:]) {
		t.Fatalf("composingPairs = %U, want %U", composingPairs, pairs)
	}
}

func BenchmarkNFCInit(b *testing.B) {
	for b.Loop() {
		nfcLow = [nfcLowLimit]uint8{}
		nfcSegments = nil
		buildNFCFlags()
	}
}
