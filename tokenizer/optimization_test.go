package tokenizer

import (
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestLoadedPieceCachePreservesSegmentation(t *testing.T) {
	models := []Model{
		{Version: 1, Algorithm: "unigram", Normalization: Normalization, Pieces: []Piece{{"a", -1}, {"b", -1}, {"ab", -10}}},
		{Version: 1, Algorithm: "bpe", Normalization: Normalization, Pieces: []Piece{{"a", 0}, {"b", 0}, {"c", 0}, {"bc", 0}, {"ab", 0}, {"abc", 0}}, Merges: []Merge{{1, 2, 3}, {0, 1, 4}, {4, 2, 5}}},
	}
	for _, m := range models {
		path := filepath.Join(t.TempDir(), "model.json")
		if err := m.Save(path); err != nil {
			t.Fatal(err)
		}
		cached, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}
		plain, err := New(m)
		if err != nil {
			t.Fatal(err)
		}
		for _, text := range []string{"ab abc a", strings.Repeat("abc", 200) + " ab abc", "a 🙂 ab\x00abc", ""} {
			want := plain.Encode(text)
			got := cached.Encode(text)
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("%s %q: %v != %v", m.Algorithm, text, got, want)
			}
			if len(got) > 0 {
				got[0] = -1
			}
			if !reflect.DeepEqual(cached.Encode(text), want) {
				t.Fatal("returned IDs alias cache")
			}
		}
	}
}

func FuzzNormalizeEquivalent(f *testing.F) {
	for _, text := range []string{"", "  a b  ", "a\u00a0b", "বাংলা", "a\x00b", "e\u0301", "a\xffb", "a\u2028b", "ক\u09c7\u09be", "ড\u09bc\u09be", "ক\u09cd\u09bc", "\u09df 🙂\ufe0f", "\U00020041\u0301", "e\u09d7\u0329\u0302", "a" + strings.Repeat("\u0300", 31)} {
		f.Add(text)
	}
	f.Fuzz(func(t *testing.T, text string) {
		want := strings.Join(strings.Fields(nfcExact(strings.ToValidUTF8(text, "\uFFFD"))), " ")
		if got := Normalize(text); got != want {
			t.Fatalf("%q != %q", got, want)
		}
	})
}

func TestAlreadyNormalizedMatchesNFC(t *testing.T) {
	var listed, noAfter, noBefore, bengali, bengaliActive []rune
	for _, span := range fastRanges {
		for r := span[0]; r <= span[1]; r++ {
			listed = append(listed, r)
			f := nfcFlags(r)
			if f&nfcBoundaryAfter == 0 {
				noAfter = append(noAfter, r)
			}
			if f&nfcBoundaryBefore == 0 {
				noBefore = append(noBefore, r)
			}
			if r >= 0x0980 && r <= 0x09ff {
				bengali = append(bengali, r)
				if f&(nfcBoundaryBefore|nfcBoundaryAfter) != nfcBoundaryBefore|nfcBoundaryAfter {
					bengaliActive = append(bengaliActive, r)
				}
			}
		}
	}
	check := func(s string) {
		if alreadyNormalized(s) {
			if want := strings.Join(strings.Fields(nfcExact(s)), " "); want != s {
				t.Fatalf("%+q claimed normalized; NFC gives %+q", s, want)
			}
		}
	}
	for _, a := range noAfter {
		for _, b := range listed {
			check(string([]rune{a, b}))
		}
	}
	for _, b := range noBefore {
		for _, a := range listed {
			check(string([]rune{a, b}))
		}
	}
	for _, a := range bengali {
		for _, b := range bengali {
			check(string([]rune{a, b}))
		}
	}
	for _, x := range bengaliActive {
		for _, y := range bengali {
			for _, z := range bengali {
				check(string([]rune{x, y, z}))
				check(string([]rune{y, x, z}))
				check(string([]rune{y, z, x}))
			}
		}
	}
	for _, s := range []string{"আমি বাংলা বলি।", "ami bangla boli", "meetingটা কখন?", "পড়াশোনা ভালো ❤️ 🙂", "কৌশল"} {
		if !alreadyNormalized(s) {
			t.Fatalf("common text %q missed the fast path", s)
		}
	}
}

func TestIndexSpace(t *testing.T) {
	for n := range 20 {
		base := strings.Repeat("\x00া\xa0!", 5)[:n]
		if got := indexSpace(base); got != n {
			t.Fatalf("%q: %d", base, got)
		}
		for i := range n {
			s := base[:i] + " " + base[i+1:] + " "
			if got := indexSpace(s); got != i {
				t.Fatalf("%q: %d, want %d", s, got, i)
			}
		}
	}
}
