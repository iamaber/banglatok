package tokenizer

import (
	"path/filepath"
	"strings"
	"testing"
)

var v3StressTexts = []string{
	"আমি বাংলায় গান গাই।",
	"ami banglay gaan gai!",
	"meetingটা ১০টায়, don't be late 🙂",
	"cafe\u0301 ＡＢＣ ①",
	"বাংলা\u200dভাষা বাংলা\u200cভাষা",
	"👩🏽‍💻 🫠 🚀",
	"<unk> <s> </s> <pad> ▁ <0x20>",
	"a\x00b",
	"  বাংলা\tEnglish\nBanglish  ",
	"",
	"中文 العربية हिन्दी",
	"https://example.com/a?x=1&y=2",
	"১২৩৪৫ 12345 3.14159",
	"কি? কী! বইগুলোতে",
	"Hello WORLD",
	"বাংলা" + strings.Repeat("বাংলা", 40),
	"I'm sure they're happy, won't you come? 500টাকা deliveryটা!",
}

func TestPreTokenizeBijective(t *testing.T) {
	for _, mode := range []string{PreTokenizerLeadSpace, PreTokenizerUnicodeV1} {
		for _, text := range v3StressTexts {
			norm := Normalize(text)
			var b strings.Builder
			PreTokenize(mode, norm, func(hasSpace bool, tok string) {
				if hasSpace {
					b.WriteByte(' ')
				}
				b.WriteString(tok)
			})
			got := b.String()
			if norm == "" {
				if got != "" {
					t.Fatalf("mode=%s empty text emitted %q", mode, got)
				}
				continue
			}
			if got != " "+norm {
				t.Fatalf("mode=%s mismatch:\n got: %q\nwant: %q", mode, got, " "+norm)
			}
		}
	}
}

func TestV3LeadSpaceUnicodeAndSuperBPE(t *testing.T) {
	corpusTexts := []string{
		"আমি বাংলায় গান গাই।",
		"আমি বাংলায় কথা বলি।",
		"বাংলাদেশের মানুষ বাংলায় গান গায়।",
		"ami banglay gaan gai!",
		"ami banglay kotha boli, don't forget 500টাকা deliveryটা!",
		"I'm sure they're happy with the product.",
		"খুব ভালো ছিল, আবার কিনবো।",
		"khub bhalo chilo, abar kinbo!",
		"বইগুলোতে ১২৩৪৫ পৃষ্ঠা আছে।",
	}

	for _, mode := range []string{PreTokenizerLeadSpace, PreTokenizerUnicodeV1} {
		counts := map[string]float64{}
		for _, text := range corpusTexts {
			norm := Normalize(text)
			PreTokenize(mode, norm, func(hasSpace bool, tok string) {
				if hasSpace {
					counts[" "+tok]++
				} else {
					counts[tok]++
				}
			})
		}
		stage1Vocab := PieceOffset + 120
		stage1, err := TrainBPEv3(counts, mode, stage1Vocab, 12, nil)
		if err != nil {
			t.Fatalf("TrainBPEv3(%s): %v", mode, err)
		}
		stage1.CacheWords = []string{" বাংলায়", " banglay"}
		tok1, err := New(stage1)
		if err != nil {
			t.Fatalf("New(stage1, %s): %v", mode, err)
		}

		var seqs []WeightedTokens
		for _, text := range corpusTexts {
			ids := tok1.Encode(text)
			var p []int
			for _, id := range ids {
				if id >= PieceOffset {
					p = append(p, id-PieceOffset)
				}
			}
			if len(p) >= 2 {
				seqs = append(seqs, WeightedTokens{IDs: p, Weight: 1})
			}
		}
		super, err := TrainSuperBPEStage2(stage1, seqs, stage1Vocab+25, 24, mode == PreTokenizerUnicodeV1, nil)
		if err != nil {
			t.Fatalf("TrainSuperBPEStage2(%s): %v", mode, err)
		}

		dir := t.TempDir()
		for _, tc := range []struct {
			name string
			m    Model
		}{
			{"stage1-" + mode, stage1},
			{"super-" + mode, super},
		} {
			path := filepath.Join(dir, tc.name+".json")
			if err := tc.m.Save(path); err != nil {
				t.Fatalf("%s Save: %v", tc.name, err)
			}
			loaded, err := Load(path)
			if err != nil {
				t.Fatalf("%s Load JSON: %v", tc.name, err)
			}
			if err := WriteCompiled(path); err != nil {
				t.Fatalf("%s WriteCompiled: %v", tc.name, err)
			}
			compiled, err := Load(CompiledPath(path))
			if err != nil {
				t.Fatalf("%s Load compiled: %v", tc.name, err)
			}

			for _, text := range v3StressTexts {
				norm := Normalize(text)
				ids := loaded.Encode(text)
				cids := compiled.Encode(text)
				if len(ids) != len(cids) {
					t.Fatalf("%s compiled length mismatch for %q: %d vs %d", tc.name, text, len(ids), len(cids))
				}
				for i := range ids {
					if ids[i] != cids[i] {
						t.Fatalf("%s compiled ID mismatch at %d for %q", tc.name, i, text)
					}
				}
				dec, err := loaded.Decode(ids)
				if err != nil {
					t.Fatalf("%s Decode(%q): %v", tc.name, text, err)
				}
				if dec != norm {
					t.Fatalf("%s round-trip failed for %q:\n got: %q\nwant: %q", tc.name, text, dec, norm)
				}
				u32 := make([]uint32, len(ids))
				for i, id := range ids {
					u32[i] = uint32(id)
				}
				dlen, err := loaded.DecodedLen(u32, false, 1<<20)
				if err != nil {
					t.Fatalf("%s DecodedLen(%q): %v", tc.name, text, err)
				}
				abuf, err := loaded.AppendDecode(nil, u32, false)
				if err != nil {
					t.Fatalf("%s AppendDecode(%q): %v", tc.name, text, err)
				}
				if dlen != len(abuf) || string(abuf) != norm {
					t.Fatalf("%s AppendDecode/DecodedLen mismatch for %q: len=%d got=%q want=%q", tc.name, text, dlen, string(abuf), norm)
				}
				if len(ids) > 2 {
					lim := loaded.AppendEncodeLimit(nil, text, 2)
					if len(lim) != 2 || lim[0] != ids[0] || lim[1] != ids[1] {
						t.Fatalf("%s AppendEncodeLimit mismatch for %q: %v vs %v", tc.name, text, lim, ids[:2])
					}
				}
			}
		}
	}
}

func TestStage2WordOnlyContract(t *testing.T) {
	// Build a valid v3 Stage-1 model containing valid words plus pieces that
	// Stage2WordOnly must reject: standalone joiners, Latin+joiner, trailing
	// spaces, and double spaces.
	baseRunes := []string{" ", "a", "b", "ক", "খ", "\u200c", "\u200d"}
	pieces := make([]Piece, 0, 20)
	idx := map[string]int{}
	for _, r := range baseRunes {
		idx[r] = len(pieces)
		pieces = append(pieces, Piece{Text: r})
	}
	var merges []Merge
	addMerge := func(a, b string) int {
		res := a + b
		id := len(pieces)
		idx[res] = id
		pieces = append(pieces, Piece{Text: res})
		merges = append(merges, Merge{Left: idx[a], Right: idx[b], Result: id})
		return id
	}
	idSpaceA := addMerge(" ", "a")
	idSpaceB := addMerge(" ", "b")
	idSpaceKa := addMerge(" ", "ক")
	idKaZWJ := addMerge("ক", "\u200d")
	idBengaliJoined := addMerge("ক\u200d", "খ")
	idLatinJoiner := addMerge("a", "\u200d")
	idTrailingSpace := addMerge("a", " ")
	idDoubleSpace := addMerge(" ", " ")
	idDoubleSpaceWord := addMerge("  ", "a")
	idSpaceJoiner := addMerge(" ", "\u200c")
	_ = idKaZWJ

	stage1 := Model{
		Version:       3,
		Algorithm:     "bpe",
		Normalization: Normalization,
		PreTokenizer:  PreTokenizerUnicodeV1,
		Pieces:        pieces,
		Merges:        merges,
	}
	if _, err := New(stage1); err != nil {
		t.Fatalf("New(stage1): %v", err)
	}

	seqs := []WeightedTokens{
		// Huge weights on disallowed pairs to prove Stage2WordOnly rejects them.
		{IDs: []int{idSpaceA, idx["\u200d"]}, Weight: 1000},     // standalone ZWJ
		{IDs: []int{idx["\u200c"], idSpaceA}, Weight: 1000},     // standalone ZWNJ
		{IDs: []int{idSpaceJoiner, idSpaceA}, Weight: 1000},     // space + standalone joiner
		{IDs: []int{idLatinJoiner, idSpaceB}, Weight: 1000},     // Latin + joiner
		{IDs: []int{idTrailingSpace, idSpaceB}, Weight: 1000},   // trailing space
		{IDs: []int{idDoubleSpace, idSpaceA}, Weight: 1000},     // double space
		{IDs: []int{idDoubleSpaceWord, idSpaceB}, Weight: 1000}, // leading double space + word
		// Valid word pairs with lower weight must be the only ones merged.
		{IDs: []int{idSpaceA, idSpaceB}, Weight: 10},
		{IDs: []int{idSpaceKa, idBengaliJoined}, Weight: 8},
	}

	// Exactly 2 valid pairs exist; requesting 2 must pick only the valid pairs
	// despite the 1000x higher weights on every disallowed pair.
	targetVocab := PieceOffset + len(stage1.Pieces) + 2
	m, err := TrainSuperBPEStage2(stage1, seqs, targetVocab, 24, true, nil)
	if err != nil {
		t.Fatalf("TrainSuperBPEStage2(wordOnly=true): %v", err)
	}
	s2 := m.Merges[m.Stage1Merges:]
	if len(s2) != 2 {
		t.Fatalf("expected exactly 2 valid Stage-2 merges, got %d: %+v", len(s2), s2)
	}
	gotTexts := map[string]bool{}
	for _, mg := range s2 {
		lt, rt := m.Pieces[mg.Left].Text, m.Pieces[mg.Right].Text
		if !PieceIsStrictWordOnly(lt) || !PieceIsStrictWordOnly(rt) || !PieceIsStrictWordOnly(lt+rt) {
			t.Fatalf("illegal Stage2WordOnly merge: %q + %q", lt, rt)
		}
		gotTexts[m.Pieces[mg.Result].Text] = true
	}
	if !gotTexts[" a b"] || !gotTexts[" কক\u200dখ"] {
		t.Fatalf("missing expected valid Stage-2 merges, got %v", gotTexts)
	}
	if _, err := New(m); err != nil {
		t.Fatalf("New(stage2): %v", err)
	}
	// Requesting one more merge must fail rather than accepting any disallowed pair.
	if _, err := TrainSuperBPEStage2(stage1, seqs, targetVocab+1, 24, true, nil); err == nil {
		t.Fatal("expected insufficient merge candidates error when only disallowed pairs remain")
	}
}

func TestStage2WordPunctContract(t *testing.T) {
	allowed := [][2]string{
		{" ami", " ban"},
		{" ami", "।"},
		{" ami", "."},
		{" ami", " ban।"},
		{" বাংলা\u200dভাষা", "।"},
		{"ami", ","},
		{" ami", " ban?"},
		{" ami", "!"},
	}
	for _, tc := range allowed {
		if !Stage2AllowWordPunct(tc[0], tc[1]) {
			t.Fatalf("Stage2AllowWordPunct(%q, %q) = false, want true", tc[0], tc[1])
		}
	}
	disallowed := [][2]string{
		{" ami।", " ban"},
		{" ami.", "."},
		{"।", " ban"},
		{" ami", " ।"},
		{" ami", " ."},
		{" 123", "."},
		{"'s", "."},
		{"\u200c", "।"},
		{" ami", "\u200c"},
		{" ami", " ban.."},
		{" ami", ")"},
		{" ", "."},
	}
	for _, tc := range disallowed {
		if Stage2AllowWordPunct(tc[0], tc[1]) {
			t.Fatalf("Stage2AllowWordPunct(%q, %q) = true, want false", tc[0], tc[1])
		}
	}

	corpusTexts := []string{
		"আমি বাংলায় গান গাই। আমি বাংলায় গান গাই।",
		"ami banglay gaan gai! ami banglay gaan gai!",
		"khub bhalo chilo, abar kinbo. khub bhalo chilo, abar kinbo.",
		"কি? কী! কি? কী!",
	}
	counts := map[string]float64{}
	for _, text := range corpusTexts {
		PreTokenize(PreTokenizerUnicodeV1, Normalize(text), func(hasSpace bool, tok string) {
			if hasSpace {
				counts[" "+tok]++
			} else {
				counts[tok]++
			}
		})
	}
	stage1Vocab := PieceOffset + 70
	stage1, err := TrainBPEv3(counts, PreTokenizerUnicodeV1, stage1Vocab, 12, nil)
	if err != nil {
		t.Fatalf("TrainBPEv3: %v", err)
	}
	tok1, err := New(stage1)
	if err != nil {
		t.Fatalf("New(stage1): %v", err)
	}
	var seqs []WeightedTokens
	for _, text := range corpusTexts {
		ids := tok1.Encode(text)
		var p []int
		for _, id := range ids {
			if id >= PieceOffset {
				p = append(p, id-PieceOffset)
			}
		}
		seqs = append(seqs, WeightedTokens{IDs: p, Weight: 1})
	}
	m, err := TrainSuperBPEStage2Mode(stage1, seqs, stage1Vocab+15, 24, Stage2WordPunct, nil)
	if err != nil {
		t.Fatalf("TrainSuperBPEStage2Mode: %v", err)
	}
	sawPunctMerge := false
	for _, mg := range m.Merges[m.Stage1Merges:] {
		lt, rt := m.Pieces[mg.Left].Text, m.Pieces[mg.Right].Text
		if !Stage2AllowWordPunct(lt, rt) {
			t.Fatalf("illegal Stage2WordPunct merge: %q + %q", lt, rt)
		}
		if _, hasP := PieceIsWordOrTrailingPunct(rt); hasP {
			sawPunctMerge = true
		}
	}
	if !sawPunctMerge {
		t.Fatal("expected at least one word+trailing-punctuation merge")
	}
	tok, err := New(m)
	if err != nil {
		t.Fatalf("New(wordPunct): %v", err)
	}
	for _, text := range v3StressTexts {
		ids := tok.Encode(text)
		dec, err := tok.Decode(ids)
		if err != nil || dec != Normalize(text) {
			t.Fatalf("round-trip failed for %q: dec=%q err=%v", text, dec, err)
		}
		for limit := 1; limit <= min(len(ids), 6); limit++ {
			lim := tok.AppendEncodeLimit(nil, text, limit)
			if len(lim) != limit {
				t.Fatalf("limit=%d len=%d", limit, len(lim))
			}
			for i := range lim {
				if lim[i] != ids[i] {
					t.Fatalf("limit=%d mismatch at %d for %q", limit, i, text)
				}
			}
		}
	}
}

func TestV3FastPathMatchesNormalizedFallback(t *testing.T) {
	tok, err := Load(filepath.Join("..", "src", "banglatok", "pretrained", "bn-bpe-58k.bntok"))
	if err != nil {
		t.Fatalf("Load bundled model: %v", err)
	}
	fastCases := []string{
		"",
		"   \t\n\r\v\f  ",
		"  আমি\nবাংলায়\tগান  গাই।  ",
		"a\x00b\vc\fd",
		"hello\t's world\n're",
		"য়্য য়্ব ২،০০০ টাকা",
		"বাংলা×বাংলা 静岡県 café",
		"hello\n\u0301 world\r\n\t1234",
		"hello\t\u0301 world",
		"\u09af\u09bc\u09cd",
		strings.Repeat("আমি বাংলায় গান গাই। ", 80) + "২،০০০ য়্য 静岡県\n" + strings.Repeat("ami bangla boli. ", 80),
	}
	fallbackCases := []string{
		"e\u0301",
		"ক\u09c7\u09be",
		"বাংলা\u00a0ভাষা",
		"a\xffb বাংলা",
		"I's\u0301 world",
		"a\u212b world",
		"hello\u0301 world",
		"hello\u00a0world",
		"hello\n\xff world",
		"hello\re\u0301 world",
		"a\u09be",
		"১\u09be",
		"ক\u09cd\u09bc",
		"\u09df\u09cd",
	}
	for _, text := range fastCases {
		if _, ok := tok.appendV3IfNormalized(nil, text, 0); !ok {
			t.Fatalf("expected fast path ok=true for %q", text[:min(len(text), 40)])
		}
	}
	for _, text := range fallbackCases {
		if _, ok := tok.appendV3IfNormalized(nil, text, 0); ok {
			t.Fatalf("expected fast path ok=false for %q", text[:min(len(text), 40)])
		}
	}
	allCases := append(append([]string(nil), fastCases...), fallbackCases...)
	for _, text := range allCases {
		norm := Normalize(text)
		got := tok.Encode(text)
		want := tok.appendV3(nil, norm, 0)
		if len(got) != len(want) {
			t.Fatalf("len mismatch for %q: got %d want %d", text[:min(len(text), 40)], len(got), len(want))
		}
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("ID mismatch at %d for %q: got %d want %d", i, text[:min(len(text), 40)], got[i], want[i])
			}
		}
		for _, limit := range []int{1, 2, 5, 16, 64} {
			if limit > len(want) {
				continue
			}
			lim := tok.AppendEncodeLimit(nil, text, limit)
			if len(lim) != limit {
				t.Fatalf("limit=%d len=%d for %q", limit, len(lim), text[:min(len(text), 40)])
			}
			for i := range lim {
				if lim[i] != want[i] {
					t.Fatalf("limit=%d mismatch at %d for %q: got %d want %d", limit, i, text[:min(len(text), 40)], lim[i], want[i])
				}
			}
		}
	}
}

func TestWordCacheNonFastRangeBoundaryBefore(t *testing.T) {
	m := Model{
		Version:       3,
		Algorithm:     "bpe",
		Normalization: Normalization,
		PreTokenizer:  PreTokenizerUnicodeV1,
		Pieces: []Piece{
			{Text: " "}, {Text: "a"}, {Text: "b"}, {Text: "e"},
			{Text: "×"}, {Text: "é"}, {Text: "\u0301"},
		},
		CacheWords: []string{"×", "é", "\u0301"},
	}
	path := filepath.Join(t.TempDir(), "boundary.json")
	if err := m.Save(path); err != nil {
		t.Fatal(err)
	}
	tok, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	// Cached non-fastRanges boundary-before runes stay on the fast path.
	for _, fast := range []string{"a×b", "aé"} {
		got, ok := tok.appendV3IfNormalized(nil, fast, 0)
		if !ok {
			t.Fatalf("expected fast path ok=true for %q", fast)
		}
		want := tok.appendV3(nil, Normalize(fast), 0)
		if len(got) != len(want) {
			t.Fatalf("%q: len %d != %d", fast, len(got), len(want))
		}
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("%q: ID %d: %d != %d", fast, i, got[i], want[i])
			}
		}
	}
	// Cached combining mark (\u0301, BoundaryBefore==false) must still fall back when !hasSpace.
	if _, ok := tok.appendV3IfNormalized(nil, "e\u0301", 0); ok {
		t.Fatal("expected fast path ok=false for e\\u0301 even when \\u0301 is cached")
	}
	if got, want := tok.Encode("e\u0301"), tok.Encode("é"); len(got) != len(want) || got[0] != want[0] {
		t.Fatalf("e\\u0301 encoded as %v, want %v", got, want)
	}
}
