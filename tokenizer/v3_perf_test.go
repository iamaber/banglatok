package tokenizer

import (
	"bufio"
	"encoding/json"
	"math"
	"os"
	"reflect"
	"strings"
	"testing"
	"unsafe"
)

func TestWordSlotSizeAndHashSpaced(t *testing.T) {
	if sz := unsafe.Sizeof(wordSlot{}); sz != 16 {
		t.Fatalf("wordSlot size = %d, want 16", sz)
	}
	if sz := unsafe.Sizeof(mergeSlot32{}); sz != 8 {
		t.Fatalf("mergeSlot32 size = %d, want 8", sz)
	}
	words := []string{
		" a", " ab", " abc", " abcd", " abcdefg", " abcdefgh",
		" abcdefghijklmno", " abcdefghijklmnop", " abcdefghijklmnopq",
		" " + strings.Repeat("x", 31), " " + strings.Repeat("x", 32), " " + strings.Repeat("x", 33),
		" বাংলা", " বাংলাদেশের", " আমি", "।", " ।", " 🙂",
	}
	ids := make([]uint32, len(words))
	ends := make([]uint32, len(words))
	for i := range words {
		ids[i] = uint32(PieceOffset + i)
		ends[i] = uint32(i + 1)
	}
	c := newWordCache(words, ids, ends)
	for _, full := range words {
		if full[0] != ' ' {
			continue
		}
		tok := full[1:]
		if got, want := c.hashSpaced(tok), c.hash(full); got != want {
			t.Fatalf("hashSpaced(%q) = %x, want %x", tok, got, want)
		}
		s1 := c.find(full)
		s2 := c.findSpaced(tok)
		if s1 == nil || s1 != s2 {
			t.Fatalf("findSpaced(%q) = %v, want %v", tok, s2, s1)
		}
	}
	// Check every length 0..64 for hashSpaced == hash(" " + tok).
	alpha := strings.Repeat("aক0!", 20)
	for n := 0; n <= 64; n++ {
		tok := alpha[:n]
		if got, want := c.hashSpaced(tok), c.hash(" "+tok); got != want {
			t.Fatalf("len=%d: hashSpaced = %x, want %x", n, got, want)
		}
	}
}

func TestCompactAndWideMergeTable(t *testing.T) {
	small := newMergeTable(16, 65536, 65535)
	if len(small.slots32) == 0 || len(small.slots) != 0 {
		t.Fatalf("expected compact slots32 for 65536/65535")
	}
	wideVocab := newMergeTable(16, 65537, 100)
	if len(wideVocab.slots32) != 0 || len(wideVocab.slots) == 0 {
		t.Fatalf("expected 64-bit slots for vocab > 65536")
	}
	wideMerges := newMergeTable(16, 1000, 65536)
	if len(wideMerges.slots32) != 0 || len(wideMerges.slots) == 0 {
		t.Fatalf("expected 64-bit slots for merges > 65535")
	}
	for _, tbl := range []*mergeTable{&small, &wideVocab, &wideMerges} {
		k1 := pairKey(PieceOffset+1, PieceOffset+2)
		v1 := uint64(0)<<32 | uint64(PieceOffset+3)
		k2 := pairKey(PieceOffset+3, PieceOffset+4)
		v2 := uint64(1)<<32 | uint64(PieceOffset+5)
		if !tbl.insert(k1, v1) || !tbl.insert(k2, v2) {
			t.Fatal("insert failed")
		}
		if tbl.insert(k1, v1) {
			t.Fatal("duplicate insert succeeded")
		}
		if got := tbl.find(k1); got != v1 {
			t.Fatalf("find(k1) = %x, want %x", got, v1)
		}
		if got := tbl.find(k2); got != v2 {
			t.Fatalf("find(k2) = %x, want %x", got, v2)
		}
		if got := tbl.find(pairKey(PieceOffset+9, PieceOffset+10)); got != noMerge {
			t.Fatalf("find(miss) = %x, want noMerge", got)
		}
		seq := []int{PieceOffset + 1, PieceOffset + 2, PieceOffset + 4}
		got := applyBPETable(seq, 0, tbl)
		if want := []int{PieceOffset + 5}; !reflect.DeepEqual(got, want) {
			t.Fatalf("applyBPETable = %v, want %v", got, want)
		}
	}
}

// TestStage2BarrierFixedPoint verifies Stage-2 barrier closure even when a
// higher-rank Stage-2 merge produces an existing piece that feeds into a
// lower-rank Stage-2 merge (requiring fixed-point propagation beyond 1 pass).
func TestStage2BarrierFixedPoint(t *testing.T) {
	// Pieces:
	// 0:" ", 1:"a", 2:"b", 3:"w", 4:"x",
	// 5:" a", 6:" b", 7:" w", 8:" x",
	// 9:" a b" (created in Stage-1 or Stage-2),
	// 10:" w a b", 11:" w a b x"
	// Stage-1 merges (0..4):
	//   0: " " + "a" -> " a" (5)
	//   1: " " + "b" -> " b" (6)
	//   2: " " + "w" -> " w" (7)
	//   3: " " + "x" -> " x" (8)
	//   4: " a" + " b" -> " a b" (9)  [so piece 9 is already available before Stage-2]
	// Stage-2 merges (5..7):
	//   5: " w" (7) + " a b" (9) -> " w a b" (10)
	//   6: " a" (5) + " b" (6) -> " a b" (9)      [higher rank creates piece 9!]
	//   7: " w a b" (10) + " x" (8) -> " w a b x" (11)
	m := Model{
		Version:       3,
		Algorithm:     "bpe",
		Normalization: Normalization,
		PreTokenizer:  PreTokenizerUnicodeV1,
		Stage1Merges:  5,
		Pieces: []Piece{
			{" ", 0}, {"a", 0}, {"b", 0}, {"w", 0}, {"x", 0},
			{" a", 0}, {" b", 0}, {" w", 0}, {" x", 0},
			{" a b", 0}, {" w a b", 0}, {" w a b x", 0},
		},
		Merges: []Merge{
			{0, 1, 5}, {0, 2, 6}, {0, 3, 7}, {0, 4, 8}, {5, 6, 9},
			{7, 9, 10}, {5, 6, 9}, {10, 8, 11},
		},
	}
	tok, err := New(m)
	if err != nil {
		t.Fatal(err)
	}
	text := "w a b x w a b x"
	got := tok.Encode(text)
	// Reference: Stage-1 per chunk, then full-slice Stage-2 without barriers.
	var ref []int
	PreTokenize(m.PreTokenizer, text, func(hasSpace bool, chunk string) {
		if hasSpace {
			ref = tok.appendBPESpaced(ref, chunk)
		} else {
			ref = tok.appendBPEChunk(ref, chunk)
		}
	})
	ref = applyBPETable(ref, 0, &tok.stage2Ranks)
	if !reflect.DeepEqual(got, ref) {
		t.Fatalf("fixed-point Stage-2 mismatch: got %v, want %v", got, ref)
	}
	if len(got) != 2 || got[0] != PieceOffset+11 || got[1] != PieceOffset+11 {
		t.Fatalf("expected full merge to [271, 271], got %v", got)
	}
	for lim := 1; lim <= len(ref)+2; lim++ {
		want := ref
		if len(want) > lim {
			want = want[:lim]
		}
		if g := tok.AppendEncodeLimit(nil, text, lim); !reflect.DeepEqual(g, want) {
			t.Fatalf("limit=%d: got %v, want %v", lim, g, want)
		}
	}
}

func TestV3FastPathAndLimitEdgeCases(t *testing.T) {
	tok, err := Load(bundledModels[0])
	if err != nil {
		t.Skip(err)
	}
	cases := []string{
		"",
		" ",
		"   ",
		" আমি বাংলায় গান গাই। ",
		"আমি  বাংলায়\tগান\nগাই।",
		"e\u0301 cafe\u0301",
		"a\u0301 b\u0301",
		"don's\u0301 test",
		"don're\u0301 test",
		"don't\u00a0stop",
		"don't they're I'm we've you'll it's I'd",
		"12345 ১২৩৪৫ 123\u09be meetingটা 500টাকা",
		"ক\u09c7\u09be ড\u09bc\u09be",
		"x" + strings.Repeat("\u09be", 31) + " ",
		"ক" + strings.Repeat("\u09be", 31),
		"বাংলা\xffইংরেজি",
		"বাংলা\xe0\xa6",
		"বাংলা\xe0\xa6 ইংরেজি",
		"中文 العربية हिन्दी বাংলা",
		"meetingা test",
		"a\x00b",
	}
	for _, text := range cases {
		want := tok.appendV3(nil, Normalize(text), 0)
		got := tok.Encode(text)
		if !reflect.DeepEqual(got, want) && len(got)+len(want) > 0 {
			t.Fatalf("Encode(%+q):\n got: %v\nwant: %v", text, got, want)
		}
		// Check rollback preserves caller prefix in dst.
		prefix := []int{1, 2}
		gotPrefixed := tok.AppendEncode(append([]int(nil), prefix...), text)
		wantPrefixed := append(append([]int(nil), prefix...), want...)
		if !reflect.DeepEqual(gotPrefixed, wantPrefixed) {
			t.Fatalf("AppendEncode prefix(%+q): got %v, want %v", text, gotPrefixed, wantPrefixed)
		}
		// Check AppendEncodeLimit for every limit 1..len(want)+2.
		for lim := 1; lim <= len(want)+2; lim++ {
			wantLim := want
			if len(wantLim) > lim {
				wantLim = wantLim[:lim]
			}
			gotLim := tok.AppendEncodeLimit(nil, text, lim)
			if !reflect.DeepEqual(gotLim, wantLim) && len(gotLim)+len(wantLim) > 0 {
				t.Fatalf("AppendEncodeLimit(%+q, %d):\n got: %v\nwant: %v", text, lim, gotLim, wantLim)
			}
		}
		// Round-trip Decode and AppendDecode.
		dec, err := tok.Decode(got)
		if err != nil || dec != Normalize(text) {
			t.Fatalf("Decode(%+q): %q, %v (want %q)", text, dec, err, Normalize(text))
		}
		u32 := make([]uint32, len(got))
		for i, id := range got {
			u32[i] = uint32(id)
		}
		abuf, err := tok.AppendDecode(nil, u32, false)
		if err != nil || string(abuf) != Normalize(text) {
			t.Fatalf("AppendDecode(%+q): %q, %v (want %q)", text, string(abuf), err, Normalize(text))
		}
	}
}

func TestDecodeFastPathEdgeCases(t *testing.T) {
	tok, err := Load(bundledModels[0])
	if err != nil {
		t.Skip(err)
	}
	// Leading special tokens + leading space byte or piece.
	spaceByte := uint32(ByteOffset + ' ')
	aByte := uint32(ByteOffset + 'a')
	for _, tc := range []struct {
		name        string
		ids         []uint32
		skipSpecial bool
		want        string
		wantErr     bool
	}{
		{"empty", nil, true, "", false},
		{"only_special", []uint32{1, 2}, true, "", false},
		{"special_then_space_a", []uint32{1, spaceByte, aByte}, true, "a", false},
		{"double_space_bytes", []uint32{spaceByte, spaceByte}, false, " ", false},
		{"no_leading_space", []uint32{aByte, spaceByte, aByte}, false, "a a", false},
		{"valid_multibyte_fallback", []uint32{ByteOffset + 0xF0, ByteOffset + 0x9F, ByteOffset + 0x9A, ByteOffset + 0x80}, false, "🚀", false},
		{"invalid_utf8_byte", []uint32{spaceByte, ByteOffset + 0xFF}, false, "", true},
		{"invalid_truncated_utf8", []uint32{ByteOffset + 0xE0, ByteOffset + 0xA6}, false, "", true},
		{"reserved_without_skip", []uint32{1, aByte}, false, "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tok.AppendDecode([]byte("pre:"), tc.ids, tc.skipSpecial)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %q", string(got))
				}
				if string(got) != "pre:" {
					t.Fatalf("error did not restore dst: %q", string(got))
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if string(got) != "pre:"+tc.want {
				t.Fatalf("got %q, want %q", string(got), "pre:"+tc.want)
			}
			if !tc.skipSpecial {
				ints := make([]int, len(tc.ids))
				for i, id := range tc.ids {
					ints[i] = int(id)
				}
				s, err := tok.Decode(ints)
				if err != nil || s != tc.want {
					t.Fatalf("Decode = %q, %v; want %q", s, err, tc.want)
				}
			}
		})
	}
}

func TestValidationFullEquivalence(t *testing.T) {
	corpusPath := os.Getenv("BNTOK_CORPUS")
	if corpusPath == "" {
		for _, cand := range []string{"../data/processed/validation.jsonl", "/Users/abir/Repos/banglatok/data/processed/validation.jsonl"} {
			if _, err := os.Stat(cand); err == nil {
				corpusPath = cand
				break
			}
		}
	}
	if corpusPath == "" {
		t.Skip("validation.jsonl not found; set BNTOK_CORPUS")
	}
	tok, err := Load(bundledModels[0])
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(corpusPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	// Reference full v3 encoder: Normalize + PreTokenize + appendBPE + full-slice Stage-2.
	refEncode := func(text string) []int {
		norm := Normalize(text)
		if len(norm) == 0 {
			return nil
		}
		var out []int
		PreTokenize(tok.model.PreTokenizer, norm, func(hasSpace bool, chunk string) {
			if hasSpace {
				out = tok.appendBPESpaced(out, chunk)
			} else {
				out = tok.appendBPEChunk(out, chunk)
			}
		})
		if tok.model.Stage1Merges > 0 {
			out = applyBPETable(out, 0, &tok.stage2Ranks)
		}
		return out
	}

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 65536), 16*1024*1024)
	var ids []int
	var u32 []uint32
	var decBuf []byte
	var sampleNorm []string
	count := 0
	for scanner.Scan() {
		var record struct {
			Text string `json:"text"`
		}
		if err := json.Unmarshal(scanner.Bytes(), &record); err != nil {
			t.Fatal(err)
		}
		// Check raw text equivalence and normalized text equivalence.
		norm := Normalize(record.Text)
		want := refEncode(record.Text)
		ids = tok.AppendEncode(ids[:0], record.Text)
		if !reflect.DeepEqual(ids, want) && len(ids)+len(want) > 0 {
			t.Fatalf("record %d raw mismatch:\n got len=%d\nwant len=%d", count, len(ids), len(want))
		}
		ids = tok.AppendEncode(ids[:0], norm)
		if !reflect.DeepEqual(ids, want) && len(ids)+len(want) > 0 {
			t.Fatalf("record %d norm mismatch:\n got len=%d\nwant len=%d", count, len(ids), len(want))
		}
		u32 = u32[:0]
		for _, id := range ids {
			u32 = append(u32, uint32(id))
		}
		decBuf, err = tok.AppendDecode(decBuf[:0], u32, false)
		if err != nil || string(decBuf) != norm {
			t.Fatalf("record %d AppendDecode mismatch: err=%v", count, err)
		}
		if len(sampleNorm) < 500 && len(norm) > 0 {
			sampleNorm = append(sampleNorm, norm)
		}
		count++
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	if count == 0 {
		t.Fatal("empty corpus")
	}

	// Long concatenated document: verify exact AppendEncodeLimit for EVERY limit 1..128.
	longDoc := strings.Join(sampleNorm, " ")
	full := tok.Encode(longDoc)
	if len(full) < 200 {
		t.Fatalf("longDoc too short: %d tokens", len(full))
	}
	for lim := 1; lim <= 128; lim++ {
		got := tok.AppendEncodeLimit(nil, longDoc, lim)
		if !reflect.DeepEqual(got, full[:lim]) {
			t.Fatalf("longDoc limit=%d mismatch", lim)
		}
	}
	t.Logf("verified %d validation texts and longDoc (%d bytes, %d tokens) limits 1..128", count, len(longDoc), len(full))
}

func FuzzV3EncodeMatchesNormalizeFirst(f *testing.F) {
	corpusTexts := []string{
		"আমি বাংলায় গান গাই।",
		"ami banglay gaan gai! don't stop.",
		"খুব ভালো ছিল, আবার কিনবো।",
		"500টাকা deliveryটা ১২৩৪৫!",
	}
	buildSuper := func(mode string) *Tokenizer {
		counts := map[string]float64{}
		for _, text := range corpusTexts {
			PreTokenize(mode, Normalize(text), func(hasSpace bool, tok string) {
				if hasSpace {
					counts[" "+tok]++
				} else {
					counts[tok]++
				}
			})
		}
		stage1, err := TrainBPEv3(counts, mode, PieceOffset+90, 12, nil)
		if err != nil {
			f.Fatal(err)
		}
		tok1, err := New(stage1)
		if err != nil {
			f.Fatal(err)
		}
		var seqs []WeightedTokens
		for _, text := range corpusTexts {
			var p []int
			for _, id := range tok1.Encode(text) {
				if id >= PieceOffset {
					p = append(p, id-PieceOffset)
				}
			}
			if len(p) >= 2 {
				seqs = append(seqs, WeightedTokens{IDs: p, Weight: 1})
			}
		}
		super, err := TrainSuperBPEStage2(stage1, seqs, PieceOffset+105, 24, mode == PreTokenizerUnicodeV1, nil)
		if err != nil {
			f.Fatal(err)
		}
		super.CacheWords = []string{" বাংলায়", " banglay", "া", "́"}
		b, err := json.Marshal(super)
		if err != nil {
			f.Fatal(err)
		}
		tok, _, _, err := loadJSON(b)
		if err != nil {
			f.Fatal(err)
		}
		return tok
	}
	toks := []*Tokenizer{buildSuper(PreTokenizerUnicodeV1), buildSuper(PreTokenizerLeadSpace)}
	for _, s := range []string{
		"", " ", "আমি বাংলায় গান গাই।", "don's\u0301", "don're\u0301",
		"a\u0301 b", "123\u09be", "ক\u09c7\u09be", "  a  b\tc ", "\xff বাংলা",
		"x" + strings.Repeat("\u09be", 31) + " ",
	} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, text string) {
		for _, tok := range toks {
			want := tok.appendV3(nil, Normalize(text), 0)
			if got := tok.Encode(text); !reflect.DeepEqual(got, want) && len(got)+len(want) > 0 {
				t.Fatalf("mode=%s %+q: %v, want %v", tok.model.PreTokenizer, text, got, want)
			}
			for _, limit := range []int{1, 2, 3, 5, 11, 64, math.MaxInt} {
				expected := want
				if len(expected) > limit {
					expected = expected[:limit]
				}
				if got := tok.AppendEncodeLimit(nil, text, limit); !reflect.DeepEqual(got, expected) && len(got)+len(expected) > 0 {
					t.Fatalf("mode=%s limit=%d %+q: %v, want %v", tok.model.PreTokenizer, limit, text, got, expected)
				}
			}
		}
	})
}

func BenchmarkLongMax64(b *testing.B) {
	tok, texts, _ := loadValidation(b)
	longDoc := strings.Join(texts[:min(500, len(texts))], " ")
	var ids []int
	b.ReportAllocs()
	b.SetBytes(int64(len(longDoc)))
	for b.Loop() {
		ids = tok.AppendEncodeLimit(ids[:0], longDoc, 64)
	}
}

func BenchmarkValidationAppendDecode(b *testing.B) {
	tok, texts, bytes := loadValidation(b)
	encoded := make([][]uint32, len(texts))
	var tmp []int
	for i, text := range texts {
		tmp = tok.AppendEncode(tmp[:0], text)
		row := make([]uint32, len(tmp))
		for j, id := range tmp {
			row[j] = uint32(id)
		}
		encoded[i] = row
	}
	var dst []byte
	b.ReportAllocs()
	b.SetBytes(bytes)
	for b.Loop() {
		for _, row := range encoded {
			var err error
			dst, err = tok.AppendDecode(dst[:0], row, false)
			if err != nil {
				b.Fatal(err)
			}
		}
	}
}
