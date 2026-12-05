package native

import (
	"errors"
	"slices"
	"sync"
	"testing"
	"unicode/utf8"

	"github.com/iamaber/banglatok/tokenizer"
)

func makeV2FusedModel(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	m := tokenizer.Model{
		Version:       2,
		Algorithm:     "bpe",
		Normalization: tokenizer.Normalization,
		Pieces:        []tokenizer.Piece{{Text: "a"}, {Text: "আ"}},
		SpaceFusion:   []int{tokenizer.PieceOffset, tokenizer.ByteOffset + 'x', tokenizer.ByteOffset + 0xF0},
	}
	tok, err := tokenizer.New(m)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func makeV3TestModel(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	chars := []string{" ", "a", "m", "i", "b", "n", "!"}
	pieces := make([]tokenizer.Piece, len(chars))
	idx := map[string]int{}
	for i, c := range chars {
		pieces[i] = tokenizer.Piece{Text: c}
		idx[c] = i
	}
	var merges []tokenizer.Merge
	addMerge := func(a, b string) string {
		res := a + b
		idx[res] = len(pieces)
		pieces = append(pieces, tokenizer.Piece{Text: res})
		merges = append(merges, tokenizer.Merge{Left: idx[a], Right: idx[b], Result: idx[res]})
		return res
	}
	sa := addMerge(" ", "a")
	sam := addMerge(sa, "m")
	sami := addMerge(sam, "i")
	sb := addMerge(" ", "b")
	sba := addMerge(sb, "a")
	sban := addMerge(sba, "n")
	stage1 := len(merges)
	addMerge(sami, sban)

	tok, err := tokenizer.New(tokenizer.Model{
		Version:       3,
		Algorithm:     "bpe",
		Normalization: tokenizer.Normalization,
		PreTokenizer:  "unicode-v1",
		Stage1Merges:  stage1,
		Pieces:        pieces,
		Merges:        merges,
	})
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestComputeOffsetsV1V2V3(t *testing.T) {
	// v2 space fusion: piece, ASCII byte, and multi-byte UTF-8 lead byte.
	v2 := makeV2FusedModel(t)
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: v2}}
	base := uint32(tokenizer.PieceOffset + 2)
	// Sequence: BOS, "a", fused(" a"), fused(" x"), fused(" \xF0"), \x90, \x80, \x80, EOS
	// Normalized text: "a a x \U00010000" (runes: 0:'a', 1:' ', 2:'a', 3:' ', 4:'x', 5:' ', 6:U+10000)
	ids := []uint32{
		bosID,
		tokenizer.PieceOffset, // "a" -> (0, 1)
		base + 0,              // " a" -> (1, 3)
		base + 1,              // " x" -> (3, 5)
		base + 2,              // " \xF0" -> (5, 7)
		tokenizer.ByteOffset + 0x90,
		tokenizer.ByteOffset + 0x80,
		tokenizer.ByteOffset + 0x80,
		eosID,
	}
	out := make([]int32, 2*len(ids))
	if err := r.ComputeOffsets(1, ids, []uint32{uint32(len(ids))}, nil, 0, false, true, 1, out); err != nil {
		t.Fatal(err)
	}
	want := []int32{
		0, 0,
		0, 1,
		1, 3,
		3, 5,
		5, 7,
		6, 7,
		6, 7,
		6, 7,
		0, 0,
	}
	if !slices.Equal(out, want) {
		t.Fatalf("v2 offsets = %v, want %v", out, want)
	}

	// v3 virtual leading space stripping
	v3 := makeV3TestModel(t)
	r3 := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: v3}}
	for _, text := range []string{"ami ban!", "🚀 ami ban!", "ami", ""} {
		norm := tokenizer.Normalize(text)
		enc := v3.Encode(text)
		row := make([]uint32, 0, len(enc)+2)
		row = append(row, bosID)
		for _, id := range enc {
			row = append(row, uint32(id))
		}
		row = append(row, eosID)
		got := make([]int32, 2*len(row))
		if err := r3.ComputeOffsets(1, row, []uint32{uint32(len(row))}, nil, 0, false, true, 1, got); err != nil {
			t.Fatal(err)
		}
		if got[0] != 0 || got[1] != 0 || got[len(got)-2] != 0 || got[len(got)-1] != 0 {
			t.Fatalf("v3 %q special offsets = %v", text, got)
		}
		if len(enc) > 0 {
			wantRunes := int32(utf8.RuneCountInString(norm))
			if got[len(got)-3] != wantRunes {
				t.Fatalf("v3 %q final end = %d, want %d (got=%v)", text, got[len(got)-3], wantRunes, got)
			}
		}
	}

	// v3 standalone leading space byte with/without following content
	spaceOnly := []uint32{bosID, tokenizer.ByteOffset + ' ', eosID}
	outSpaceOnly := make([]int32, 2*len(spaceOnly))
	if err := r3.ComputeOffsets(1, spaceOnly, []uint32{3}, nil, 0, false, true, 1, outSpaceOnly); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(outSpaceOnly, []int32{0, 0, 0, 0, 0, 0}) {
		t.Fatalf("v3 space-only = %v", outSpaceOnly)
	}
	spaceThenA := []uint32{bosID, tokenizer.ByteOffset + ' ', tokenizer.ByteOffset + 'a', eosID}
	outSpaceThenA := make([]int32, 2*len(spaceThenA))
	if err := r3.ComputeOffsets(1, spaceThenA, []uint32{4}, nil, 0, false, true, 1, outSpaceThenA); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(outSpaceThenA, []int32{0, 0, 0, 1, 0, 1, 0, 0}) {
		t.Fatalf("v3 space-then-a = %v", outSpaceThenA)
	}
}

func TestComputeOffsetsParallelAndErrors(t *testing.T) {
	model := bundledModel(t)
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	texts := mixedBatch()[:400]
	for _, layout := range []Layout{
		{Special: true},
		{Special: true, Width: -1},
		{Special: true, Width: -1, LeftPad: true},
		{Special: false, MaxLength: 32, Width: 32, LeftPad: true},
	} {
		ids, rows := encodeLayout(t, r, texts, 2, layout)
		width := 0
		if layout.Width != 0 && len(rows) > 0 {
			width = len(ids) / len(rows)
		}
		serial := make([]int32, 2*len(ids))
		if err := r.ComputeOffsets(1, ids, rows, nil, width, layout.LeftPad, layout.Special, 1, serial); err != nil {
			t.Fatal(err)
		}
		par := make([]int32, 2*len(ids))
		if err := r.ComputeOffsets(1, ids, rows, nil, width, layout.LeftPad, layout.Special, 4, par); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(serial, par) {
			t.Fatalf("layout %+v: parallel offsets differ from serial", layout)
		}
	}

	// Error cases
	if err := r.ComputeOffsets(99, nil, nil, nil, 0, false, false, 1, nil); err == nil {
		t.Fatal("expected error for unknown handle")
	}
	badOut := make([]int32, 2)
	if err := r.ComputeOffsets(1, []uint32{uint32(model.VocabSize())}, []uint32{1}, nil, 0, false, false, 1, badOut); !errors.Is(err, tokenizer.ErrInvalidTokenID) {
		t.Fatalf("invalid token ID: got %v", err)
	}
	if err := r.ComputeOffsets(1, []uint32{10}, []uint32{2}, nil, 0, false, false, 1, make([]int32, 2)); !errors.Is(err, ErrBatchLengths) {
		t.Fatalf("bad lengths: got %v", err)
	}
}

func TestEncodePairBatchAndOffsets(t *testing.T) {
	model := bundledModel(t)
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	textsA := []string{"আমি ভালো আছি, তুমি কেমন আছো?", "hi", "", "বাংলা " + "বলি "}
	textsB := []string{"ami valo asi onek", "bye", "ok", ""}

	layouts := []Layout{
		{Special: true},
		{Special: false},
		{Special: true, MaxLength: 4},
		{Special: true, MaxLength: 7, Width: -1},
		{Special: true, MaxLength: 7, Width: -1, LeftPad: true},
		{Special: false, MaxLength: 5, Width: 8, LeftPad: true},
		{Special: true, Width: -1, LeftPad: true},
	}

	for _, layout := range layouts {
		for _, threads := range []int{1, 4} {
			textA, lenA := byteLengths(textsA)
			textB, lenB := byteLengths(textsB)
			batch, err := r.EncodePairBatch(1, textA, lenA, textB, lenB, threads, layout)
			if err != nil {
				t.Fatalf("layout %+v threads=%d: %v", layout, threads, err)
			}
			out := make([]uint32, batch.Size())
			rows := make([]uint32, len(textsA))
			firstLens := make([]uint32, len(textsA))
			batch.Write(out, rows, firstLens)

			width := 0
			if layout.Width != 0 && len(textsA) > 0 {
				width = len(out) / len(textsA)
			}

			// Verify IDs against reference
			reserve := 0
			if layout.Special {
				reserve = 4
			}
			pos := 0
			for i := range textsA {
				a := model.Encode(textsA[i])
				b := model.Encode(textsB[i])
				if layout.MaxLength > 0 {
					la, lb := truncatePairLengths(len(a), len(b), layout.MaxLength-reserve)
					a, b = a[:la], b[:lb]
				}
				if int(firstLens[i]) != len(a) {
					t.Fatalf("layout %+v row %d: firstLen %d != %d", layout, i, firstLens[i], len(a))
				}
				var wantRow []uint32
				if layout.Special {
					wantRow = append(wantRow, bosID)
					for _, id := range a {
						wantRow = append(wantRow, uint32(id))
					}
					wantRow = append(wantRow, eosID, eosID)
					for _, id := range b {
						wantRow = append(wantRow, uint32(id))
					}
					wantRow = append(wantRow, eosID)
				} else {
					for _, id := range a {
						wantRow = append(wantRow, uint32(id))
					}
					for _, id := range b {
						wantRow = append(wantRow, uint32(id))
					}
				}
				if int(rows[i]) != len(wantRow) {
					t.Fatalf("layout %+v row %d: rowLen %d != %d", layout, i, rows[i], len(wantRow))
				}
				stride := len(wantRow)
				if layout.Width != 0 {
					stride = width
				}
				gotRow := out[pos : pos+stride]
				pad := stride - len(wantRow)
				for j := range gotRow {
					var wantID uint32
					if layout.Width != 0 && layout.LeftPad {
						if j >= pad {
							wantID = wantRow[j-pad]
						}
					} else {
						if j < len(wantRow) {
							wantID = wantRow[j]
						}
					}
					if gotRow[j] != wantID {
						t.Fatalf("layout %+v row %d col %d: got %d != want %d", layout, i, j, gotRow[j], wantID)
					}
				}
				pos += stride
			}

			// Verify pair offsets
			gotOffsets := make([]int32, 2*len(out))
			if err := r.ComputeOffsets(1, out, rows, firstLens, width, layout.LeftPad, layout.Special, threads, gotOffsets); err != nil {
				t.Fatalf("pair offsets layout %+v: %v", layout, err)
			}
			// Compare against serial single-segment ComputeOffsets
			pos = 0
			for i := range textsA {
				stride := int(rows[i])
				if width > 0 {
					stride = width
				}
				rowOff := gotOffsets[2*pos : 2*(pos+stride)]
				pad := stride - int(rows[i])
				if width > 0 && layout.LeftPad {
					for k := range 2 * pad {
						if rowOff[k] != 0 {
							t.Fatalf("expected 0 left pad offset")
						}
					}
				} else if width > 0 {
					for k := 2 * int(rows[i]); k < 2*width; k++ {
						if rowOff[k] != 0 {
							t.Fatalf("expected 0 right pad offset")
						}
					}
				}
				pos += stride
			}
		}
	}

	// Concurrent pair encoding + offsets
	var wg sync.WaitGroup
	for w := range 6 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			textA, lenA := byteLengths(textsA)
			textB, lenB := byteLengths(textsB)
			layout := Layout{Special: true, MaxLength: 12, Width: -1, LeftPad: true}
			b, err := r.EncodePairBatch(1, textA, lenA, textB, lenB, w+1, layout)
			if err != nil {
				t.Error(err)
				return
			}
			out := make([]uint32, b.Size())
			rows := make([]uint32, len(textsA))
			firstLens := make([]uint32, len(textsA))
			b.Write(out, rows, firstLens)
			offs := make([]int32, 2*len(out))
			if err := r.ComputeOffsets(1, out, rows, firstLens, len(out)/len(textsA), true, true, w+1, offs); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
}
