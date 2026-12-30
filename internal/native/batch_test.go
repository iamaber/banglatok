package native

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/iamaber/banglatok/tokenizer"
)

func byteLengths(texts []string) (string, []uint32) {
	lengths := make([]uint32, len(texts))
	for i, text := range texts {
		lengths[i] = uint32(len(text))
	}
	return strings.Join(texts, ""), lengths
}

func shape(batch [][]int, layout Layout) (rows [][]int, width int) {
	reserve := 0
	if layout.Special {
		reserve = 2
	}
	for _, ids := range batch {
		if layout.MaxLength > 0 && len(ids) > layout.MaxLength-reserve {
			ids = ids[:layout.MaxLength-reserve]
		}
		if layout.Special {
			ids = append(append([]int{bosID}, ids...), eosID)
		}
		rows = append(rows, ids)
		width = max(width, len(ids))
	}
	if layout.Width > 0 {
		width = layout.Width
	}
	return rows, width
}

func encodeLayout(t *testing.T, r *Registry, texts []string, threads int, layout Layout) ([]uint32, []uint32) {
	t.Helper()
	text, lengths := byteLengths(texts)
	batch, err := r.EncodeBatch(1, text, lengths, threads, layout)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]uint32, batch.Size())
	batch.Write(out, lengths)
	return out, lengths
}

func TestEncodeBatchLayouts(t *testing.T) {
	layouts := []Layout{
		{},
		{Special: true},
		{MaxLength: 1},
		{MaxLength: 2, Special: true},
		{MaxLength: 7, Special: true, Width: -1},
		{MaxLength: 7, Special: true, Width: -1, LeftPad: true},
		{MaxLength: 7, Width: 9},
		{MaxLength: 7, Width: 9, LeftPad: true},
		{MaxLength: 300, Special: true, Width: 300},
		{Width: -1},
		{Special: true, Width: -1},
		{Special: true, Width: -1, LeftPad: true},
	}
	for name, model := range testModels(t) {
		r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
		for _, texts := range [][]string{nil, {""}, {"", "", ""}, {"ab"}, mixedBatch()[:200], mixedBatch()[:1000]} {
			var encoded [][]int
			for _, text := range texts {
				encoded = append(encoded, model.Encode(text))
			}
			for _, layout := range layouts {
				want, width := shape(encoded, layout)
				for _, threads := range []int{1, 4} {
					t.Run(fmt.Sprintf("%s/%d/%+v/%d", name, len(texts), layout, threads), func(t *testing.T) {
						out, rows := encodeLayout(t, r, texts, threads, layout)
						offset := 0
						for i, ids := range want {
							if int(rows[i]) != len(ids) {
								t.Fatalf("row %d length %d, want %d", i, rows[i], len(ids))
							}
							n := len(ids)
							if layout.Width != 0 {
								n = width
							}
							got := out[offset : offset+n]
							pad := 0
							if layout.Width != 0 && layout.LeftPad {
								pad = n - len(ids)
							}
							for j := range got {
								id := 0
								if j >= pad && j-pad < len(ids) {
									id = ids[j-pad]
								}
								if got[j] != uint32(id) {
									t.Fatalf("row %d ID %d: %d != %d", i, j, got[j], id)
								}
							}
							offset += n
						}
						if offset != len(out) {
							t.Fatalf("wrote %d IDs, rows use %d", len(out), offset)
						}
					})
				}
			}
		}
	}
}

func TestEncodeBatchErrors(t *testing.T) {
	_, model := loadTestModel(t, "bpe")
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	for _, c := range []struct {
		text    string
		lengths []uint32
	}{
		{"ab", []uint32{1}},
		{"ab", []uint32{3}},
		{"ab", []uint32{1, 0, 2}},
		{"", []uint32{1}},
		{"আ", []uint32{2}},
		{"a", nil},
	} {
		if _, err := r.EncodeBatch(1, c.text, c.lengths, 1, Layout{}); !errors.Is(err, ErrBatchLengths) {
			t.Fatalf("%q %v: %v", c.text, c.lengths, err)
		}
	}
	for _, layout := range []Layout{
		{MaxLength: -1}, {MaxLength: 1, Special: true}, {Width: -2},
		{Width: 3}, {Width: 3, MaxLength: 4},
	} {
		if _, err := r.EncodeBatch(1, "ab", []uint32{2}, 1, layout); !errors.Is(err, ErrLayout) {
			t.Fatalf("%+v: %v", layout, err)
		}
	}
	if _, err := r.EncodeBatch(1, "ab", []uint32{1, 1}, 1, Layout{MaxLength: 1 << 30, Width: 1 << 30}); !errors.Is(err, ErrBatchSize) {
		t.Fatalf("oversized padding: %v", err)
	}
	if _, err := r.EncodeBatch(2, "", nil, 1, Layout{}); err == nil || err.Error() != "unknown or closed tokenizer handle" {
		t.Fatalf("closed handle: %v", err)
	}
	batch, err := r.EncodeBatch(1, "", nil, 1, Layout{})
	if err != nil || batch.Size() != 0 {
		t.Fatal(batch, err)
	}
	batch.Write(nil, nil)
}

func TestSplitBytes(t *testing.T) {
	texts := []string{"", "a", "আমি", "🙂x", "", "a\x00b"}
	text, lengths := byteLengths(texts)
	got, ok := splitBytes(text, lengths)
	if !ok || !slices.Equal(got, texts) {
		t.Fatalf("%q %v", got, ok)
	}
}

func TestEncodeBatchConcurrent(t *testing.T) {
	model := bundledModel(t)
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	texts := mixedBatch()
	layout := Layout{MaxLength: 64, Special: true, Width: -1}
	want, _ := encodeLayout(t, r, texts, 1, layout)
	var workers sync.WaitGroup
	for worker := range 8 {
		workers.Add(1)
		go func() {
			defer workers.Done()
			text, lengths := byteLengths(texts)
			batch, err := r.EncodeBatch(1, text, lengths, worker+1, layout)
			if err != nil {
				t.Error(err)
				return
			}
			out := make([]uint32, batch.Size())
			batch.Write(out, lengths)
			if !slices.Equal(out, want) {
				t.Errorf("worker %d: result differs", worker)
			}
		}()
	}
	workers.Wait()
}

func TestWidenBatch(t *testing.T) {
	ids := []uint32{2, 7, 0, 2, 3, 0}
	rows := []uint32{2, 3}
	for _, c := range []struct {
		leftPad bool
		mask    []int64
	}{
		{false, []int64{1, 1, 0, 1, 1, 1}},
		{true, []int64{0, 1, 1, 1, 1, 1}},
	} {
		out, mask := make([]int64, len(ids)), []int64{9, 9, 9, 9, 9, 9}
		if err := WidenBatch(ids, rows, 3, c.leftPad, 1, out, mask); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out, []int64{2, 7, 0, 2, 3, 0}) || !slices.Equal(mask, c.mask) {
			t.Fatalf("leftPad=%v: ids %v mask %v", c.leftPad, out, mask)
		}
	}
	if err := WidenBatch(nil, []uint32{0, 0}, 0, false, 1, nil, nil); err != nil {
		t.Fatal(err)
	}
	out := make([]int64, len(ids))
	if err := WidenBatch(ids, rows, 2, false, 1, out, out); !errors.Is(err, ErrLayout) {
		t.Fatalf("wrong width: %v", err)
	}
	if err := WidenBatch(ids, []uint32{2, 4}, 3, false, 1, out, out); !errors.Is(err, ErrBatchLengths) {
		t.Fatalf("row longer than width: %v", err)
	}
}

func TestLargeBatchesMatchAcrossWorkers(t *testing.T) {
	_, model := loadTestModel(t, "bpe")
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	text, lengths := byteLengths(mixedBatch()[:2000])
	for _, layout := range []Layout{{Special: true}, {Special: true, Width: -1, LeftPad: true}} {
		var want [3][]uint32
		for _, threads := range []int{1, 8} {
			rows, first := slices.Clone(lengths), slices.Clone(lengths)
			batch, err := r.EncodePairBatch(1, text, rows, text, first, threads, layout)
			if err != nil {
				t.Fatal(err)
			}
			if batch.Size() < minRowsParallelIDs {
				t.Fatalf("%d IDs do not reach the parallel path", batch.Size())
			}
			out := make([]uint32, batch.Size())
			batch.Write(out, rows, first)
			got := [3][]uint32{out, rows, first}
			if threads == 1 {
				want = got
				continue
			}
			for i := range want {
				if !slices.Equal(got[i], want[i]) {
					t.Fatalf("layout %+v: output %d differs across workers", layout, i)
				}
			}
			if layout.Width == 0 {
				continue
			}
			width := len(out) / len(rows)
			wide, mask := make([]int64, len(out)), make([]int64, len(out))
			if err := WidenBatch(out, rows, width, layout.LeftPad, threads, wide, mask); err != nil {
				t.Fatal(err)
			}
			for i, id := range out {
				bit := int64(0)
				if pad := width - int(rows[i/width]); i%width >= pad {
					bit = 1
				}
				if wide[i] != int64(id) || mask[i] != bit {
					t.Fatalf("ID %d: widened %d mask %d, want %d mask %d", i, wide[i], mask[i], id, bit)
				}
			}
		}
	}
}

func TestEncodePairBatchTieBreak(t *testing.T) {
	checkPair := func(t *testing.T, r *Registry, model *tokenizer.Tokenizer, a, b []string, layout Layout) {
		t.Helper()
		textA, lenA := byteLengths(a)
		textB, lenB := byteLengths(b)
		rows, first := slices.Clone(lenA), slices.Clone(lenB)
		batch, err := r.EncodePairBatch(1, textA, rows, textB, first, 2, layout)
		if err != nil {
			t.Fatal(err)
		}
		got := make([]uint32, batch.Size())
		batch.Write(got, rows, first)

		reserve := layout.controls(true)
		budget := layout.MaxLength - reserve
		width := layout.Width
		if width == -1 {
			for i := range a {
				la, lb := truncatePairLengths(len(model.Encode(a[i])), len(model.Encode(b[i])), budget)
				width = max(width, la+lb+reserve)
			}
		}
		pos := 0
		for i := range a {
			idsA, idsB := model.Encode(a[i]), model.Encode(b[i])
			la, lb := truncatePairLengths(len(idsA), len(idsB), budget)
			if int(first[i]) != la {
				t.Fatalf("row %d (max=%d special=%v): first=%d, want %d (full %d vs %d)", i, layout.MaxLength, layout.Special, first[i], la, len(idsA), len(idsB))
			}
			var wantRow []uint32
			if layout.Special {
				wantRow = append(wantRow, bosID)
			}
			for _, id := range idsA[:la] {
				wantRow = append(wantRow, uint32(id))
			}
			if layout.Special {
				wantRow = append(wantRow, eosID, eosID)
			}
			for _, id := range idsB[:lb] {
				wantRow = append(wantRow, uint32(id))
			}
			if layout.Special {
				wantRow = append(wantRow, eosID)
			}
			if int(rows[i]) != len(wantRow) {
				t.Fatalf("row %d: len=%d, want %d", i, rows[i], len(wantRow))
			}
			n := len(wantRow)
			if layout.Width != 0 {
				n = width
			}
			gotRow := got[pos : pos+n]
			pos += n
			pad := 0
			if layout.Width != 0 && layout.LeftPad {
				pad = n - len(wantRow)
			}
			for j, id := range gotRow {
				var want uint32
				if j >= pad && j-pad < len(wantRow) {
					want = wantRow[j-pad]
				}
				if id != want {
					t.Fatalf("row %d id %d: got %d, want %d", i, j, id, want)
				}
			}
		}
	}

	base := strings.Repeat("আমি বাংলায় গান গাই এবং প্রতিদিন ", 20)
	longSameRatio := strings.Repeat(base, 3)
	manyIDsShortBytes := strings.Repeat("a! ", 80)
	fewerIDsMoreBytes := strings.Repeat("বাংলায় ", 50)
	unnormA := strings.ReplaceAll(base, "য", "\u09df")
	unnormB := strings.ReplaceAll(base, "য", "য\u09bc") + "।"
	noSpace := strings.ReplaceAll(base, " ", "")

	pairs := [][2]string{
		{base, base},
		{base, base + "।"},
		{base + "।", base},
		{base, longSameRatio},
		{longSameRatio, base},
		{manyIDsShortBytes, fewerIDsMoreBytes},
		{fewerIDsMoreBytes, manyIDsShortBytes},
		{unnormA, unnormB},
		{unnormB, unnormA},
		{noSpace, noSpace + "ক"},
		{noSpace + "ক", noSpace},
		{"", base},
		{base, ""},
	}
	a := make([]string, len(pairs))
	b := make([]string, len(pairs))
	for i, p := range pairs {
		a[i], b[i] = p[0], p[1]
	}

	models := testModels(t)
	models["v2"] = makeV2FusedModel(t)
	models["v3"] = makeV3TestModel(t)
	layouts := []Layout{
		{MaxLength: 11, Special: true},
		{MaxLength: 12, Special: true},
		{MaxLength: 7, Special: false},
		{MaxLength: 8, Special: false},
		{MaxLength: 11, Special: true, Width: -1},
		{MaxLength: 11, Special: true, Width: 15, LeftPad: true},
		{MaxLength: 33, Special: true, Width: -1, LeftPad: true},
	}
	for name, model := range models {
		r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
		for _, layout := range layouts {
			t.Run(fmt.Sprintf("%s/max=%d/sp=%v/w=%d/lp=%v", name, layout.MaxLength, layout.Special, layout.Width, layout.LeftPad), func(t *testing.T) {
				checkPair(t, r, model, a, b, layout)
			})
		}
	}
}
