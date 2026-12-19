package native

import (
	"errors"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/iamaber/banglatok/tokenizer"
)

func packIDs(rows [][]int) ([]uint32, []uint32) {
	lengths := make([]uint32, len(rows))
	var flat []uint32
	for i, row := range rows {
		lengths[i] = uint32(len(row))
		for _, id := range row {
			flat = append(flat, uint32(id))
		}
	}
	return flat, lengths
}

func decodeTexts(t *testing.T, r *Registry, handle uint64, rows [][]int, skipSpecial bool, threads int) ([]string, error) {
	t.Helper()
	flat, lengths := packIDs(rows)
	batch, err := r.DecodeBatch(handle, flat, lengths, skipSpecial, threads)
	if err != nil {
		return nil, err
	}
	out := make([]byte, batch.Size())
	batch.Write(out, lengths)
	decoded := make([]string, len(rows))
	pos := 0
	for i, n := range lengths {
		decoded[i] = string(out[pos : pos+int(n)])
		pos += int(n)
	}
	if pos != len(out) {
		t.Fatalf("wrote %d bytes, rows consumed %d", len(out), pos)
	}
	return decoded, nil
}

func TestDecodeBatchRoundTripAndParallel(t *testing.T) {
	for name, model := range testModels(t) {
		r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
		texts := mixedBatch()
		rows := make([][]int, len(texts))
		withSpecial := make([][]int, len(texts))
		want := make([]string, len(texts))
		for i, text := range texts {
			ids := model.Encode(text)
			rows[i] = ids
			withSpecial[i] = append(append([]int{bosID}, ids...), eosID, 0)
			want[i] = tokenizer.Normalize(text)
		}
		for _, threads := range []int{1, 4} {
			got, err := decodeTexts(t, r, 1, rows, false, threads)
			if err != nil || !slices.Equal(got, want) {
				t.Fatalf("%s threads=%d: err=%v mismatch", name, threads, err)
			}
			gotSkip, err := decodeTexts(t, r, 1, withSpecial, true, threads)
			if err != nil || !slices.Equal(gotSkip, want) {
				t.Fatalf("%s skipSpecial threads=%d: err=%v mismatch", name, threads, err)
			}
		}
	}
}

func TestDecodeBatchErrors(t *testing.T) {
	_, model := loadTestModel(t, "bpe")
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	if _, err := decodeTexts(t, r, 1, [][]int{{0}}, false, 1); !errors.Is(err, tokenizer.ErrInvalidTokenID) {
		t.Fatalf("reserved ID: %v", err)
	}
	if _, err := decodeTexts(t, r, 1, [][]int{{model.VocabSize()}}, true, 1); !errors.Is(err, tokenizer.ErrInvalidTokenID) {
		t.Fatalf("out-of-range ID: %v", err)
	}
	if _, err := decodeTexts(t, r, 1, [][]int{{tokenizer.ByteOffset + 0xff}}, false, 1); !errors.Is(err, tokenizer.ErrInvalidUTF8) {
		t.Fatalf("invalid UTF-8: %v", err)
	}
	if _, err := r.DecodeBatch(1, []uint32{36}, []uint32{2}, false, 1); !errors.Is(err, ErrBatchLengths) {
		t.Fatalf("bad lengths: %v", err)
	}
	if _, err := r.DecodeBatch(2, nil, nil, false, 1); err == nil || err.Error() != "unknown or closed tokenizer handle" {
		t.Fatalf("closed handle: %v", err)
	}
	got, err := decodeTexts(t, r, 1, nil, false, 1)
	if err != nil || len(got) != 0 {
		t.Fatalf("empty batch: %v %v", got, err)
	}
	got, err = decodeTexts(t, r, 1, [][]int{{}, {0, 2, 3}}, true, 1)
	if err != nil || !slices.Equal(got, []string{"", ""}) {
		t.Fatalf("empty rows: %q %v", got, err)
	}
}

func TestDecodeBatchConcurrent(t *testing.T) {
	model := bundledModel(t)
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	texts := mixedBatch()
	rows := make([][]int, len(texts))
	want := make([]string, len(texts))
	for i, text := range texts {
		rows[i] = model.Encode(text)
		want[i] = tokenizer.Normalize(text)
	}
	var wg sync.WaitGroup
	for worker := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, err := decodeTexts(t, r, 1, rows, false, worker+1)
			if err != nil || !slices.Equal(got, want) {
				t.Errorf("worker %d: err=%v mismatch", worker, err)
			}
		}()
	}
	wg.Wait()
}

func TestCountBatchMatchesEncode(t *testing.T) {
	model := bundledModel(t)
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	texts := mixedBatch()
	for _, threads := range []int{1, 4} {
		text, lengths := byteLengths(texts)
		if err := r.CountBatch(1, text, lengths, threads); err != nil {
			t.Fatal(err)
		}
		for i, s := range texts {
			if want := uint32(len(model.Encode(s))); lengths[i] != want {
				t.Fatalf("threads=%d row %d: %d != %d", threads, i, lengths[i], want)
			}
		}
	}
	if err := r.CountBatch(1, "ab", []uint32{1}, 1); !errors.Is(err, ErrBatchLengths) {
		t.Fatalf("bad lengths: %v", err)
	}
	if err := r.CountBatch(2, "", nil, 1); err == nil {
		t.Fatal("expected error for unknown handle")
	}
}

func TestDecodeBatchEnforcesByteBudgetBeforeAlloc(t *testing.T) {
	piece := strings.Repeat("a", 4096)
	model, err := tokenizer.New(tokenizer.Model{
		Version:       1,
		Algorithm:     "unigram",
		Normalization: tokenizer.Normalization,
		Pieces:        []tokenizer.Piece{{Text: piece, Score: 0}},
	})
	if err != nil {
		t.Fatal(err)
	}
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	// ~2.4 MiB of packed IDs referencing a 4 KiB piece would expand to ~2.4 GiB.
	const count = 600_000
	ids := make([]uint32, count)
	for i := range ids {
		ids[i] = tokenizer.PieceOffset
	}
	if _, err := r.DecodeBatch(1, ids, []uint32{count}, false, 1); !errors.Is(err, ErrBatchSize) {
		t.Fatalf("single huge row: got %v, want ErrBatchSize", err)
	}
	if _, err := r.DecodeBatch(1, ids, []uint32{300_000, 300_000}, false, 2); !errors.Is(err, ErrBatchSize) {
		t.Fatalf("multi-row budget: got %v, want ErrBatchSize", err)
	}
}

func TestDecodeBatchDoesNotHoardSpeculativeBudget(t *testing.T) {
	// Include a huge piece so MaxDecodedBytesPerID() is 1 MiB while the rows
	// themselves decode to 1 byte per ID. Total worst-case is 8 GiB (> 2 GiB),
	// whereas real decoded size is only 8 KiB.
	model, err := tokenizer.New(tokenizer.Model{
		Version:       1,
		Algorithm:     "unigram",
		Normalization: tokenizer.Normalization,
		Pieces: []tokenizer.Piece{
			{Text: strings.Repeat("a", 1<<20), Score: 0},
			{Text: "b", Score: -1},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	r := &Registry{models: map[uint64]*tokenizer.Tokenizer{1: model}}
	const nrows = 8
	const rowLen = 1000
	rows := make([][]int, nrows)
	want := make([]string, nrows)
	for i := range rows {
		row := make([]int, rowLen)
		for j := range row {
			row[j] = tokenizer.PieceOffset + 1
		}
		rows[i] = row
		want[i] = strings.Repeat("b", rowLen)
	}
	for _, threads := range []int{1, 4, 8} {
		got, err := decodeTexts(t, r, 1, rows, false, threads)
		if err != nil {
			t.Fatalf("threads=%d: speculative worst-case falsely rejected valid 8 KiB batch: %v", threads, err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("threads=%d: decoded output mismatch", threads)
		}
	}

	// Exact boundary test with tight budget across many small rows & workers.
	smallRows := make([][]int, 256)
	for i := range smallRows {
		row := make([]int, 32)
		for j := range row {
			row[j] = tokenizer.PieceOffset + 1
		}
		smallRows[i] = row
	}
	// Add a trailing row of only special tokens (0 decoded bytes when skipped).
	smallRows = append(smallRows, []int{0, bosID, eosID})
	flat, lengths := packIDs(smallRows)
	const exactBytes = 256 * 32
	for _, threads := range []int{1, 4, 8} {
		b, err := decodeBatch(model, flat, lengths, true, threads, exactBytes)
		if err != nil {
			t.Fatalf("threads=%d exact budget %d: got %v, want nil", threads, exactBytes, err)
		}
		if b.Size() != exactBytes {
			b.Release()
			t.Fatalf("threads=%d exact budget: size=%d want %d", threads, b.Size(), exactBytes)
		}
		b.Release()

		if _, err := decodeBatch(model, flat, lengths, true, threads, exactBytes-1); !errors.Is(err, ErrBatchSize) {
			t.Fatalf("threads=%d over budget by 1: got %v, want ErrBatchSize", threads, err)
		}
	}
}
