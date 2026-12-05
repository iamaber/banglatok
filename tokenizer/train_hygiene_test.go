package tokenizer

import (
	"math"
	"math/rand"
	"strings"
	"testing"
	"unicode/utf8"
)

// referenceUnigramExpectation is the unoptimized per-word-allocating baseline
// used to assert bit-for-bit identical EM E-step outputs.
func referenceUnigramExpectation(t *Tokenizer, words []word) ([]float64, float64) {
	pieces := t.model.Pieces
	expected := make([]float64, len(pieces))
	loss := 0.0
	for _, w := range words {
		alpha := make([]float64, len(w.text)+1)
		beta := make([]float64, len(alpha))
		for i := range alpha {
			alpha[i] = math.Inf(-1)
			beta[i] = math.Inf(-1)
		}
		alpha[0] = 0
		beta[len(w.text)] = 0
		for i := range w.text {
			t.matches(w.text, i, func(end, id int) { alpha[end] = logAdd(alpha[end], alpha[i]+pieces[id].Score) })
		}
		for i := len(w.text) - 1; i >= 0; i-- {
			if !utf8.RuneStart(w.text[i]) {
				continue
			}
			t.matches(w.text, i, func(end, id int) { beta[i] = logAdd(beta[i], pieces[id].Score+beta[end]) })
		}
		z := alpha[len(w.text)]
		loss -= w.count * z
		for i := range w.text {
			t.matches(w.text, i, func(end, id int) { expected[id] += w.count * math.Exp(alpha[i]+pieces[id].Score+beta[end]-z) })
		}
	}
	return expected, loss
}

func referenceAppendUnigramSample(t *Tokenizer, ids []int, s string, alpha float64, rng *rand.Rand) []int {
	beta := make([]float64, len(s)+1)
	for i := len(s) - 1; i >= 0; i-- {
		beta[i] = unigramByteFallbackScore*alpha + beta[i+1]
		t.matches(s, i, func(end, id int) { beta[i] = logAdd(beta[i], t.model.Pieces[id].Score*alpha+beta[end]) })
	}
	for i := 0; i < len(s); {
		type choice struct {
			end, id     int
			probability float64
		}
		choices := []choice{{i + 1, ByteOffset + int(s[i]), math.Exp(unigramByteFallbackScore*alpha + beta[i+1] - beta[i])}}
		t.matches(s, i, func(end, id int) {
			choices = append(choices, choice{end, PieceOffset + id, math.Exp(t.model.Pieces[id].Score*alpha + beta[end] - beta[i])})
		})
		u := rng.Float64()
		selected := choices[len(choices)-1]
		for _, c := range choices {
			u -= c.probability
			if u <= 0 {
				selected = c
				break
			}
		}
		ids = append(ids, selected.id)
		i = selected.end
	}
	return ids
}

func unigramHygieneFixture(tb testing.TB) (*Tokenizer, []word) {
	tb.Helper()
	counts := map[string]float64{
		"আমি":                      12.5,
		"বাংলা":                    18.25,
		"বাংলাদেশ":                 9.75,
		"বাংলাদেশের":               6.5,
		"ভাষায়":                   5.0,
		"কথা":                      11.0,
		"বলি":                      10.0,
		"ভালোবাসি":                 7.25,
		"অনুসন্ধান":                4.5,
		"বিশ্ববিদ্যালয়":           3.75,
		"সংবিধান":                  4.25,
		"পরিবেশন":                  3.5,
		"bangla":                   15.0,
		"bangladesh":               8.5,
		"tokenizer":                9.0,
		"tokenization":             4.0,
		"deterministic":            3.25,
		"optimization":             2.75,
		"bhalo":                    14.0,
		"bhalobashi":               6.0,
		"kemon":                    7.5,
		"acho":                     8.0,
		strings.Repeat("বাংলা", 6): 1.5, // 90 bytes (> 64-byte stack threshold)
	}
	input, valid := prepareTrainingInput(counts)
	if !valid {
		tb.Fatal("invalid fixture counts")
	}
	m, err := Train(counts, TrainConfig{
		VocabSize:     PieceOffset + 90,
		SeedSize:      PieceOffset + 180,
		MaxPieceRunes: 6,
		EMIterations:  2,
	})
	if err != nil {
		tb.Fatalf("train unigram fixture: %v", err)
	}
	tok, err := New(m)
	if err != nil {
		tb.Fatalf("new tokenizer: %v", err)
	}
	return tok, input.words
}

func TestUnigramExpectationBitExact(t *testing.T) {
	tok, words := unigramHygieneFixture(t)

	for _, tc := range []struct {
		name  string
		words []word
	}{
		{"all_words_including_long", words},
		{"short_words_only", words[:len(words)-1]},
		{"empty_corpus", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wantExp, wantLoss := referenceUnigramExpectation(tok, tc.words)
			gotExp, gotLoss := tok.unigramExpectation(tc.words)

			if math.Float64bits(gotLoss) != math.Float64bits(wantLoss) {
				t.Fatalf("loss mismatch: got %.17g (%x), want %.17g (%x)",
					gotLoss, math.Float64bits(gotLoss), wantLoss, math.Float64bits(wantLoss))
			}
			if len(gotExp) != len(wantExp) {
				t.Fatalf("expected len %d, want %d", len(gotExp), len(wantExp))
			}
			for i := range wantExp {
				if math.Float64bits(gotExp[i]) != math.Float64bits(wantExp[i]) {
					t.Fatalf("expected[%d] (%q) mismatch: got %.17g (%x), want %.17g (%x)",
						i, tok.model.Pieces[i].Text, gotExp[i], math.Float64bits(gotExp[i]), wantExp[i], math.Float64bits(wantExp[i]))
				}
			}
		})
	}
}

func TestUnigramSampleExact(t *testing.T) {
	tok, words := unigramHygieneFixture(t)
	samples := make([]string, 0, len(words)+2)
	for _, w := range words {
		samples = append(samples, w.text)
	}
	samples = append(samples, "unknown-emoji-\U0001F600", strings.Repeat("a", 80))

	for seed := int64(1); seed <= 5; seed++ {
		rngGot := rand.New(rand.NewSource(seed))
		rngWant := rand.New(rand.NewSource(seed))
		for _, s := range samples {
			got := tok.appendUnigramSample(nil, s, 0.5, rngGot)
			want := referenceAppendUnigramSample(tok, nil, s, 0.5, rngWant)
			if len(got) != len(want) {
				t.Fatalf("seed=%d word=%q: len got=%d want=%d", seed, s, len(got), len(want))
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("seed=%d word=%q idx=%d: got=%d want=%d", seed, s, i, got[i], want[i])
				}
			}
		}
	}

	// Exercise the >32-choice overflow path in appendUnigramSample.
	pieces := make([]Piece, 0, 40)
	for n := 1; n <= 40; n++ {
		pieces = append(pieces, Piece{Text: strings.Repeat("a", n), Score: -float64(n) * 0.1})
	}
	denseTok, err := New(Model{Version: 1, Algorithm: "unigram", Normalization: Normalization, Pieces: pieces})
	if err != nil {
		t.Fatalf("new dense tokenizer: %v", err)
	}
	input := strings.Repeat("a", 45)
	for seed := int64(1); seed <= 5; seed++ {
		got := denseTok.appendUnigramSample(nil, input, 0.7, rand.New(rand.NewSource(seed)))
		want := referenceAppendUnigramSample(denseTok, nil, input, 0.7, rand.New(rand.NewSource(seed)))
		if len(got) != len(want) {
			t.Fatalf("dense seed=%d: len got=%d want=%d", seed, len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("dense seed=%d idx=%d: got=%d want=%d", seed, i, got[i], want[i])
			}
		}
	}
}

func TestUnigramExpectationLowAllocs(t *testing.T) {
	tok, words := unigramHygieneFixture(t)
	// Replicate words to simulate a real corpus; allocations must stay O(1) not O(len(words)).
	many := make([]word, 0, len(words)*20)
	for range 20 {
		many = append(many, words...)
	}
	allocs := testing.AllocsPerRun(10, func() {
		_, _ = tok.unigramExpectation(many)
	})
	if allocs > 3 {
		t.Fatalf("unigramExpectation allocated %.1f times for %d words, want <= 3", allocs, len(many))
	}
}

func BenchmarkUnigramExpectation(b *testing.B) {
	tok, words := unigramHygieneFixture(b)
	many := make([]word, 0, len(words)*20)
	for range 20 {
		many = append(many, words...)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		_, _ = tok.unigramExpectation(many)
	}
}

func BenchmarkUnigramSample(b *testing.B) {
	tok, words := unigramHygieneFixture(b)
	rng := rand.New(rand.NewSource(42))
	buf := make([]int, 0, 256)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		for _, w := range words {
			buf = tok.appendUnigramSample(buf[:0], w.text, 0.5, rng)
		}
	}
}

func BenchmarkUnigramNew(b *testing.B) {
	m := readModel(b, "../src/banglatok/data/demo-unigram.json")
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if _, err := New(m); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkUnigramEncode(b *testing.B) {
	tok, err := Load("../src/banglatok/data/demo-unigram.json")
	if err != nil {
		b.Fatal(err)
	}
	const text = "আমি বাংলায় গান গাই। ami banglay gaan gai! আমার সোনার বাংলা।"
	buf := make([]int, 0, 128)
	b.ReportAllocs()
	b.SetBytes(int64(len(text)))
	b.ResetTimer()
	for b.Loop() {
		buf = tok.AppendEncode(buf[:0], text)
	}
}

func TestUnigramFlatTrieAndDecodeLimit(t *testing.T) {
	tok, err := Load("../src/banglatok/data/demo-unigram.json")
	if err != nil {
		t.Fatal(err)
	}
	samples := []string{
		"",
		"আমি বাংলায় গান গাই।",
		"ami banglay gaan gai!",
		"বাংলাদেশ আমার ভালোবাসা 😀",
	}
	for _, s := range samples {
		ids := tok.Encode(s)
		want, err := tok.Decode(ids)
		if err != nil {
			t.Fatalf("Decode(%q): %v", s, err)
		}
		u32 := make([]uint32, len(ids))
		for i, id := range ids {
			u32[i] = uint32(id)
		}
		got, err := tok.AppendDecodeLimit(nil, u32, false, len(want))
		if err != nil || string(got) != want {
			t.Fatalf("AppendDecodeLimit exact(%q): got=%q err=%v want=%q", s, got, err, want)
		}
		if len(want) > 0 {
			if _, err := tok.AppendDecodeLimit(nil, u32, false, len(want)-1); err != ErrDecodeSize {
				t.Fatalf("AppendDecodeLimit under(%q): got err=%v want ErrDecodeSize", s, err)
			}
		}
	}
}
