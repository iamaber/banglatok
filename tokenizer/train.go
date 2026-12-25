package tokenizer

import (
	"fmt"
	"io"
	"math"
	"sort"
)

type TrainConfig struct {
	VocabSize     int
	SeedSize      int
	MaxPieceRunes int
	EMIterations  int
	Log           io.Writer
}

// Train fits a Unigram language model with forward-backward EM and iterative
// expected-count pruning. This is not SentencePiece's loss-based pruning recipe,
// so the project does not advertise its JSON models as SentencePiece compatible.
// Counts may be fractional, which permits a documented sentence-weighted mixture.
func Train(counts map[string]float64, c TrainConfig) (Model, error) {
	if c.VocabSize <= PieceOffset || c.SeedSize < c.VocabSize || c.MaxPieceRunes < 1 || c.EMIterations < 1 {
		return Model{}, fmt.Errorf("invalid training configuration")
	}
	input, valid := prepareTrainingInput(counts)
	if !valid {
		return Model{}, fmt.Errorf("invalid training word")
	}
	words, chars := input.words, input.characters
	if len(words) == 0 {
		return Model{}, fmt.Errorf("empty training corpus")
	}
	seeds := seedCounts(words, c.MaxPieceRunes)
	if len(seeds) < c.VocabSize-PieceOffset {
		return Model{}, fmt.Errorf("only %d candidate pieces: insufficient corpus for vocabulary %d", len(seeds), c.VocabSize)
	}
	target := c.VocabSize - PieceOffset
	if len(chars) > target {
		return Model{}, fmt.Errorf("vocabulary too small for %d characters and %d reserved IDs", len(chars), PieceOffset)
	}
	pieces := make([]Piece, 0, len(seeds))
	for s, f := range seeds {
		pieces = append(pieces, Piece{s, f})
	}
	pieces = prunePieces(pieces, chars, c.SeedSize-PieceOffset)
	normalize := func() {
		total := 0.0
		for _, p := range pieces {
			total += math.Max(p.Score, 1e-12)
		}
		for i := range pieces {
			pieces[i].Score = math.Log(math.Max(pieces[i].Score, 1e-12) / total)
		}
	}
	normalize()
	for round := 0; ; round++ {
		m := Model{Version: 1, Algorithm: "unigram", Normalization: Normalization, Pieces: pieces}
		t, err := New(m)
		if err != nil {
			return Model{}, err
		}
		var expected []float64
		for iteration := 0; iteration < c.EMIterations; iteration++ {
			var loss float64
			expected, loss = t.unigramExpectation(words)
			for i := range pieces {
				pieces[i].Score = expected[i]
			}
			normalize()
			for i := range pieces {
				t.model.Pieces[i].Score = pieces[i].Score
			}
			if c.Log != nil {
				fmt.Fprintf(c.Log, "round=%d em=%d pieces=%d negative_log_likelihood=%.3f\n", round, iteration, len(pieces), loss)
			}
		}
		if len(pieces) <= target {
			break
		}
		for i := range pieces {
			pieces[i].Score = expected[i]
		}
		n := max(target, int(float64(len(pieces))*0.8))
		pieces = prunePieces(pieces, chars, n)
		normalize()
	}
	return Model{Version: 1, Algorithm: "unigram", Normalization: Normalization, Pieces: pieces}, nil
}

// seedCounts returns the weighted count of every substring of up to maxRunes
// runes. The keys share the words' memory.
func seedCounts(words []word, maxRunes int) map[string]float64 {
	seeds := map[string]float64{}
	var bounds []int // byte offset of each rune, then the word's length
	for _, w := range words {
		bounds = bounds[:0]
		for i := range w.text {
			bounds = append(bounds, i)
		}
		bounds = append(bounds, len(w.text))
		for i := range len(bounds) - 1 {
			for n := 1; n <= maxRunes && i+n < len(bounds); n++ {
				seeds[w.text[bounds[i]:bounds[i+n]]] += w.count
			}
		}
	}
	return seeds
}

// prunePieces keeps every mandatory piece plus the highest-scoring others, up to
// n pieces in all, and returns them sorted by text. n must be at least the
// number of mandatory pieces. It reorders and reuses pieces.
func prunePieces(pieces []Piece, mandatory map[string]bool, n int) []Piece {
	kept := 0
	for i, p := range pieces {
		if mandatory[p.Text] {
			pieces[kept], pieces[i] = p, pieces[kept]
			kept++
		}
	}
	rest := pieces[kept:]
	sort.Slice(rest, func(i, j int) bool {
		if rest[i].Score != rest[j].Score {
			return rest[i].Score > rest[j].Score
		}
		return rest[i].Text < rest[j].Text
	})
	pieces = pieces[:min(n, len(pieces))]
	sort.Slice(pieces, func(i, j int) bool { return pieces[i].Text < pieces[j].Text })
	return pieces
}
