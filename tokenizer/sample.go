package tokenizer

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
)

// Sample draws a Unigram segmentation from P(segmentation)^alpha, with Encode's byte fallback.
func (t *Tokenizer) Sample(text string, alpha float64, rng *rand.Rand) ([]int, error) {
	if t.model.Algorithm != "unigram" || rng == nil || alpha <= 0 || math.IsNaN(alpha) || math.IsInf(alpha, 0) {
		return nil, fmt.Errorf("sampling requires Unigram, positive finite alpha and an RNG")
	}
	var ids []int
	for n, s := range strings.Split(Normalize(text), " ") {
		if n > 0 {
			ids = append(ids, ByteOffset+32)
		}
		ids = t.appendUnigramSample(ids, s, alpha, rng)
	}
	return ids, nil
}
