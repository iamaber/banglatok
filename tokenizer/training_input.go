package tokenizer

import (
	"maps"
	"math"
	"slices"
	"strings"
)

type word struct {
	text  string
	count float64
}

type trainingInput struct {
	words      []word
	characters map[string]bool
}

func prepareTrainingInput(counts map[string]float64) (trainingInput, bool) {
	return collectTrainingInput(counts, func(s string) string { return s })
}

func prepareV3TrainingInput(counts map[string]float64) (trainingInput, bool) {
	return collectTrainingInput(counts, func(s string) string { return strings.TrimPrefix(s, " ") })
}

func collectTrainingInput(counts map[string]float64, wordPart func(string) string) (trainingInput, bool) {
	input := trainingInput{words: make([]word, 0, len(counts)), characters: map[string]bool{}}
	for _, s := range sortedKeys(counts) {
		f, w := counts[s], wordPart(s)
		if f <= 0 || math.IsNaN(f) || math.IsInf(f, 0) || w == "" || strings.Contains(w, " ") || w != Normalize(w) {
			return trainingInput{}, false
		}
		input.words = append(input.words, word{s, f})
		for _, r := range s {
			input.characters[string(r)] = true
		}
	}
	return input, true
}

func (input trainingInput) alphabet() []string {
	return sortedKeys(input.characters)
}

func sortedKeys[V any](m map[string]V) []string {
	keys := slices.AppendSeq(make([]string, 0, len(m)), maps.Keys(m))
	slices.Sort(keys)
	return keys
}
