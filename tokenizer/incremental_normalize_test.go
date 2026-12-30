package tokenizer

import (
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// referenceEncode normalizes the whole text first, with exact NFC, and never uses a fast path.
func referenceEncode(tok *Tokenizer, text string) (string, []int) {
	norm := strings.Join(strings.Fields(nfcExact(strings.ToValidUTF8(text, "\uFFFD"))), " ")
	if tok.model.Version == 3 {
		return norm, tok.appendV3(nil, norm, 0)
	}
	ids, _ := tok.appendNormalized(nil, 0, norm, new([]viterbiState), 0)
	return norm, ids
}

func precomposeNukta(s string) string {
	return strings.NewReplacer("\u09a1\u09bc", "\u09dc", "\u09a2\u09bc", "\u09dd", "\u09af\u09bc", "\u09df").Replace(s)
}

func TestIncrementalNormalizeMatchesFullNormalize(t *testing.T) {
	leadspace, err := TrainBPEv3(map[string]float64{" আমি": 9, " বাংলায়": 7, " গান": 5, "ami": 4, " bangla": 3}, PreTokenizerLeadSpace, PieceOffset+36, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	leadspace.CacheWords = []string{" আমি", " গান"}
	fused := smallBPE(t)
	fused.Version, fused.SpaceFusion = 2, []int{PieceOffset, ByteOffset + 0xf0}
	paths := map[string]string{
		"58k": bundledModels[0], "28k": bundledModels[1], "unigram": "../src/banglatok/data/demo-unigram.json",
		"leadspace": writeCompiledModel(t, leadspace), "v1": writeCompiledModel(t, smallBPE(t)), "v2": writeCompiledModel(t, fused),
	}
	common := []string{
		" ", " ", " ", " ", "\n", "\t", "\r", "\v", "\u00a0", "\u0085", "\u2003", "\u2028", "\u3000",
		"\u09dc", "\u09dd", "\u09df", "\u09af\u09bc", "\u09bc", "\u09c7", "\u09be", "\u09d7", "\u09cd", "\u200d",
		"আমি", " বাংলায়", "।", ",", "2", "২", "'", "'s", "'re", "s", "e", "K", "\u212a", " don't", " meeting",
		"\u0301", "\u0323", "\u0344", "e\u0301", "é", "\u1100", "\u1161", "\u11a8", "\uac00", "今天", "😀", "\U00011131", "\U00011127",
		"\xff", "\xe0\xa6", "\xe0", "\x80",
	}
	for name, path := range paths {
		tok, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}
		words := slices.Clone(common)
		for _, m := range tok.Merges()[tok.Stage1Merges():] {
			words = append(words, precomposeNukta(tok.piece(m.Left)+tok.piece(m.Right)))
		}
		rng := rand.New(rand.NewPCG(1, 2))
		for range 3000 {
			var b strings.Builder
			for range 1 + rng.IntN(1+rng.IntN(80)) {
				if rng.IntN(2) == 0 {
					b.WriteString(common[rng.IntN(len(common))])
				} else {
					b.WriteString(words[rng.IntN(len(words))])
				}
			}
			text := b.String()
			norm, want := referenceEncode(tok, text)
			if got := Normalize(text); got != norm {
				t.Fatalf("Normalize(%+q) = %+q, want %+q", text, got, norm)
			}
			for _, limit := range []int{0, 1, 2, 1 + rng.IntN(8), 1 + rng.IntN(len(want)+1), len(want)} {
				expected := want
				if limit > 0 {
					expected = want[:min(limit, len(want))]
				}
				if got := tok.AppendEncodeLimit([]int{7}, text, limit); got[0] != 7 || !slices.Equal(got[1:], expected) {
					t.Fatalf("%s limit=%d %+q:\n got %v\nwant 7 + %v", name, limit, text, got, expected)
				}
			}
		}
	}
}

// Every Stage-2 merge whose text needs normalizing leaves an island open where the slow path stops.
func TestStage2IslandSurvivesNormalizedRun(t *testing.T) {
	for _, path := range bundledModels {
		tok, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}
		merged := 0
		for _, m := range tok.Merges()[tok.Stage1Merges():] {
			piece := tok.piece(m.Result)
			raw := precomposeNukta(piece)
			if raw == piece {
				continue
			}
			for _, text := range []string{raw, raw + " ", raw + "\u00a0", "ami" + raw, raw + " ami" + raw, piece + " \u09df" + raw} {
				_, want := referenceEncode(tok, text)
				if slices.Contains(want, PieceOffset+m.Result) {
					merged++
				}
				for limit := range len(want) + 1 {
					expected := want
					if limit > 0 {
						expected = want[:limit]
					}
					if got := tok.AppendEncodeLimit(nil, text, limit); !slices.Equal(got, expected) {
						t.Fatalf("limit=%d %+q:\n got %v\nwant %v", limit, text, got, expected)
					}
				}
			}
		}
		if merged == 0 {
			t.Fatalf("%s: no Stage-2 merge was exercised", path)
		}
	}
}
