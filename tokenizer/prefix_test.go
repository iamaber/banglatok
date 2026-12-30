package tokenizer

import (
	"slices"
	"testing"
)

// Every cut before ASCII whitespace that is reported final must give the IDs of the whole text.
func TestAppendEncodePrefixFinal(t *testing.T) {
	leadspace, err := TrainBPEv3(map[string]float64{" আমি": 9, " বাংলায়": 7, " গান": 5, "ami": 4, " bangla": 3, " boli": 3}, PreTokenizerLeadSpace, PieceOffset+36, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	fused := smallBPE(t)
	fused.Version, fused.SpaceFusion = 2, []int{PieceOffset, ByteOffset + 0xf0}
	models := map[string]*Tokenizer{"58k": loadBundled58k(t), "unigram": testModel(t)}
	for name, m := range map[string]Model{"leadspace": leadspace, "v1": smallBPE(t), "v2": fused} {
		if models[name], err = New(m); err != nil {
			t.Fatal(err)
		}
	}
	texts := append(restartTexts(),
		"এই বই থেকে আমরা অনেক কিছু জানতে পারি এবং তা সবার কাজে লাগে",
		"সম\u09df এই বই থেকে আমরা অনেক কিছু জানতে পারি এবং তা সবার কাজে লাগে",
		"in the end of the day it is one of the best",
		"ami \u0301b \u09be ক\n\u09bc x\t\u0301y",
	)
	for name, tok := range models {
		settled, misleading := 0, 0
		for _, text := range texts {
			want := tok.Encode(text)
			for cut := range len(text) {
				if b := text[cut]; b != ' ' && (b < '\t' || b > '\r') {
					continue
				}
				for limit := 1; limit <= len(want)+1; limit++ {
					got, final := tok.AppendEncodePrefix([]int{7, 8}, text[:cut], limit)
					same := len(want) >= limit && slices.Equal(got[2:], want[:limit])
					switch {
					case final && !same:
						t.Fatalf("%s limit=%d cut=%d %+q: final IDs %v, want %v", name, limit, cut, text, got[2:], want)
					case final:
						settled++
					case !same && len(got) == limit+2:
						misleading++
					}
				}
			}
			if _, final := tok.AppendEncodePrefix(nil, text, 0); final {
				t.Fatalf("%s %+q: final without a limit", name, text)
			}
		}
		if settled == 0 {
			t.Fatalf("%s: no cut was final", name)
		}
		if name == "58k" && misleading == 0 {
			t.Fatal("no cut had enough IDs that a later word still changes")
		}
	}
}
