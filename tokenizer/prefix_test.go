package tokenizer

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func loadBundled28k(t *testing.T) *Tokenizer {
	t.Helper()
	tok, err := Load(filepath.Join("..", "src", "banglatok", "pretrained", "bn-bpe-28k.bntok"))
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// Every cut before ASCII whitespace that is reported final must give the first limit IDs
// of the whole text, regardless of what hostile continuation follows the whitespace.
func TestAppendEncodePrefixFinal(t *testing.T) {
	leadspace, err := TrainBPEv3(map[string]float64{" আমি": 9, " বাংলায়": 7, " গান": 5, "ami": 4, " bangla": 3, " boli": 3}, PreTokenizerLeadSpace, PieceOffset+36, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	s2LeadModel, s2LeadIdx := baseStage1Model(false)
	s2LeadModel.PreTokenizer = PreTokenizerLeadSpace
	appendStage2Merge(&s2LeadModel, s2LeadIdx, 6, 7)
	appendStage2Merge(&s2LeadModel, s2LeadIdx, 7, 8)
	s2Lead, err := New(s2LeadModel)
	if err != nil {
		t.Fatal(err)
	}
	fused := smallBPE(t)
	fused.Version, fused.SpaceFusion = 2, []int{PieceOffset, ByteOffset + 0xf0}
	models := map[string]*Tokenizer{
		"58k":          loadBundled58k(t),
		"28k":          loadBundled28k(t),
		"unigram":      testModel(t),
		"leadspace":    nil,
		"leadspace-s2": s2Lead,
		"v1":           nil,
		"v2":           nil,
	}
	for name, m := range map[string]Model{"leadspace": leadspace, "v1": smallBPE(t), "v2": fused} {
		if models[name], err = New(m); err != nil {
			t.Fatal(err)
		}
	}
	texts := append(restartTexts(),
		"এই বই থেকে আমরা অনেক কিছু জানতে পারি এবং তা সবার কাজে লাগে",
		"সম\u09df এই বই থেকে আমরা অনেক কিছু জানতে পারি এবং তা সবার কাজে লাগে",
		"e\u0301 আমি বাংলায় গান গাই এবং তা সবার কাজে লাগে",
		"in the end of the day it is one of the best",
		" a b c a b c",
		"a b c a b c",
		"ami \u0301b \u09be ক\n\u09bc x\t\u0301y",
		"don't stop \u200dক \u200c খ",
	)
	separators := []string{" ", "\t", "\n", "\r", "\f", "\v"}
	continuations := []string{
		"\u0301x",
		"\u09bc",
		"\u09be",
		"\u09cd",
		" এবং তা সবার",
		" of the best",
		"b c",
		"'s",
		"’t",
		"n't",
		"'re",
		"\xff",
		"\xfe\x80",
		"\xed\xa0\x80",
		"\xc0\xaf",
		"   x",
		"\t\n\r",
		"\u00a0a",
		"\u2003a",
		"\u200dক",
		"\u200c",
		"\u200d\u200d",
		"\u09df",
		"\u09dc",
		"\u09a1\u09bc",
		"가",
		"가",
	}
	for name, tok := range models {
		settled, misleading, nonNFC := 0, 0, 0
		for _, text := range texts {
			want := tok.Encode(text)
			for cut := range len(text) {
				if b := text[cut]; b != ' ' && (b < '\t' || b > '\r') {
					continue
				}
				prefix := text[:cut]
				for limit := 1; limit <= len(want)+1; limit++ {
					got, final := tok.AppendEncodePrefix([]int{7, 8}, prefix, limit)
					same := len(want) >= limit && slices.Equal(got[2:], want[:limit])
					switch {
					case final && !same:
						t.Fatalf("%s limit=%d cut=%d %+q: final IDs %v, want %v", name, limit, cut, text, got[2:], want)
					case final:
						settled++
					case !same && len(got) == limit+2:
						misleading++
					}
					if final && limit <= 6 {
						// Verify finality holds across arbitrary hostile continuations after the cut.
						sep := separators[(cut+limit)%len(separators)]
						cont := continuations[(cut+limit)%len(continuations)]
						full := tok.Encode(prefix + sep + cont)
						if len(full) < limit || !slices.Equal(got[2:], full[:limit]) {
							t.Fatalf("%s limit=%d cut=%d %+q + %+q + %+q: final IDs %v, want %v", name, limit, cut, prefix, sep, cont, got[2:], full)
						}
					}
				}
			}
			if _, final := tok.AppendEncodePrefix(nil, text, 0); final {
				t.Fatalf("%s %+q: final without a limit", name, text)
			}
		}
		// Explicitly verify all hostile continuations and separators on representative prefixes.
		probes := []string{
			"এই বই থেকে আমরা অনেক কিছু জানতে পারি",
			"সম\u09df এই বই থেকে আমরা অনেক কিছু",
			"e\u0301 ami bangla boli don't",
			" a b c a b",
		}
		for _, prefix := range probes {
			for _, sep := range separators {
				for _, cont := range continuations {
					full := tok.Encode(prefix + sep + cont)
					for limit := 1; limit <= min(len(full)+1, 10); limit++ {
						got, final := tok.AppendEncodePrefix([]int{7, 8}, prefix, limit)
						if !final {
							continue
						}
						if len(full) < limit || !slices.Equal(got[2:], full[:limit]) {
							t.Fatalf("%s hostile limit=%d %+q + %+q + %+q: final IDs %v, want %v", name, limit, prefix, sep, cont, got[2:], full)
						}
						if strings.ContainsRune(prefix, '\u09df') || strings.ContainsRune(prefix, '\u0301') {
							nonNFC++
						}
					}
				}
			}
		}
		if settled == 0 {
			t.Fatalf("%s: no cut was final", name)
		}
		if (name == "58k" || name == "28k" || name == "leadspace-s2") && misleading == 0 {
			t.Fatalf("%s: no cut had enough IDs that a later word still changes", name)
		}
		if (name == "58k" || name == "28k") && nonNFC == 0 {
			t.Fatalf("%s: no non-NFC prefix reported final", name)
		}
	}
}
