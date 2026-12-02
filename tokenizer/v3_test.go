package tokenizer

import (
	"path/filepath"
	"strings"
	"testing"
)

var v3StressTexts = []string{
	"আমি বাংলায় গান গাই।",
	"ami banglay gaan gai!",
	"meetingটা ১০টায়, don't be late 🙂",
	"cafe\u0301 ＡＢＣ ①",
	"বাংলা\u200dভাষা বাংলা\u200cভাষা",
	"👩🏽‍💻 🫠 🚀",
	"<unk> <s> </s> <pad> ▁ <0x20>",
	"a\x00b",
	"  বাংলা\tEnglish\nBanglish  ",
	"",
	"中文 العربية हिन्दी",
	"https://example.com/a?x=1&y=2",
	"১২৩৪৫ 12345 3.14159",
	"কি? কী! বইগুলোতে",
	"Hello WORLD",
	"বাংলা" + strings.Repeat("বাংলা", 40),
	"I'm sure they're happy, won't you come? 500টাকা deliveryটা!",
}

func TestPreTokenizeBijective(t *testing.T) {
	for _, mode := range []string{PreTokenizerLeadSpace, PreTokenizerUnicodeV1} {
		for _, text := range v3StressTexts {
			norm := Normalize(text)
			var b strings.Builder
			PreTokenize(mode, norm, func(hasSpace bool, tok string) {
				if hasSpace {
					b.WriteByte(' ')
				}
				b.WriteString(tok)
			})
			got := b.String()
			if norm == "" {
				if got != "" {
					t.Fatalf("mode=%s empty text emitted %q", mode, got)
				}
				continue
			}
			if got != " "+norm {
				t.Fatalf("mode=%s mismatch:\n got: %q\nwant: %q", mode, got, " "+norm)
			}
		}
	}
}

func TestV3LeadSpaceUnicodeAndSuperBPE(t *testing.T) {
	corpusTexts := []string{
		"আমি বাংলায় গান গাই।",
		"আমি বাংলায় কথা বলি।",
		"বাংলাদেশের মানুষ বাংলায় গান গায়।",
		"ami banglay gaan gai!",
		"ami banglay kotha boli, don't forget 500টাকা deliveryটা!",
		"I'm sure they're happy with the product.",
		"খুব ভালো ছিল, আবার কিনবো।",
		"khub bhalo chilo, abar kinbo!",
		"বইগুলোতে ১২৩৪৫ পৃষ্ঠা আছে।",
	}

	for _, mode := range []string{PreTokenizerLeadSpace, PreTokenizerUnicodeV1} {
		counts := map[string]float64{}
		for _, text := range corpusTexts {
			norm := Normalize(text)
			PreTokenize(mode, norm, func(hasSpace bool, tok string) {
				if hasSpace {
					counts[" "+tok]++
				} else {
					counts[tok]++
				}
			})
		}
		stage1Vocab := PieceOffset + 120
		stage1, err := TrainBPEv3(counts, mode, stage1Vocab, 12, nil)
		if err != nil {
			t.Fatalf("TrainBPEv3(%s): %v", mode, err)
		}
		stage1.CacheWords = []string{" বাংলায়", " banglay"}
		tok1, err := New(stage1)
		if err != nil {
			t.Fatalf("New(stage1, %s): %v", mode, err)
		}

		// Build Stage-2 weighted sequences
		var seqs []WeightedTokens
		for _, text := range corpusTexts {
			ids := tok1.Encode(text)
			var p []int
			for _, id := range ids {
				if id >= PieceOffset {
					p = append(p, id-PieceOffset)
				}
			}
			if len(p) >= 2 {
				seqs = append(seqs, WeightedTokens{IDs: p, Weight: 1})
			}
		}
		super, err := TrainSuperBPEStage2(stage1, seqs, stage1Vocab+25, 24, mode == PreTokenizerUnicodeV1, nil)
		if err != nil {
			t.Fatalf("TrainSuperBPEStage2(%s): %v", mode, err)
		}

		dir := t.TempDir()
		for _, tc := range []struct {
			name string
			m    Model
		}{
			{"stage1-" + mode, stage1},
			{"super-" + mode, super},
		} {
			path := filepath.Join(dir, tc.name+".json")
			if err := tc.m.Save(path); err != nil {
				t.Fatalf("%s Save: %v", tc.name, err)
			}
			loaded, err := Load(path)
			if err != nil {
				t.Fatalf("%s Load JSON: %v", tc.name, err)
			}
			if err := WriteCompiled(path); err != nil {
				t.Fatalf("%s WriteCompiled: %v", tc.name, err)
			}
			compiled, err := Load(CompiledPath(path))
			if err != nil {
				t.Fatalf("%s Load compiled: %v", tc.name, err)
			}

			for _, text := range v3StressTexts {
				norm := Normalize(text)
				ids := loaded.Encode(text)
				cids := compiled.Encode(text)
				if len(ids) != len(cids) {
					t.Fatalf("%s compiled length mismatch for %q: %d vs %d", tc.name, text, len(ids), len(cids))
				}
				for i := range ids {
					if ids[i] != cids[i] {
						t.Fatalf("%s compiled ID mismatch at %d for %q", tc.name, i, text)
					}
				}
				dec, err := loaded.Decode(ids)
				if err != nil {
					t.Fatalf("%s Decode(%q): %v", tc.name, text, err)
				}
				if dec != norm {
					t.Fatalf("%s round-trip failed for %q:\n got: %q\nwant: %q", tc.name, text, dec, norm)
				}
				// Verify AppendDecode & DecodedLen match Decode
				u32 := make([]uint32, len(ids))
				for i, id := range ids {
					u32[i] = uint32(id)
				}
				dlen, err := loaded.DecodedLen(u32, false, 1<<20)
				if err != nil {
					t.Fatalf("%s DecodedLen(%q): %v", tc.name, text, err)
				}
				abuf, err := loaded.AppendDecode(nil, u32, false)
				if err != nil {
					t.Fatalf("%s AppendDecode(%q): %v", tc.name, text, err)
				}
				if dlen != len(abuf) || string(abuf) != norm {
					t.Fatalf("%s AppendDecode/DecodedLen mismatch for %q: len=%d got=%q want=%q", tc.name, text, dlen, string(abuf), norm)
				}
				// Verify AppendEncodeLimit matches prefix of Encode
				if len(ids) > 2 {
					lim := loaded.AppendEncodeLimit(nil, text, 2)
					if len(lim) != 2 || lim[0] != ids[0] || lim[1] != ids[1] {
						t.Fatalf("%s AppendEncodeLimit mismatch for %q: %v vs %v", tc.name, text, lim, ids[:2])
					}
				}
			}
		}
	}
}
