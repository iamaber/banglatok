package corpus

import (
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/iamaber/banglatok/tokenizer"
)

func TestHeldOutPropagation(t *testing.T) {
	r := []Record{
		{Text: "ami aj onek bhalo achi", Bucket: "banglish", Group: "pair1", Split: "test"},
		{Text: "আমি আজ অনেক ভালো আছি", Bucket: "bangla", Group: "pair1", Split: "train"},
		{Text: "AMI AJ ONEK BHALO ACHI!!!", Bucket: "banglish", Group: "pair2", Split: "train"},
		{Text: "এই বাক্যটি একই দলে থাকবে", Bucket: "bangla", Group: "pair2", Split: "train"},
		{Text: "Please email person@example.com", Bucket: "english", Group: "private"},
	}
	for i := range r {
		r[i].Source = "fixture"
	}
	out := t.TempDir()
	st, err := Prepare(r, out)
	if err != nil {
		t.Fatal(err)
	}
	if st.Duplicates != 1 || st.Rejected != 1 {
		t.Fatalf("bad accounting %+v", st)
	}
	count := 0
	for _, split := range []string{"train", "validation", "test"} {
		err := Read(filepath.Join(out, split+".jsonl"), func(r Record) error {
			count++
			if split != "test" {
				t.Errorf("paired record leaked into %s", split)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	if count != 3 {
		t.Fatalf("got %d records", count)
	}
}

func TestNormalizationAndPrivacy(t *testing.T) {
	if Key("Café!") != Key("cafe\u0301") {
		t.Fatal("canonical key mismatch")
	}
	for _, s := range []string{"Call 01712345678 now", "password = notasecret"} {
		if acceptable(s, Key(s)) {
			t.Fatal("privacy filter failure")
		}
	}
	if s := "আমি ভালো আছি আজকে"; !acceptable(s, Key(s)) {
		t.Fatal("rejected Bangla")
	}
	for _, s := range []string{
		"  Cafe\u0301   has good coffee! ",
		"আমি  বাংলা\tবলি।",
		"AMI AJ ONEK BHALO ACHI!!!",
		"123-456 \U0001F600",
		"   ",
	} {
		if got, want := keyNormalized(tokenizer.Normalize(s)), Key(s); got != want {
			t.Fatalf("keyNormalized mismatch for %q: got %q, want %q", s, got, want)
		}
	}
}

func TestWordAndPreTokenCountsMixture(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "train.jsonl")
	records := "" +
		"{\"text\":\"আমি বাংলা বলি\",\"bucket\":\"bangla\",\"group\":\"g1\",\"source\":\"test\",\"split\":\"train\"}\n" +
		"{\"text\":\"hello world\",\"bucket\":\"english\",\"group\":\"g2\",\"source\":\"test\",\"split\":\"train\"}\n"
	if err := os.WriteFile(path, []byte(records), 0600); err != nil {
		t.Fatal(err)
	}

	wc, wmix, err := WordCounts(path, nil)
	if err != nil {
		t.Fatalf("WordCounts auto: %v", err)
	}
	wantMix := map[string]float64{"bangla": 0.5, "english": 0.5}
	if !reflect.DeepEqual(wmix, wantMix) {
		t.Fatalf("WordCounts auto mixture = %v, want %v", wmix, wantMix)
	}
	if math.Abs(wc["hello"]-250000) > 1e-6 || math.Abs(wc["বাংলা"]-500000.0/3.0) > 1e-6 {
		t.Fatalf("unexpected WordCounts values: %v", wc)
	}

	pc, raw, pmix, err := PreTokenCounts(path, "unicode-v1", map[string]float64{"bangla": 0.75, "english": 0.25})
	if err != nil {
		t.Fatalf("PreTokenCounts explicit: %v", err)
	}
	if pmix["bangla"] != 0.75 || pmix["english"] != 0.25 {
		t.Fatalf("PreTokenCounts mixture = %v", pmix)
	}
	if raw[" world"] != 1 || raw[" hello"] != 1 {
		t.Fatalf("unexpected rawCounts: %v", raw)
	}
	if math.Abs(pc[" hello"]-125000) > 1e-6 || math.Abs(pc[" বাংলা"]-750000.0/3.0) > 1e-6 {
		t.Fatalf("unexpected PreTokenCounts values: %v", pc)
	}

	for _, bad := range []map[string]float64{
		{"bangla": 0},
		{"bangla": -1},
		{"bangla": math.NaN()},
		{"bangla": math.Inf(1)},
		{"missing": 1},
		{"bangla": 1},
	} {
		if _, _, err := WordCounts(path, bad); err == nil {
			t.Fatalf("WordCounts expected error for mixture %v", bad)
		}
		if _, _, _, err := PreTokenCounts(path, "unicode-v1", bad); err == nil {
			t.Fatalf("PreTokenCounts expected error for mixture %v", bad)
		}
	}

	emptyPath := filepath.Join(dir, "empty.jsonl")
	if err := os.WriteFile(emptyPath, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := WordCounts(emptyPath, nil); err == nil {
		t.Fatal("WordCounts expected error on empty corpus")
	}
	if _, _, _, err := PreTokenCounts(emptyPath, "unicode-v1", nil); err == nil {
		t.Fatal("PreTokenCounts expected error on empty corpus")
	}
}

func TestWeightedStage1SequencesWeights(t *testing.T) {
	path := filepath.Join(t.TempDir(), "train.jsonl")
	writeAuditRecords(t, path,
		Record{Text: "abab", Bucket: "english", Split: "train"},
		Record{Text: "a", Bucket: "english", Split: "train"},
		Record{Text: "ababab", Bucket: "bangla", Split: "train"},
		Record{Text: "ab", Bucket: "unweighted", Split: "train"},
		Record{Text: "ab🙂ab", Bucket: "english", Split: "train"},
	)
	stage1, err := tokenizer.New(tokenizer.Model{Version: 1, Algorithm: "bpe", Normalization: tokenizer.Normalization,
		Pieces: []tokenizer.Piece{{Text: "a"}, {Text: "b"}}})
	if err != nil {
		t.Fatal(err)
	}
	got, err := WeightedStage1Sequences(path, stage1, map[string]float64{"english": .5, "bangla": .25}, 4)
	if err != nil {
		t.Fatal(err)
	}
	// english has three records, including one too short to give a window; the
	// emoji's four byte fallbacks split its record and count toward its length.
	english, bangla := .5*1e6/3, .25*1e6/1
	want := []tokenizer.WeightedTokens{
		{IDs: []int{0, 1, 0, 1}, Weight: english / 4},
		{IDs: []int{0, 1, 0, 1}, Weight: bangla / 6},
		{IDs: []int{0, 1}, Weight: bangla / 6},
		{IDs: []int{0, 1}, Weight: english / 8},
		{IDs: []int{0, 1}, Weight: english / 8},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}
