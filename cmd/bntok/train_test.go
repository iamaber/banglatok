package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/iamaber/banglatok/tokenizer"
)

func TestSelectCacheWords(t *testing.T) {
	pieces := []tokenizer.Piece{
		{Text: "already"},
		{Text: " kept"},
	}
	rawCounts := map[string]int{
		"already":                 100,
		" kept":                   90,
		"":                        80,
		" ":                       70,
		"two words":               60,
		" two words":              55,
		"cafe\u0301":              50,
		strings.Repeat("a", 1025): 45,
		" zebra":                  10,
		" alpha":                  10,
		"বাংলা":                   25,
		" বাংলা":                  15,
		strings.Repeat("b", 1024): 5,
	}

	got := selectCacheWords(pieces, rawCounts, 3)
	want := []string{"বাংলা", " বাংলা", " alpha"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("selectCacheWords(limit=3) = %q, want %q", got, want)
	}

	gotAll := selectCacheWords(pieces, rawCounts, 10)
	wantAll := []string{"বাংলা", " বাংলা", " alpha", " zebra", strings.Repeat("b", 1024)}
	if !reflect.DeepEqual(gotAll, wantAll) {
		t.Fatalf("selectCacheWords(limit=10) = %q, want %q", gotAll, wantAll)
	}

	// Empty, not nil: a fused model records "cache_words": [].
	if gotZero := selectCacheWords(pieces, rawCounts, 0); gotZero == nil || len(gotZero) != 0 {
		t.Fatalf("selectCacheWords(limit=0) = %#v, want empty", gotZero)
	}
}

func TestStage2RestrictionRequiresStage2(t *testing.T) {
	dir := t.TempDir()
	for _, mode := range []string{"-stage2-word-punct", "-stage2-word-only"} {
		for _, args := range [][]string{
			{"-stage1-vocab", "280"},
			{"-pretok", "unicode-v1"},
			{"-pretok", "unicode-v1", "-stage1-vocab", "300"},
			{"-pretok", "unicode-v1", "-stage1-vocab", "301"},
		} {
			cmd := append([]string{
				"train", "-algorithm", "bpe", "-vocab", "300", mode,
				"-input", filepath.Join(dir, "train.jsonl"), "-out", filepath.Join(dir, "model.json"),
			}, args...)
			if err := run(cmd); err == nil || !strings.Contains(err.Error(), "0 < -stage1-vocab < -vocab") {
				t.Errorf("%v: want stage-2 configuration error, got %v", cmd, err)
			}
		}
	}
}

func TestStage2RestrictionsAreExclusive(t *testing.T) {
	err := run([]string{"train", "-algorithm", "bpe", "-stage2-word-only", "-stage2-word-punct"})
	if err == nil || !strings.Contains(err.Error(), "cannot be combined") {
		t.Fatalf("want exclusivity error, got %v", err)
	}
}

func TestStage1VocabMustFitVocab(t *testing.T) {
	err := run([]string{"train", "-algorithm", "bpe", "-pretok", "unicode-v1", "-stage1-vocab", "340", "-vocab", "320"})
	if err == nil || !strings.Contains(err.Error(), "must not exceed -vocab") {
		t.Fatalf("want vocabulary error, got %v", err)
	}
	err = run([]string{"train", "-algorithm", "bpe", "-stage1-vocab", "280", "-vocab", "320"})
	if err == nil || !strings.Contains(err.Error(), "requires -pretok") {
		t.Fatalf("want pre-tokenizer error, got %v", err)
	}
}

func TestTrainKeepsItsInput(t *testing.T) {
	record := []byte("{\"text\":\"ami bangla boli\",\"bucket\":\"banglish\",\"group\":\"g\",\"source\":\"test\",\"split\":\"train\"}\n")
	for _, name := range []string{"model.json", "model.json.meta.json"} {
		input := filepath.Join(t.TempDir(), name)
		if err := os.WriteFile(input, record, 0600); err != nil {
			t.Fatal(err)
		}
		out := filepath.Join(filepath.Dir(input), "model.json")
		if err := run([]string{"train", "-algorithm", "bpe", "-vocab", "262", "-mixture", "auto", "-input", input, "-out", out}); err == nil {
			t.Errorf("%s: expected an error", name)
		}
		if got, err := os.ReadFile(input); err != nil || !bytes.Equal(got, record) {
			t.Errorf("%s: training input changed: %q, %v", name, got, err)
		}
	}
}

func TestTrainV3Metadata(t *testing.T) {
	dir := t.TempDir()
	corpusPath := filepath.Join(dir, "train.jsonl")
	records := "" +
		"{\"text\":\"আমি বাংলা বলি আমি বাংলা বলি\",\"bucket\":\"bangla\",\"group\":\"g1\",\"source\":\"test\",\"split\":\"train\"}\n" +
		"{\"text\":\"আমি বাংলা ভালোবাসি আমি বাংলা ভালোবাসি\",\"bucket\":\"bangla\",\"group\":\"g2\",\"source\":\"test\",\"split\":\"train\"}\n" +
		"{\"text\":\"ami bangla boli ami bangla boli\",\"bucket\":\"banglish\",\"group\":\"g3\",\"source\":\"test\",\"split\":\"train\"}\n"
	if err := os.WriteFile(corpusPath, []byte(records), 0600); err != nil {
		t.Fatal(err)
	}

	t.Run("v1_omits_v3_fields", func(t *testing.T) {
		out := filepath.Join(dir, "v1.json")
		if err := run([]string{"train", "-algorithm", "bpe", "-vocab", "295", "-mixture", "auto", "-input", corpusPath, "-out", out}); err != nil {
			t.Fatalf("train v1: %v", err)
		}
		var meta map[string]any
		b, err := os.ReadFile(out + ".meta.json")
		if err != nil || json.Unmarshal(b, &meta) != nil {
			t.Fatalf("read v1 meta: %v", err)
		}
		if meta["version"] != float64(1) {
			t.Fatalf("v1 meta version = %v, want 1", meta["version"])
		}
		for _, k := range []string{"seed_size", "em_iterations", "pre_tokenizer", "stage1_merges", "stage1_vocab", "stage2_word_only", "stage2_word_punct", "stage2_max_piece_runes", "cache_words", "cache_words_limit"} {
			if _, exists := meta[k]; exists {
				t.Fatalf("v1 meta unexpectedly contained v3 key %q", k)
			}
		}
	})

	t.Run("v3_stage1_only", func(t *testing.T) {
		out := filepath.Join(dir, "v3-s1.json")
		if err := run([]string{
			"train", "-algorithm", "bpe", "-pretok", "unicode-v1",
			"-vocab", "295", "-cache-words", "5", "-mixture", "auto",
			"-input", corpusPath, "-out", out,
		}); err != nil {
			t.Fatalf("train v3 stage1: %v", err)
		}
		var m tokenizer.Model
		if b, err := os.ReadFile(out); err != nil || json.Unmarshal(b, &m) != nil {
			t.Fatalf("read v3 model: %v", err)
		}
		var meta map[string]any
		if b, err := os.ReadFile(out + ".meta.json"); err != nil || json.Unmarshal(b, &meta) != nil {
			t.Fatalf("read v3 meta: %v", err)
		}
		if meta["version"] != float64(3) {
			t.Fatalf("meta version = %v, want 3", meta["version"])
		}
		if meta["pre_tokenizer"] != "unicode-v1" {
			t.Fatalf("meta pre_tokenizer = %v, want unicode-v1", meta["pre_tokenizer"])
		}
		if meta["stage1_merges"] != float64(0) {
			t.Fatalf("meta stage1_merges = %v, want 0", meta["stage1_merges"])
		}
		for _, k := range []string{"seed_size", "em_iterations", "stage1_vocab", "stage2_word_only", "stage2_word_punct", "stage2_max_piece_runes"} {
			if _, exists := meta[k]; exists {
				t.Fatalf("stage-1 meta unexpectedly contained %q", k)
			}
		}
		if meta["cache_words_limit"] != float64(5) {
			t.Fatalf("meta cache_words_limit = %v, want 5", meta["cache_words_limit"])
		}
		if meta["cache_words"] != float64(len(m.CacheWords)) {
			t.Fatalf("meta cache_words = %v, want %d", meta["cache_words"], len(m.CacheWords))
		}
	})

	t.Run("v3_superbpe_stage2", func(t *testing.T) {
		out := filepath.Join(dir, "v3-s2.json")
		if err := run([]string{
			"train", "-algorithm", "bpe", "-pretok", "leadspace",
			"-stage1-vocab", "292", "-vocab", "298",
			"-stage2-word-only", "-stage2-max-piece-runes", "18",
			"-cache-words", "4", "-mixture", "auto",
			"-input", corpusPath, "-out", out,
		}); err != nil {
			t.Fatalf("train v3 stage2: %v", err)
		}
		var m tokenizer.Model
		if b, err := os.ReadFile(out); err != nil || json.Unmarshal(b, &m) != nil {
			t.Fatalf("read v3 stage2 model: %v", err)
		}
		var meta map[string]any
		if b, err := os.ReadFile(out + ".meta.json"); err != nil || json.Unmarshal(b, &meta) != nil {
			t.Fatalf("read v3 stage2 meta: %v", err)
		}
		if meta["version"] != float64(3) {
			t.Fatalf("meta version = %v, want 3", meta["version"])
		}
		if meta["pre_tokenizer"] != "leadspace" {
			t.Fatalf("meta pre_tokenizer = %v, want leadspace", meta["pre_tokenizer"])
		}
		if meta["stage1_merges"] != float64(m.Stage1Merges) || m.Stage1Merges == 0 {
			t.Fatalf("meta stage1_merges = %v, model = %d", meta["stage1_merges"], m.Stage1Merges)
		}
		if meta["stage1_vocab"] != float64(292) || meta["cache_words_limit"] != float64(4) {
			t.Fatalf("meta stage1_vocab=%v cache_words_limit=%v", meta["stage1_vocab"], meta["cache_words_limit"])
		}
		if meta["stage2_word_only"] != true {
			t.Fatalf("meta stage2_word_only = %v, want true", meta["stage2_word_only"])
		}
		if meta["stage2_max_piece_runes"] != float64(18) {
			t.Fatalf("meta stage2_max_piece_runes = %v, want 18", meta["stage2_max_piece_runes"])
		}
		if meta["cache_words"] != float64(len(m.CacheWords)) {
			t.Fatalf("meta cache_words = %v, want %d", meta["cache_words"], len(m.CacheWords))
		}
	})

	t.Run("v3_word_punct_stage2", func(t *testing.T) {
		punctPath := filepath.Join(dir, "punct.jsonl")
		record := "{\"text\":\"ami boli. tumi boli! ami boli. tumi boli! ami boli. tumi boli!\",\"bucket\":\"banglish\",\"group\":\"p\",\"source\":\"test\",\"split\":\"train\"}\n"
		if err := os.WriteFile(punctPath, []byte(record), 0600); err != nil {
			t.Fatal(err)
		}
		out := filepath.Join(dir, "v3-wp.json")
		if err := run([]string{
			"train", "-algorithm", "bpe", "-pretok", "unicode-v1",
			"-stage1-vocab", "280", "-vocab", "285", "-stage2-word-punct",
			"-mixture", "auto", "-input", punctPath, "-out", out,
		}); err != nil {
			t.Fatalf("train word-punct stage2: %v", err)
		}
		var m tokenizer.Model
		if b, err := os.ReadFile(out); err != nil || json.Unmarshal(b, &m) != nil {
			t.Fatalf("read word-punct model: %v", err)
		}
		var meta map[string]any
		if b, err := os.ReadFile(out + ".meta.json"); err != nil || json.Unmarshal(b, &meta) != nil {
			t.Fatalf("read word-punct meta: %v", err)
		}
		if meta["stage2_word_punct"] != true || meta["stage2_word_only"] != false {
			t.Fatalf("meta stage2_word_punct=%v stage2_word_only=%v", meta["stage2_word_punct"], meta["stage2_word_only"])
		}
		punct := false
		for _, mg := range m.Merges[m.Stage1Merges:] {
			left, right := m.Pieces[mg.Left].Text, m.Pieces[mg.Right].Text
			if !tokenizer.Stage2AllowWordPunct(left, right) {
				t.Fatalf("illegal word-punct merge %q + %q", left, right)
			}
			if _, hasPunct := tokenizer.PieceIsWordOrTrailingPunct(right); hasPunct {
				punct = true
			}
		}
		if !punct {
			t.Fatal("expected a word plus trailing punctuation merge")
		}
	})
}

func TestTrainRejectsBadFlagsBeforeReading(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "missing.jsonl")
	for want, args := range map[string][]string{
		"-cache-words":             {"-algorithm", "bpe", "-pretok", "unicode-v1", "-cache-words", "-1"},
		"-min-char-count (-1)":     {"-algorithm", "bpe", "-pretok", "unicode-v1", "-min-char-count", "-1"},
		"-min-char-count requires": {"-algorithm", "bpe", "-min-char-count", "5"},
		"-stage2-max-piece-runes":  {"-algorithm", "bpe", "-pretok", "unicode-v1", "-stage1-vocab", "280", "-vocab", "300", "-stage2-max-piece-runes", "0"},
		`unknown algorithm "word"`: {"-algorithm", "word"},
		"-pretok requires":         {"-pretok", "unicode-v1"},
	} {
		err := run(append([]string{"train", "-input", missing}, args...))
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%v: got %v, want %q", args, err, want)
		}
	}
}

func TestTrainDefaultOutputNamesAlgorithmAndVocabulary(t *testing.T) {
	dir := t.TempDir()
	record := "{\"text\":\"ami bangla boli\",\"bucket\":\"banglish\",\"group\":\"g\",\"source\":\"test\",\"split\":\"train\"}\n"
	if err := os.WriteFile(filepath.Join(dir, "train.jsonl"), []byte(record), 0600); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	for algorithm, extra := range map[string][]string{
		"bpe":     nil,
		"unigram": {"-seed-size", "300"},
	} {
		args := append([]string{"train", "-algorithm", algorithm, "-vocab", "272", "-mixture", "auto", "-input", "train.jsonl"}, extra...)
		if err := run(args); err != nil {
			t.Fatalf("%s: %v", algorithm, err)
		}
		var meta map[string]any
		b, err := os.ReadFile(filepath.Join("models", algorithm+"-272.json.meta.json"))
		if err != nil || json.Unmarshal(b, &meta) != nil {
			t.Fatalf("%s: read meta: %v", algorithm, err)
		}
		_, seeded := meta["seed_size"]
		_, iterated := meta["em_iterations"]
		if want := algorithm == "unigram"; seeded != want || iterated != want {
			t.Errorf("%s: seed_size=%v em_iterations=%v, want %v", algorithm, seeded, iterated, want)
		}
	}
}

func TestTrainMinCharCountDropsRareForeignChars(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "train.jsonl")
	var b strings.Builder
	for i := range 20 {
		fmt.Fprintf(&b, "{\"text\":\"আমি বাংলা বলি %d\",\"bucket\":\"bangla\",\"group\":\"g%d\",\"source\":\"test\",\"split\":\"train\"}\n", i, i)
	}
	b.WriteString("{\"text\":\"আমি 漢字 বলি\",\"bucket\":\"bangla\",\"group\":\"rare\",\"source\":\"test\",\"split\":\"train\"}\n")
	if err := os.WriteFile(path, []byte(b.String()), 0600); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "v3-minchar.json")
	if err := run([]string{
		"train", "-algorithm", "bpe", "-pretok", "unicode-v1",
		"-vocab", "290", "-min-char-count", "10", "-mixture", "auto",
		"-input", path, "-out", out,
	}); err != nil {
		t.Fatalf("train with -min-char-count: %v", err)
	}
	var m tokenizer.Model
	if raw, err := os.ReadFile(out); err != nil || json.Unmarshal(raw, &m) != nil {
		t.Fatalf("read model: %v", err)
	}
	for _, p := range m.Pieces {
		if strings.ContainsAny(p.Text, "漢字") {
			t.Fatalf("rare foreign character %q should not be in vocabulary", p.Text)
		}
	}
	var meta map[string]any
	if raw, err := os.ReadFile(out + ".meta.json"); err != nil || json.Unmarshal(raw, &meta) != nil {
		t.Fatalf("read meta: %v", err)
	}
	if meta["min_char_count"] != float64(10) {
		t.Fatalf("meta min_char_count = %v, want 10", meta["min_char_count"])
	}
	tok, err := tokenizer.New(m)
	if err != nil {
		t.Fatal(err)
	}
	const sample = "আমি 漢字 বলি"
	got, err := tok.Decode(tok.Encode(sample))
	if err != nil || got != sample {
		t.Fatalf("round-trip %q -> %q (%v)", sample, got, err)
	}
}
