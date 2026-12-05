package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/iamaber/banglatok/tokenizer"
)

func TestSelectV3CacheWords(t *testing.T) {
	pieces := []tokenizer.Piece{
		{Text: "already"},
		{Text: " kept"},
	}
	rawCounts := map[string]int{
		"already":                 100, // excluded: already in pieces
		" kept":                   90,  // excluded: already in pieces
		"":                        80,  // invalid: empty
		" ":                       70,  // invalid: space only
		"two words":               60,  // invalid: internal space
		" two words":              55,  // invalid: internal space after leading space
		"cafe\u0301":              50,  // invalid: unnormalized NFD
		strings.Repeat("a", 1025): 45,  // invalid: > 1024 bytes
		" zebra":                  10,  // tie with " alpha"
		" alpha":                  10,  // tie -> sorts before " zebra"
		"বাংলা":                   25,  // highest valid count
		" বাংলা":                  15,  // second highest valid count
		strings.Repeat("b", 1024): 5,   // valid: exactly 1024 bytes
	}

	got := selectV3CacheWords(pieces, rawCounts, 3)
	want := []string{"বাংলা", " বাংলা", " alpha"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("selectV3CacheWords(limit=3) = %q, want %q", got, want)
	}

	gotAll := selectV3CacheWords(pieces, rawCounts, 10)
	wantAll := []string{"বাংলা", " বাংলা", " alpha", " zebra", strings.Repeat("b", 1024)}
	if !reflect.DeepEqual(gotAll, wantAll) {
		t.Fatalf("selectV3CacheWords(limit=10) = %q, want %q", gotAll, wantAll)
	}

	if gotZero := selectV3CacheWords(pieces, rawCounts, 0); len(gotZero) != 0 {
		t.Fatalf("selectV3CacheWords(limit=0) = %q, want empty", gotZero)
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
		for _, k := range []string{"pre_tokenizer", "stage1_merges", "stage2_word_only", "stage2_max_piece_runes", "cache_words"} {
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
		if meta["stage2_word_only"] != false {
			t.Fatalf("meta stage2_word_only = %v, want false", meta["stage2_word_only"])
		}
		if meta["stage2_max_piece_runes"] != float64(24) {
			t.Fatalf("meta stage2_max_piece_runes = %v, want 24", meta["stage2_max_piece_runes"])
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
}
