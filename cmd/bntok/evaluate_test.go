package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/iamaber/banglatok/tokenizer"
)

func TestEvaluateCountsFusedByteFallback(t *testing.T) {
	dir := t.TempDir()
	model := tokenizer.Model{Version: 2, Algorithm: "bpe", Normalization: tokenizer.Normalization,
		Pieces: []tokenizer.Piece{{Text: "a"}}, SpaceFusion: []int{tokenizer.ByteOffset + 0xf0}}
	path := filepath.Join(dir, "model.json")
	if err := model.Save(path); err != nil {
		t.Fatal(err)
	}
	input := filepath.Join(dir, "validation.jsonl")
	if err := os.WriteFile(input, []byte("{\"text\":\"a 🙂\",\"bucket\":\"mixed\",\"split\":\"validation\"}\n"), 0600); err != nil {
		t.Fatal(err)
	}
	output, err := os.Create(filepath.Join(dir, "result.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer output.Close()
	previous := os.Stdout
	os.Stdout = output
	defer func() { os.Stdout = previous }()
	if err := run([]string{"evaluate", "-model", path, "-input", input}); err != nil {
		t.Fatal(err)
	}
	if _, err := output.Seek(0, 0); err != nil {
		t.Fatal(err)
	}
	var result struct {
		Buckets map[string]metrics `json:"buckets"`
	}
	if err := json.NewDecoder(output).Decode(&result); err != nil {
		t.Fatal(err)
	}
	m := result.Buckets["mixed"]
	if m.Tokens != 5 || m.SpaceTokens != 1 || m.FallbackTokens != 4 || m.Fertility != 2.5 || m.FallbackRate != .8 || m.UsedIDs != 5 || m.ByteBaselineTokens != 6 {
		t.Fatalf("incorrect fused metrics: %+v", m)
	}
}

func TestEvaluateEmptyTextProducesValidJSON(t *testing.T) {
	dir := t.TempDir()
	model := tokenizer.Model{Version: 1, Algorithm: "bpe", Normalization: tokenizer.Normalization,
		Pieces: []tokenizer.Piece{{Text: "a"}}}
	path := filepath.Join(dir, "model.json")
	if err := model.Save(path); err != nil {
		t.Fatal(err)
	}
	input := filepath.Join(dir, "validation.jsonl")
	if err := os.WriteFile(input, []byte("{\"text\":\"   \",\"bucket\":\"empty\",\"split\":\"validation\"}\n"), 0600); err != nil {
		t.Fatal(err)
	}
	output, err := os.Create(filepath.Join(dir, "result.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer output.Close()
	previous := os.Stdout
	os.Stdout = output
	defer func() { os.Stdout = previous }()
	if err := run([]string{"evaluate", "-model", path, "-input", input}); err != nil {
		t.Fatal(err)
	}
	if _, err := output.Seek(0, 0); err != nil {
		t.Fatal(err)
	}
	var result struct {
		Buckets map[string]metrics `json:"buckets"`
	}
	if err := json.NewDecoder(output).Decode(&result); err != nil {
		t.Fatal(err)
	}
	m := result.Buckets["empty"]
	if m.Examples != 1 || m.Words != 0 || m.Fertility != 0 || m.SequenceTokensPerWord != 0 {
		t.Fatalf("unexpected empty-text metrics: %+v", m)
	}
}

func TestEvaluateCountsV3SpaceAndFallbackTokens(t *testing.T) {
	dir := t.TempDir()
	model := tokenizer.Model{
		Version:       3,
		Algorithm:     "bpe",
		Normalization: tokenizer.Normalization,
		PreTokenizer:  tokenizer.PreTokenizerUnicodeV1,
		Stage1Merges:  2,
		Pieces: []tokenizer.Piece{
			{Text: " "},
			{Text: "a"},
			{Text: "b"},
			{Text: " a"},
			{Text: " b"},
			{Text: " a b"},
		},
		Merges: []tokenizer.Merge{
			{Left: 0, Right: 1, Result: 3},
			{Left: 0, Right: 2, Result: 4},
			{Left: 3, Right: 4, Result: 5},
		},
	}
	path := filepath.Join(dir, "v3.json")
	if err := model.Save(path); err != nil {
		t.Fatal(err)
	}
	input := filepath.Join(dir, "validation.jsonl")
	records := "" +
		"{\"text\":\"a 🙂\",\"bucket\":\"fallback\",\"split\":\"validation\"}\n" +
		"{\"text\":\"a b a\",\"bucket\":\"words\",\"split\":\"validation\"}\n"
	if err := os.WriteFile(input, []byte(records), 0600); err != nil {
		t.Fatal(err)
	}
	output, err := os.Create(filepath.Join(dir, "result.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer output.Close()
	previous := os.Stdout
	os.Stdout = output
	defer func() { os.Stdout = previous }()
	if err := run([]string{"evaluate", "-model", path, "-input", input}); err != nil {
		t.Fatal(err)
	}
	if _, err := output.Seek(0, 0); err != nil {
		t.Fatal(err)
	}
	var result struct {
		Buckets map[string]metrics `json:"buckets"`
	}
	if err := json.NewDecoder(output).Decode(&result); err != nil {
		t.Fatal(err)
	}
	fb := result.Buckets["fallback"]
	if fb.Tokens != 6 || fb.SpaceTokens != 1 || fb.FallbackTokens != 4 || fb.Fertility != 2.5 || fb.FallbackRate != 0.8 || fb.SequenceTokensPerWord != 3.0 {
		t.Fatalf("incorrect v3 fallback metrics: %+v", fb)
	}
	w := result.Buckets["words"]
	// Spaces inside a word piece do not also make it a space token.
	if w.Tokens != 2 || w.SpaceTokens != 0 || w.FallbackTokens != 0 || w.Fertility != 2.0/3.0 || w.SequenceTokensPerWord != 2.0/3.0 {
		t.Fatalf("incorrect v3 word/multiword metrics: %+v", w)
	}
}
