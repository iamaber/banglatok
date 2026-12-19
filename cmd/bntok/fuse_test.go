package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/iamaber/banglatok/tokenizer"
)

func TestTrainMixtureFuseAndCompile(t *testing.T) {
	dir := t.TempDir()
	corpusPath := filepath.Join(dir, "train.jsonl")
	records := "" +
		"{\"text\":\"আমি বাংলা বলি আমি বাংলা বলি\",\"bucket\":\"custom\",\"group\":\"g1\",\"source\":\"test\",\"split\":\"train\"}\n" +
		"{\"text\":\"ami bangla boli ami bangla boli\",\"bucket\":\"custom\",\"group\":\"g2\",\"source\":\"test\",\"split\":\"train\"}\n"
	if err := os.WriteFile(corpusPath, []byte(records), 0600); err != nil {
		t.Fatal(err)
	}
	basePath := filepath.Join(dir, "base.json")
	if err := run([]string{"train", "-algorithm", "bpe", "-vocab", "290", "-mixture", "auto", "-input", corpusPath, "-out", basePath}); err != nil {
		t.Fatalf("train -mixture auto: %v", err)
	}
	var meta struct{ Mixture map[string]float64 }
	if b, err := os.ReadFile(basePath + ".meta.json"); err != nil || json.Unmarshal(b, &meta) != nil {
		t.Fatalf("read meta: %v", err)
	}
	if want := map[string]float64{"custom": 1}; !reflect.DeepEqual(meta.Mixture, want) {
		t.Fatalf("meta mixture %v, want %v", meta.Mixture, want)
	}
	var base map[string]any
	if b, err := os.ReadFile(basePath); err != nil || json.Unmarshal(b, &base) != nil {
		t.Fatalf("read base: %v", err)
	}
	base["notes"] = "kept"
	if b, err := json.Marshal(base); err != nil || os.WriteFile(basePath, b, 0600) != nil {
		t.Fatalf("write base: %v", err)
	}
	fusedPath := filepath.Join(dir, "fused.json")
	if err := run([]string{"fuse", "-base", basePath, "-training", corpusPath, "-budget", "296", "-min-count", "1", "-out", fusedPath}); err != nil {
		t.Fatalf("fuse: %v", err)
	}
	var fused map[string]any
	if b, err := os.ReadFile(fusedPath); err != nil || json.Unmarshal(b, &fused) != nil {
		t.Fatalf("read fused: %v", err)
	}
	if fused["notes"] != "kept" || fused["version"] != 2.0 {
		t.Fatalf("fused notes=%v version=%v", fused["notes"], fused["version"])
	}
	if err := run([]string{"compile", fusedPath}); err != nil {
		t.Fatalf("compile: %v", err)
	}
	binPath := tokenizer.CompiledPath(fusedPath)
	tok, err := tokenizer.Load(binPath)
	if err != nil {
		t.Fatalf("load compiled .bntok: %v", err)
	}
	if tok.VocabSize() <= 290 {
		t.Fatalf("expected fused vocab > 290, got %d", tok.VocabSize())
	}
	sample := "আমি বাংলা বলি ami bangla boli"
	got, err := tok.Decode(tok.Encode(sample))
	if err != nil || got != sample {
		t.Fatalf("round-trip failed: %q err=%v", got, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "fused.provenance.json")); err != nil {
		t.Fatalf("missing provenance file: %v", err)
	}
	customPath := filepath.Join(dir, "custom.json")
	if err := run([]string{"train", "-algorithm", "bpe", "-vocab", "290", "-mixture", "custom=1.0", "-input", corpusPath, "-out", customPath}); err != nil {
		t.Fatalf("train -mixture custom=1.0: %v", err)
	}
	if err := run([]string{"train", "-balanced", "-mixture", "auto", "-input", corpusPath, "-out", customPath}); err == nil {
		t.Fatal("expected error combining -balanced and -mixture")
	}
	if err := run([]string{"train", "-mixture", "custom=1,custom=2", "-input", corpusPath, "-out", customPath}); err == nil {
		t.Fatal("expected error for a repeated mixture bucket")
	}
}

func TestFuseCollisionAndCaseVariantKeys(t *testing.T) {
	dir := t.TempDir()
	corpusPath := filepath.Join(dir, "train.jsonl")
	records := "{\"text\":\"আমি বাংলা বলি\",\"bucket\":\"custom\",\"group\":\"g1\",\"source\":\"test\",\"split\":\"train\"}\n"
	if err := os.WriteFile(corpusPath, []byte(records), 0600); err != nil {
		t.Fatal(err)
	}
	basePath := filepath.Join(dir, "base.json")
	if err := run([]string{"train", "-algorithm", "bpe", "-vocab", "272", "-mixture", "auto", "-input", corpusPath, "-out", basePath}); err != nil {
		t.Fatal(err)
	}
	// Collision with -base or -training must fail without overwriting -base.
	beforeBase, err := os.ReadFile(basePath)
	if err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"fuse", "-base", basePath, "-training", corpusPath, "-budget", "294", "-min-count", "1", "-out", basePath}); err == nil {
		t.Fatal("expected error when -out equals -base")
	}
	if err := run([]string{"fuse", "-base", basePath, "-training", corpusPath, "-budget", "294", "-min-count", "1", "-out", corpusPath}); err == nil {
		t.Fatal("expected error when -out equals -training")
	}
	afterBase, err := os.ReadFile(basePath)
	if err != nil {
		t.Fatal(err)
	}
	if string(beforeBase) != string(afterBase) {
		t.Fatal("base model was modified on colliding fuse call")
	}

	// Base JSON with differently cased duplicate "pieces" / "PIECES" must keep
	// the exact vocabulary used during fusion when reloaded.
	aliasBase := filepath.Join(dir, "alias-base.json")
	aliasJSON := `{
		"version": 1,
		"algorithm": "bpe",
		"normalization": "nfc-whitespace-v1",
		"pieces": [{"text": "a", "score": 0}],
		"PIECES": [{"text": "আ", "score": 0}, {"text": "ম", "score": 0}, {"text": "ি", "score": 0}],
		"extra": "keep"
	}`
	if err := os.WriteFile(aliasBase, []byte(aliasJSON), 0600); err != nil {
		t.Fatal(err)
	}
	aliasOut := filepath.Join(dir, "alias-fused.json")
	if err := run([]string{"fuse", "-base", aliasBase, "-training", corpusPath, "-budget", "266", "-min-count", "1", "-out", aliasOut}); err != nil {
		t.Fatalf("fuse with alias key: %v", err)
	}
	tok, err := tokenizer.Load(aliasOut)
	if err != nil {
		t.Fatalf("reload fused alias model: %v", err)
	}
	pieces, _ := tok.Vocabulary()
	if len(pieces) != 3 || pieces[0] != "আ" {
		t.Fatalf("fused model reloaded wrong pieces: %v", pieces)
	}
}

func TestFuseRejectsNonV1BaseBeforeScanningCorpus(t *testing.T) {
	dir := t.TempDir()
	v3Base := filepath.Join(dir, "v3-base.json")
	model := tokenizer.Model{
		Version:       3,
		Algorithm:     "bpe",
		Normalization: tokenizer.Normalization,
		PreTokenizer:  tokenizer.PreTokenizerUnicodeV1,
		Pieces:        []tokenizer.Piece{{Text: " "}, {Text: "a"}, {Text: " a"}},
		Merges:        []tokenizer.Merge{{Left: 0, Right: 1, Result: 2}},
	}
	if err := model.Save(v3Base); err != nil {
		t.Fatal(err)
	}
	// Point -training at a nonexistent file to prove fuse rejects Version != 1
	// up front before touching or scanning the training corpus.
	missingCorpus := filepath.Join(dir, "does-not-exist.jsonl")
	outPath := filepath.Join(dir, "fused.json")
	err := run([]string{"fuse", "-base", v3Base, "-training", missingCorpus, "-budget", "300", "-out", outPath})
	if err == nil {
		t.Fatal("expected fuse to reject version 3 base model")
	}
	if os.IsNotExist(err) {
		t.Fatalf("fuse scanned corpus instead of rejecting non-v1 base up front: %v", err)
	}
	if _, statErr := os.Stat(outPath); !os.IsNotExist(statErr) {
		t.Fatalf("unexpected output written on failed fuse: %v", statErr)
	}
}
