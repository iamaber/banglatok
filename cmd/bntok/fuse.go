package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/iamaber/banglatok/corpus"
	"github.com/iamaber/banglatok/internal/atomicfile"
	"github.com/iamaber/banglatok/tokenizer"
)

func fuse(f *flag.FlagSet, args []string) error {
	basePath := f.String("base", "", "base unfused BPE model JSON")
	trainingPath := f.String("training", "data/processed/train.jsonl", "training split JSONL")
	budget := f.Int("budget", 0, "total vocabulary size including fused IDs")
	minCount := f.Int("min-count", 2, "minimum word-initial frequency for a fused ID")
	cacheLimit := f.Int("cache-words", 64000, "maximum cached training words")
	outPath := f.String("out", "", "output fused model JSON")
	if err := f.Parse(args); err != nil {
		return err
	}
	if *basePath == "" || *outPath == "" || *budget <= 0 || *minCount < 1 || *cacheLimit < 0 {
		return fmt.Errorf("usage: bntok fuse -base BASE.json -budget N -out OUT.json [-training FILE] [-min-count 2] [-cache-words 64000]")
	}
	provPath := strings.TrimSuffix(*outPath, filepath.Ext(*outPath)) + ".provenance.json"
	if err := checkFusePaths(*outPath, provPath, *basePath, *trainingPath); err != nil {
		return err
	}
	raw, err := os.ReadFile(*basePath)
	if err != nil {
		return err
	}
	var base tokenizer.Model
	if err := json.Unmarshal(raw, &base); err != nil {
		return err
	}
	if base.Version != 1 || base.Algorithm != "bpe" || len(base.SpaceFusion) > 0 {
		return fmt.Errorf("base must be an unfused version 1 BPE model")
	}
	tok, err := tokenizer.New(base)
	if err != nil {
		return err
	}
	baseVocab := tok.VocabSize()
	if *budget <= baseVocab {
		return fmt.Errorf("budget (%d) must exceed the base vocabulary (%d)", *budget, baseVocab)
	}
	baseHash := fmt.Sprintf("%x", sha256.Sum256(raw))
	trainHash, err := corpus.FileHash(*trainingPath)
	if err != nil {
		return err
	}
	const spaceID = tokenizer.ByteOffset + 32
	starts := map[int]int{}
	words := map[string]int{}
	var buf []int
	err = corpus.Read(*trainingPath, func(r corpus.Record) error {
		if r.Split != "train" {
			return fmt.Errorf("fusion and cache must use training records only")
		}
		normText := tokenizer.Normalize(r.Text)
		buf = tok.AppendEncode(buf[:0], normText)
		for i := 0; i+1 < len(buf); i++ {
			if buf[i] == spaceID {
				starts[buf[i+1]]++
			}
		}
		for _, w := range strings.Fields(normText) {
			if len(w) <= 1024 {
				words[w]++
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	ranked := make([]int, 0, len(starts))
	for id, c := range starts {
		if c >= *minCount {
			ranked = append(ranked, id)
		}
	}
	sort.Slice(ranked, func(i, j int) bool {
		if starts[ranked[i]] != starts[ranked[j]] {
			return starts[ranked[i]] > starts[ranked[j]]
		}
		return ranked[i] < ranked[j]
	})
	if maxFusion := *budget - baseVocab; len(ranked) > maxFusion {
		ranked = ranked[:maxFusion]
	}
	pieceSet := make(map[string]struct{}, len(base.Pieces))
	for _, p := range base.Pieces {
		pieceSet[p.Text] = struct{}{}
	}
	cacheCandidates := make([]string, 0, len(words))
	for w := range words {
		if _, ok := pieceSet[w]; !ok {
			cacheCandidates = append(cacheCandidates, w)
		}
	}
	sort.Slice(cacheCandidates, func(i, j int) bool {
		if words[cacheCandidates[i]] != words[cacheCandidates[j]] {
			return words[cacheCandidates[i]] > words[cacheCandidates[j]]
		}
		return cacheCandidates[i] < cacheCandidates[j]
	})
	if len(cacheCandidates) > *cacheLimit {
		cacheCandidates = cacheCandidates[:*cacheLimit]
	}
	fused := base
	fused.Version = 2
	fused.SpaceFusion = ranked
	fused.CacheWords = cacheCandidates
	verified, err := tokenizer.New(fused)
	if err != nil {
		return err
	}
	// Keep unrelated raw JSON fields while serializing all known Model fields
	// canonically from the validated struct (removing any case-variant aliases).
	fields := map[string]json.RawMessage{}
	if err := json.Unmarshal(raw, &fields); err != nil {
		return err
	}
	for key := range fields {
		switch strings.ToLower(key) {
		case "version", "algorithm", "normalization", "pieces", "merges", "cache_words", "space_fusion":
			delete(fields, key)
		}
	}
	known := map[string]any{
		"version":       fused.Version,
		"algorithm":     fused.Algorithm,
		"normalization": fused.Normalization,
		"pieces":        fused.Pieces,
		"space_fusion":  ranked,
		"cache_words":   cacheCandidates,
	}
	if len(fused.Merges) > 0 {
		known["merges"] = fused.Merges
	}
	for key, value := range known {
		if fields[key], err = json.Marshal(value); err != nil {
			return err
		}
	}
	out, err := json.Marshal(fields)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(*outPath), 0755); err != nil {
		return err
	}
	if err := atomicfile.Write(*outPath, out, 0644); err != nil {
		return err
	}
	outHash, err := corpus.FileHash(*outPath)
	if err != nil {
		return err
	}
	provenance := map[string]any{
		"artifact":         filepath.Base(*outPath),
		"sha256":           outHash,
		"base":             filepath.Base(*basePath),
		"base_sha256":      baseHash,
		"training_sha256":  trainHash,
		"vocabulary":       verified.VocabSize(),
		"fusion_ids":       len(ranked),
		"fusion_selection": fmt.Sprintf("word-initial base IDs by training frequency, count >= %d, ID tie break", *minCount),
		"cache_words":      len(cacheCandidates),
		"cache_selection":  "training word frequency descending, lexical tie break, excluding learned pieces, at most 1024 UTF-8 bytes",
	}
	var prov bytes.Buffer
	if err := writeJSON(&prov, provenance); err != nil {
		return err
	}
	if err := atomicfile.Write(provPath, prov.Bytes(), 0644); err != nil {
		return err
	}
	_, err = os.Stdout.Write(prov.Bytes())
	return err
}

func checkFusePaths(outPath, provPath, basePath, trainingPath string) error {
	for _, out := range []string{outPath, provPath} {
		for _, in := range []string{basePath, trainingPath} {
			if samePath(out, in) {
				return fmt.Errorf("output path %q must not match input path %q", out, in)
			}
		}
	}
	if samePath(outPath, provPath) {
		return fmt.Errorf("output path %q collides with provenance path %q", outPath, provPath)
	}
	return nil
}

func samePath(a, b string) bool {
	if ia, errA := os.Stat(a); errA == nil {
		if ib, errB := os.Stat(b); errB == nil && os.SameFile(ia, ib) {
			return true
		}
	}
	ca, errA := canonicalPath(a)
	cb, errB := canonicalPath(b)
	return errA == nil && errB == nil && ca == cb
}

func canonicalPath(p string) (string, error) {
	abs, err := filepath.Abs(p)
	if err != nil {
		return "", err
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return resolved, nil
	}
	return filepath.Clean(abs), nil
}
