package main

import (
	"bytes"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/iamaber/banglatok/corpus"
	"github.com/iamaber/banglatok/internal/atomicfile"
	"github.com/iamaber/banglatok/tokenizer"
)

func train(f *flag.FlagSet, args []string) error {
	algorithm := f.String("algorithm", "unigram", "unigram or bpe")
	input := f.String("input", "data/processed/train.jsonl", "training records")
	out := f.String("out", "models/unigram-32000.json", "output model")
	vocab := f.Int("vocab", 32000, "total vocabulary including 260 reserved/byte IDs")
	seed := f.Int("seed-size", 64000, "initial vocabulary size")
	em := f.Int("em", 2, "EM iterations per pruning round")
	length := f.Int("max-piece-runes", 12, "maximum learned piece length")
	balanced := f.Bool("balanced", false, "use 25/25/25/25 rather than 40/25/25/10 sentence mixture")
	mixtureSpec := f.String("mixture", "", "custom bucket weights as 'b1=w1,b2=w2' or 'auto' for equal weights over observed buckets")
	if err := f.Parse(args); err != nil {
		return err
	}
	if *balanced && *mixtureSpec != "" {
		return fmt.Errorf("-balanced and -mixture cannot be combined")
	}
	var mixture map[string]float64
	switch {
	case *mixtureSpec == "auto":
		mixture = nil
	case *mixtureSpec != "":
		var err error
		mixture, err = parseMixture(*mixtureSpec)
		if err != nil {
			return err
		}
	default:
		mixture = map[string]float64{"bangla": .4, "english": .25, "banglish": .25, "code-mixed": .1}
		if *balanced {
			for k := range mixture {
				mixture[k] = .25
			}
		}
	}
	counts, mixture, err := corpus.WordCounts(*input, mixture)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "training on %d distinct words\n", len(counts))
	started := time.Now()
	var m tokenizer.Model
	switch *algorithm {
	case "unigram":
		m, err = tokenizer.Train(counts, tokenizer.TrainConfig{VocabSize: *vocab, SeedSize: *seed, MaxPieceRunes: *length, EMIterations: *em, Log: os.Stderr})
	case "bpe":
		m, err = tokenizer.TrainBPE(counts, *vocab, *length, os.Stderr)
	default:
		return fmt.Errorf("unknown algorithm %q", *algorithm)
	}
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0755); err != nil {
		return err
	}
	if err := m.Save(*out); err != nil {
		return err
	}
	hash, err := corpus.FileHash(*input)
	if err != nil {
		return err
	}
	modelHash, err := corpus.FileHash(*out)
	if err != nil {
		return err
	}
	var meta bytes.Buffer
	if err := writeJSON(&meta, map[string]any{"algorithm": *algorithm, "vocabulary": len(m.Pieces) + tokenizer.PieceOffset, "seed_size": *seed, "em_iterations": *em, "max_piece_runes": *length, "mixture": mixture, "weight_unit": "equal sentence mass; inverse word-count within each sentence", "train_sha256": hash, "model_sha256": modelHash, "go": runtime.Version(), "os": runtime.GOOS, "arch": runtime.GOARCH, "training_seconds": time.Since(started).Seconds()}); err != nil {
		return err
	}
	return atomicfile.Write(*out+".meta.json", meta.Bytes(), 0644)
}

func parseMixture(spec string) (map[string]float64, error) {
	mixture := map[string]float64{}
	for _, entry := range strings.Split(spec, ",") {
		entry = strings.TrimSpace(entry)
		if entry == "" {
			continue
		}
		bucket, raw, ok := strings.Cut(entry, "=")
		bucket = strings.TrimSpace(bucket)
		if !ok || bucket == "" {
			return nil, fmt.Errorf("invalid mixture entry %q; expected bucket=weight", entry)
		}
		weight, err := strconv.ParseFloat(strings.TrimSpace(raw), 64)
		if err != nil || weight <= 0 || math.IsNaN(weight) || math.IsInf(weight, 0) {
			return nil, fmt.Errorf("invalid mixture weight for %q", bucket)
		}
		if _, seen := mixture[bucket]; seen {
			return nil, fmt.Errorf("duplicate mixture bucket %q", bucket)
		}
		mixture[bucket] = weight
	}
	if len(mixture) == 0 {
		return nil, fmt.Errorf("empty mixture specification")
	}
	return mixture, nil
}
