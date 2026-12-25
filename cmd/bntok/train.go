package main

import (
	"bytes"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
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
	out := f.String("out", "", "output model (default models/<algorithm>-<vocab>.json)")
	vocab := f.Int("vocab", 32000, "total vocabulary including 260 reserved/byte IDs")
	seed := f.Int("seed-size", 64000, "initial vocabulary size")
	em := f.Int("em", 2, "EM iterations per pruning round")
	length := f.Int("max-piece-runes", 12, "maximum learned piece length")
	balanced := f.Bool("balanced", false, "use 25/25/25/25 rather than 40/25/25/10 sentence mixture")
	mixtureSpec := f.String("mixture", "", "custom bucket weights as 'b1=w1,b2=w2' or 'auto' for equal weights over observed buckets")
	pretok := f.String("pretok", "", "v3 BPE pre-tokenizer: 'leadspace' or 'unicode-v1'")
	stage1Vocab := f.Int("stage1-vocab", 0, "optional v3 SuperBPE stage-1 vocabulary size before cross-word stage-2 merges")
	stage2Length := f.Int("stage2-max-piece-runes", 24, "maximum piece length in runes for stage-2 SuperBPE merges")
	stage2WordOnly := f.Bool("stage2-word-only", false, "restrict stage-2 SuperBPE merges to letter/word pieces only (no punctuation/digits)")
	stage2WordPunct := f.Bool("stage2-word-punct", false, "allow stage-2 SuperBPE merges over words plus a single trailing sentence punctuation mark (।.,?!)")
	minCharCount := f.Int("min-char-count", 0, "minimum weighted count for rare non-ASCII/non-Bengali base characters in v3 BPE (0 keeps all)")
	cacheLimit := f.Int("cache-words", 64000, "maximum cached training chunks for v3 models")
	if err := f.Parse(args); err != nil {
		return err
	}
	if *algorithm != "unigram" && *algorithm != "bpe" {
		return fmt.Errorf("unknown algorithm %q", *algorithm)
	}
	if *pretok != "" && *algorithm != "bpe" {
		return fmt.Errorf("-pretok requires -algorithm bpe")
	}
	if *minCharCount < 0 {
		return fmt.Errorf("-min-char-count (%d) must not be negative", *minCharCount)
	}
	if *minCharCount > 0 && *pretok == "" {
		return fmt.Errorf("-min-char-count requires -pretok")
	}
	if *cacheLimit < 0 {
		return fmt.Errorf("-cache-words (%d) must not be negative", *cacheLimit)
	}
	if *stage2Length < 1 {
		return fmt.Errorf("-stage2-max-piece-runes (%d) must be at least 1", *stage2Length)
	}
	if *out == "" {
		*out = fmt.Sprintf("models/%s-%d.json", *algorithm, *vocab)
	}
	if *balanced && *mixtureSpec != "" {
		return fmt.Errorf("-balanced and -mixture cannot be combined")
	}
	if *stage2WordOnly && *stage2WordPunct {
		return fmt.Errorf("-stage2-word-only and -stage2-word-punct cannot be combined")
	}
	useStage2 := *pretok != "" && *stage1Vocab > 0 && *stage1Vocab < *vocab
	if (*stage2WordOnly || *stage2WordPunct) && !useStage2 {
		return fmt.Errorf("stage-2 merge restrictions require -pretok and 0 < -stage1-vocab < -vocab")
	}
	if *stage1Vocab > 0 && *pretok == "" {
		return fmt.Errorf("-stage1-vocab requires -pretok")
	}
	if *stage1Vocab > *vocab {
		return fmt.Errorf("-stage1-vocab (%d) must not exceed -vocab (%d)", *stage1Vocab, *vocab)
	}
	metaPath := *out + ".meta.json"
	if err := checkOutputPaths(*out, metaPath, *input); err != nil {
		return err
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
	started := time.Now()
	var m tokenizer.Model
	var err error
	if *pretok != "" {
		var counts map[string]float64
		var rawCounts map[string]int
		counts, rawCounts, mixture, err = corpus.PreTokenCounts(*input, *pretok, mixture)
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "training v3 (%s) on %d distinct chunks\n", *pretok, len(counts))
		s1Vocab := *vocab
		if *stage1Vocab > 0 {
			s1Vocab = *stage1Vocab
		}
		m, err = tokenizer.TrainBPEv3Config(counts, tokenizer.BPEConfig{
			PreTokenizer:  *pretok,
			VocabSize:     s1Vocab,
			MaxPieceRunes: *length,
			MinCharCount:  *minCharCount,
			RawCounts:     rawCounts,
			Log:           os.Stderr,
		})
		if err != nil {
			return err
		}
		m.CacheWords = selectCacheWords(m.Pieces, rawCounts, *cacheLimit)
		if useStage2 {
			stage1Tok, tokErr := tokenizer.New(m)
			if tokErr != nil {
				return tokErr
			}
			mode := tokenizer.Stage2Unrestricted
			switch {
			case *stage2WordOnly:
				mode = tokenizer.Stage2WordOnly
			case *stage2WordPunct:
				mode = tokenizer.Stage2WordPunct
			}
			fmt.Fprintf(os.Stderr, "encoding stage-2 SuperBPE sequences (stage1=%d -> target=%d, wordOnly=%v, wordPunct=%v)\n", *stage1Vocab, *vocab, *stage2WordOnly, *stage2WordPunct)
			seqs, seqErr := corpus.WeightedStage1Sequences(*input, stage1Tok, mixture, 64)
			if seqErr != nil {
				return seqErr
			}
			fmt.Fprintf(os.Stderr, "training stage-2 SuperBPE on %d windows\n", len(seqs))
			m, err = tokenizer.TrainSuperBPEStage2Mode(m, seqs, *vocab, *stage2Length, mode, os.Stderr)
			if err != nil {
				return err
			}
		}
	} else {
		var counts map[string]float64
		counts, mixture, err = corpus.WordCounts(*input, mixture)
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "training on %d distinct words\n", len(counts))
		if *algorithm == "unigram" {
			m, err = tokenizer.Train(counts, tokenizer.TrainConfig{VocabSize: *vocab, SeedSize: *seed, MaxPieceRunes: *length, EMIterations: *em, Log: os.Stderr})
		} else {
			m, err = tokenizer.TrainBPE(counts, *vocab, *length, os.Stderr)
		}
		if err != nil {
			return err
		}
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
	metaFields := map[string]any{
		"version":          m.Version,
		"algorithm":        *algorithm,
		"vocabulary":       len(m.Pieces) + tokenizer.PieceOffset,
		"max_piece_runes":  *length,
		"mixture":          mixture,
		"weight_unit":      "equal sentence mass; inverse word-count within each sentence",
		"train_sha256":     hash,
		"model_sha256":     modelHash,
		"go":               runtime.Version(),
		"os":               runtime.GOOS,
		"arch":             runtime.GOARCH,
		"training_seconds": time.Since(started).Seconds(),
	}
	if *algorithm == "unigram" {
		metaFields["seed_size"] = *seed
		metaFields["em_iterations"] = *em
	}
	if *pretok != "" {
		metaFields["pre_tokenizer"] = m.PreTokenizer
		metaFields["stage1_merges"] = m.Stage1Merges
		metaFields["cache_words"] = len(m.CacheWords)
		metaFields["cache_words_limit"] = *cacheLimit
		if *minCharCount > 0 {
			metaFields["min_char_count"] = *minCharCount
		}
	}
	if useStage2 {
		metaFields["stage1_vocab"] = *stage1Vocab
		metaFields["stage2_word_only"] = *stage2WordOnly
		metaFields["stage2_word_punct"] = *stage2WordPunct
		metaFields["stage2_max_piece_runes"] = *stage2Length
	}
	var meta bytes.Buffer
	if err := writeJSON(&meta, metaFields); err != nil {
		return err
	}
	return atomicfile.Write(metaPath, meta.Bytes(), 0644)
}

func validV3CacheWord(w string) bool {
	if len(w) == 0 || len(w) > 1024 {
		return false
	}
	rest := w
	if rest[0] == ' ' {
		rest = rest[1:]
	}
	return rest != "" && !strings.Contains(rest, " ") && rest == tokenizer.Normalize(rest)
}

// selectCacheWords returns up to limit of the most frequent counted chunks that
// are valid cache words and not already pieces, ties in lexical order. The
// result is never nil, so it marshals as a JSON array.
func selectCacheWords(pieces []tokenizer.Piece, counts map[string]int, limit int) []string {
	pieceSet := make(map[string]struct{}, len(pieces))
	for _, p := range pieces {
		pieceSet[p.Text] = struct{}{}
	}
	cands := make([]string, 0, len(counts))
	for w := range counts {
		if _, ok := pieceSet[w]; ok || !validV3CacheWord(w) {
			continue
		}
		cands = append(cands, w)
	}
	sort.Slice(cands, func(i, j int) bool {
		if counts[cands[i]] != counts[cands[j]] {
			return counts[cands[i]] > counts[cands[j]]
		}
		return cands[i] < cands[j]
	})
	return cands[:min(len(cands), max(limit, 0))]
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
