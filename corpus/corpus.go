// Package corpus prepares provenance-preserving, grouped tokenizer splits.
package corpus

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/iamaber/banglatok/internal/atomicfile"
	"github.com/iamaber/banglatok/tokenizer"
)

type Record struct {
	Text        string `json:"text"`
	Bucket      string `json:"bucket"`
	Source      string `json:"source"`
	Group       string `json:"group"`
	Attribution string `json:"attribution"`
	Split       string `json:"split,omitempty"`
}

type Stats struct {
	Input      int            `json:"input_records"`
	Rejected   int            `json:"quality_rejected"`
	Duplicates int            `json:"duplicates_removed"`
	NearLinks  int            `json:"near_duplicate_links"`
	Counts     map[string]int `json:"split_bucket_records"`
	Characters map[string]int `json:"split_bucket_characters"`
}

// Key produces a key for deduplication and split overlap checks. It ignores
// punctuation, case and whitespace differences without changing training text.
func Key(s string) string {
	return keyNormalized(tokenizer.Normalize(s))
}

func keyNormalized(s string) string {
	var b strings.Builder
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsNumber(r) || unicode.IsMark(r) {
			b.WriteRune(unicode.ToLower(r))
		}
	}
	return b.String()
}

// Prepare groups paired forms, article paragraphs, exact canonical duplicates,
// and long-text SimHash neighbors before assigning splits. An official test or
// validation assignment takes precedence over the hash for the entire group.
func Prepare(records []Record, out string) (Stats, error) {
	st := Stats{Input: len(records), Counts: map[string]int{}, Characters: map[string]int{}}
	prepared, err := prepareRecords(records, &st)
	if err != nil {
		return st, err
	}
	if err := os.MkdirAll(out, 0755); err != nil {
		return st, err
	}
	// Encode every file before replacing any, then replace each one atomically.
	splits := []string{"train", "validation", "test"}
	buffers := map[string]*bytes.Buffer{}
	encoders := map[string]*json.Encoder{}
	for _, s := range splits {
		buffers[s] = &bytes.Buffer{}
		encoders[s] = json.NewEncoder(buffers[s])
	}
	st.Rejected, st.Duplicates = prepared.rejected, prepared.duplicates
	for _, r := range prepared.records {
		if err := encoders[r.Split].Encode(r); err != nil {
			return st, err
		}
		k := r.Split + "/" + r.Bucket
		st.Counts[k]++
		st.Characters[k] += utf8.RuneCountInString(r.Text)
	}
	stats, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return st, err
	}
	for _, s := range splits {
		if err := atomicfile.Write(filepath.Join(out, s+".jsonl"), buffers[s].Bytes(), 0644); err != nil {
			return st, err
		}
	}
	// Statistics go last, so they never describe splits that were not written.
	err = atomicfile.Write(filepath.Join(out, "stats.json"), stats, 0644)
	return st, err
}

func Read(path string, fn func(Record) error) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	s.Buffer(make([]byte, 65536), 4<<20)
	for s.Scan() {
		var r Record
		if err := json.Unmarshal(s.Bytes(), &r); err != nil {
			return err
		}
		if err := fn(r); err != nil {
			return err
		}
	}
	return s.Err()
}

// readTraining is Read for fitting: it refuses records of any other split.
func readTraining(path string, fn func(Record) error) error {
	return Read(path, func(r Record) error {
		if r.Split != "train" {
			return fmt.Errorf("refusing to fit on split %q", r.Split)
		}
		return fn(r)
	})
}

// WordCounts gives each sentence equal mass within its bucket, then applies
// explicit bucket weights. An empty mixture weights every observed bucket
// equally. It returns the counts and the weights it applied, and never infers
// Romanized Bangla from Latin script.
func WordCounts(path string, mixture map[string]float64) (map[string]float64, map[string]float64, error) {
	return mixtureCounts(path, mixture, func(_ []string, text string) []string {
		return strings.Fields(text)
	})
}

// mixtureCounts is WordCounts over the units that split appends to its first
// argument from a normalized sentence. Units over 64 runes are not counted.
func mixtureCounts(path string, mixture map[string]float64, split func([]string, string) []string) (map[string]float64, map[string]float64, error) {
	perBucket := map[string]map[string]float64{}
	sentences := map[string]int{}
	var units []string
	err := readTraining(path, func(r Record) error {
		norm := tokenizer.Normalize(r.Text)
		if norm == "" {
			return nil
		}
		units = split(units[:0], norm)
		if len(units) == 0 {
			return nil
		}
		if perBucket[r.Bucket] == nil {
			perBucket[r.Bucket] = map[string]float64{}
		}
		sentences[r.Bucket]++
		inv := 1 / float64(len(units))
		for _, u := range units {
			if utf8.RuneCountInString(u) <= 64 {
				perBucket[r.Bucket][u] += inv
			}
		}
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	return combineBuckets(perBucket, sentences, mixture)
}

func combineBuckets(perBucket map[string]map[string]float64, sentences map[string]int, mixture map[string]float64) (map[string]float64, map[string]float64, error) {
	if len(mixture) == 0 {
		if len(sentences) == 0 {
			return nil, nil, fmt.Errorf("empty training corpus")
		}
		mixture = make(map[string]float64, len(sentences))
		weight := 1.0 / float64(len(sentences))
		for bucket := range sentences {
			mixture[bucket] = weight
		}
	}
	buckets := make([]string, 0, len(mixture))
	for bucket := range mixture {
		buckets = append(buckets, bucket)
	}
	sort.Strings(buckets)
	for bucket, n := range sentences {
		if _, ok := mixture[bucket]; !ok {
			return nil, nil, fmt.Errorf("bucket %q has %d training records but no mixture weight", bucket, n)
		}
	}
	counts := map[string]float64{}
	for _, bucket := range buckets {
		weight := mixture[bucket]
		if weight <= 0 || math.IsNaN(weight) || math.IsInf(weight, 0) {
			return nil, nil, fmt.Errorf("nonpositive mixture weight")
		}
		if sentences[bucket] == 0 {
			return nil, nil, fmt.Errorf("missing required bucket %s", bucket)
		}
		for w, n := range perBucket[bucket] {
			counts[w] += n * weight * 1e6 / float64(sentences[bucket])
		}
	}
	return counts, mixture, nil
}

// PreTokenCounts is the version 3 equivalent of WordCounts. It splits each
// normalized sentence with preTokenizer and attaches leading spaces. It uses
// the same weights as WordCounts and returns raw chunk counts for CacheWords.
func PreTokenCounts(path, preTokenizer string, mixture map[string]float64) (map[string]float64, map[string]int, map[string]float64, error) {
	if !tokenizer.ValidPreTokenizer(preTokenizer) {
		return nil, nil, nil, fmt.Errorf("unknown pre-tokenizer %q", preTokenizer)
	}
	rawCounts := map[string]int{}
	counts, mixture, err := mixtureCounts(path, mixture, func(chunks []string, text string) []string {
		tokenizer.PreTokenize(preTokenizer, text, func(hasSpace bool, tok string) {
			if hasSpace {
				tok = " " + tok
			}
			if len(tok) <= 1024 {
				rawCounts[tok]++
			}
			chunks = append(chunks, tok)
		})
		return chunks
	})
	if err != nil {
		return nil, nil, nil, err
	}
	return counts, rawCounts, mixture, nil
}

// WeightedStage1Sequences encodes training records with stage1. It splits the
// output at byte fallback tokens and limits each window to maxWindow tokens.
// It retains the bucket mixture weights for stage 2 SuperBPE training.
func WeightedStage1Sequences(path string, stage1 *tokenizer.Tokenizer, mixture map[string]float64, maxWindow int) ([]tokenizer.WeightedTokens, error) {
	if maxWindow < 2 {
		maxWindow = 64
	}
	bucketCounts := map[string]int{}
	var out []tokenizer.WeightedTokens
	// A window's weight divides by its bucket's record count, known only after
	// the last record: until then Weight holds the record's token count.
	var buckets []string
	var buf, seg []int
	err := readTraining(path, func(r Record) error {
		norm := tokenizer.Normalize(r.Text)
		if norm == "" {
			return nil
		}
		bucketCounts[r.Bucket]++
		if weight, ok := mixture[r.Bucket]; !ok || weight <= 0 {
			return nil
		}
		buf = stage1.AppendEncode(buf[:0], norm)
		flush := func() {
			if len(seg) >= 2 {
				out = append(out, tokenizer.WeightedTokens{
					IDs:    append([]int(nil), seg...),
					Weight: float64(len(buf)),
				})
				buckets = append(buckets, r.Bucket)
			}
			seg = seg[:0]
		}
		for _, id := range buf {
			if id < tokenizer.PieceOffset {
				flush()
				continue
			}
			seg = append(seg, id-tokenizer.PieceOffset)
			if len(seg) >= maxWindow {
				flush()
			}
		}
		flush()
		return nil
	})
	if err != nil {
		return nil, err
	}
	for i, bucket := range buckets {
		out[i].Weight = mixture[bucket] * 1e6 / float64(bucketCounts[bucket]) / out[i].Weight
	}
	return out, nil
}
