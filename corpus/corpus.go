// Package corpus prepares provenance-preserving, grouped tokenizer splits.
package corpus

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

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

// Key catches punctuation, case and whitespace variants without changing the
// text used for fitting. It is a leakage and deduplication key, not inference
// normalization.
func Key(s string) string {
	var b strings.Builder
	for _, r := range tokenizer.Normalize(s) {
		if unicode.IsLetter(r) || unicode.IsNumber(r) || unicode.IsMark(r) {
			b.WriteRune(unicode.ToLower(r))
		}
	}
	return b.String()
}

// Prepare groups paired forms, article paragraphs, exact canonical duplicates,
// and long-text SimHash neighbors before assigning splits. Official test/dev
// membership wins over hash assignment and propagates to connected forms.
func Prepare(records []Record, out string) (Stats, error) {
	st := Stats{Input: len(records), Counts: map[string]int{}, Characters: map[string]int{}}
	prepared, err := prepareRecords(records, &st)
	if err != nil {
		return st, err
	}
	if err := os.MkdirAll(out, 0755); err != nil {
		return st, err
	}
	files := map[string]*os.File{}
	writers := map[string]*bufio.Writer{}
	encoders := map[string]*json.Encoder{}
	for _, s := range []string{"train", "validation", "test"} {
		f, err := os.Create(filepath.Join(out, s+".jsonl"))
		if err != nil {
			return st, err
		}
		files[s] = f
		defer f.Close()
		writers[s] = bufio.NewWriter(f)
		encoders[s] = json.NewEncoder(writers[s])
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
	for s, w := range writers {
		if err := w.Flush(); err != nil {
			return st, err
		}
		if err := files[s].Sync(); err != nil {
			return st, err
		}
	}
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return st, err
	}
	err = os.WriteFile(filepath.Join(out, "stats.json"), b, 0644)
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

// WordCounts gives each sentence equal mass within its bucket, then applies
// explicit bucket weights. An empty mixture weights every observed bucket
// equally. It returns the counts and the weights it applied, and never infers
// Romanized Bangla from Latin script.
func WordCounts(path string, mixture map[string]float64) (map[string]float64, map[string]float64, error) {
	perBucket := map[string]map[string]float64{}
	sentences := map[string]int{}
	err := Read(path, func(r Record) error {
		if r.Split != "train" {
			return fmt.Errorf("refusing to fit on split %q", r.Split)
		}
		if perBucket[r.Bucket] == nil {
			perBucket[r.Bucket] = map[string]float64{}
		}
		words := strings.Fields(tokenizer.Normalize(r.Text))
		if len(words) == 0 {
			return nil
		}
		sentences[r.Bucket]++
		for _, w := range words {
			if utf8.RuneCountInString(w) <= 64 {
				perBucket[r.Bucket][w] += 1 / float64(len(words))
			}
		}
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	counts := map[string]float64{}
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

// PreTokenCounts is the Version 3 counterpart to WordCounts: it partitions each
// normalized sentence with preTokenizer, attaches leading spaces, applies the
// same sentence-equal bucket weighting, and also returns raw chunk frequencies
// for selecting CacheWords.
func PreTokenCounts(path, preTokenizer string, mixture map[string]float64) (map[string]float64, map[string]int, map[string]float64, error) {
	if !tokenizer.ValidPreTokenizer(preTokenizer) {
		return nil, nil, nil, fmt.Errorf("unknown pre-tokenizer %q", preTokenizer)
	}
	perBucket := map[string]map[string]float64{}
	rawCounts := map[string]int{}
	sentences := map[string]int{}
	var chunks []string
	err := Read(path, func(r Record) error {
		if r.Split != "train" {
			return fmt.Errorf("refusing to fit on split %q", r.Split)
		}
		if perBucket[r.Bucket] == nil {
			perBucket[r.Bucket] = map[string]float64{}
		}
		norm := tokenizer.Normalize(r.Text)
		if norm == "" {
			return nil
		}
		chunks = chunks[:0]
		tokenizer.PreTokenize(preTokenizer, norm, func(hasSpace bool, tok string) {
			if hasSpace {
				chunks = append(chunks, " "+tok)
			} else {
				chunks = append(chunks, tok)
			}
		})
		if len(chunks) == 0 {
			return nil
		}
		sentences[r.Bucket]++
		inv := 1 / float64(len(chunks))
		for _, c := range chunks {
			if len(c) <= 1024 {
				rawCounts[c]++
			}
			if utf8.RuneCountInString(c) <= 64 {
				perBucket[r.Bucket][c] += inv
			}
		}
		return nil
	})
	if err != nil {
		return nil, nil, nil, err
	}
	counts := map[string]float64{}
	if len(mixture) == 0 {
		if len(sentences) == 0 {
			return nil, nil, nil, fmt.Errorf("empty training corpus")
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
	for _, bucket := range buckets {
		weight := mixture[bucket]
		if weight <= 0 || math.IsNaN(weight) || math.IsInf(weight, 0) {
			return nil, nil, nil, fmt.Errorf("nonpositive mixture weight")
		}
		if sentences[bucket] == 0 {
			return nil, nil, nil, fmt.Errorf("missing required bucket %s", bucket)
		}
		for w, n := range perBucket[bucket] {
			counts[w] += n * weight * 1e6 / float64(sentences[bucket])
		}
	}
	return counts, rawCounts, mixture, nil
}

// WeightedStage1Sequences encodes each training record with stage1 and splits
// long sequences into windows of at most maxWindow tokens (breaking at any byte
// fallback token), preserving the bucket mixture weights for Stage-2 SuperBPE.
func WeightedStage1Sequences(path string, stage1 *tokenizer.Tokenizer, mixture map[string]float64, maxWindow int) ([]tokenizer.WeightedTokens, error) {
	if maxWindow < 2 {
		maxWindow = 64
	}
	bucketCounts := map[string]int{}
	err := Read(path, func(r Record) error {
		if r.Split != "train" {
			return fmt.Errorf("refusing to fit on split %q", r.Split)
		}
		if tokenizer.Normalize(r.Text) != "" {
			bucketCounts[r.Bucket]++
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	var out []tokenizer.WeightedTokens
	var buf []int
	err = Read(path, func(r Record) error {
		weight, ok := mixture[r.Bucket]
		if !ok || weight <= 0 || bucketCounts[r.Bucket] == 0 {
			return nil
		}
		norm := tokenizer.Normalize(r.Text)
		if norm == "" {
			return nil
		}
		buf = stage1.AppendEncode(buf[:0], norm)
		if len(buf) < 2 {
			return nil
		}
		// Give each sentence weight proportional to bucket weight / bucket sentences,
		// matching the equal-sentence-mass convention (scaled by 1/len(buf)).
		w := weight * 1e6 / float64(bucketCounts[r.Bucket]) / float64(len(buf))
		var seg []int
		flush := func() {
			if len(seg) >= 2 {
				out = append(out, tokenizer.WeightedTokens{
					IDs:    append([]int(nil), seg...),
					Weight: w,
				})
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
	return out, nil
}
