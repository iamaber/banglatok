// Command diagnose measures vocabulary-vs-merge-order gaps (exact shortest-path
// DP oracle over the same vocabulary respecting word boundaries and space
// fusion), base-vs-fused ID utilization, and optional simulated space fusion
// for Unigram models.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"

	"github.com/iamaber/banglatok/corpus"
	"github.com/iamaber/banglatok/tokenizer"
)

type trieNode struct {
	children map[byte]*trieNode
	pieceID  int // -1 if none; otherwise external ID (PieceOffset + idx)
}

func buildTrie(m tokenizer.Model) *trieNode {
	root := &trieNode{}
	for idx, p := range m.Pieces {
		cur := root
		for i := 0; i < len(p.Text); i++ {
			b := p.Text[i]
			if cur.children == nil {
				cur.children = map[byte]*trieNode{}
			}
			nxt := cur.children[b]
			if nxt == nil {
				nxt = &trieNode{pieceID: -1}
				cur.children[b] = nxt
			}
			cur = nxt
		}
		cur.pieceID = tokenizer.PieceOffset + idx
	}
	return root
}

type bucketStats struct {
	Examples         int     `json:"examples"`
	Words            int     `json:"words"`
	ActualTokens     int     `json:"actual_tokens"`
	OracleTokens     int     `json:"oracle_tokens"`
	ActualTPW        float64 `json:"actual_tpw"`
	OracleTPW        float64 `json:"oracle_tpw"`
	MergeOrderGapTPW float64 `json:"merge_order_gap_tpw"`
	MergeOrderGapPct float64 `json:"merge_order_gap_pct"`
	UnfusedSpaces    int     `json:"unfused_spaces"`
	UsedBaseIDs      int     `json:"used_base_ids"`
	UsedFusedIDs     int     `json:"used_fused_ids"`
	usedBase         map[int]struct{}
	usedFused        map[int]struct{}
}

func main() {
	modelPath := flag.String("model", "", "path to tokenizer JSON model")
	inputPath := flag.String("input", "", "path to validation JSONL")
	simFusionTrain := flag.String("sim-fusion-train", "", "optional train JSONL to simulate space fusion up to -sim-budget (useful for Unigram)")
	simBudget := flag.Int("sim-budget", 57925, "total vocab budget when simulating space fusion")
	flag.Parse()

	if *modelPath == "" || *inputPath == "" {
		fmt.Fprintln(os.Stderr, "usage: diagnose -model MODEL.json -input VAL.jsonl [-sim-fusion-train TRAIN.jsonl -sim-budget 57925]")
		os.Exit(2)
	}

	raw, err := os.ReadFile(*modelPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	var m tokenizer.Model
	if err := json.Unmarshal(raw, &m); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	tok, err := tokenizer.New(m)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	baseVocab := tokenizer.PieceOffset + len(m.Pieces)
	fusedSet := make(map[int]bool, len(m.SpaceFusion))
	for _, baseID := range m.SpaceFusion {
		fusedSet[baseID] = true
	}

	simFusion := false
	if *simFusionTrain != "" && len(m.SpaceFusion) == 0 && *simBudget > baseVocab {
		simFusion = true
		const spaceID = tokenizer.ByteOffset + 32
		starts := map[int]int{}
		var buf []int
		err := corpus.Read(*simFusionTrain, func(r corpus.Record) error {
			if r.Split != "train" {
				return nil
			}
			buf = tok.AppendEncode(buf[:0], r.Text)
			for i := 0; i+1 < len(buf); i++ {
				if buf[i] == spaceID {
					starts[buf[i+1]]++
				}
			}
			return nil
		})
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		ranked := make([]int, 0, len(starts))
		for id, c := range starts {
			if c >= 2 {
				ranked = append(ranked, id)
			}
		}
		sort.Slice(ranked, func(i, j int) bool {
			if starts[ranked[i]] != starts[ranked[j]] {
				return starts[ranked[i]] > starts[ranked[j]]
			}
			return ranked[i] < ranked[j]
		})
		maxFus := *simBudget - baseVocab
		if len(ranked) > maxFus {
			ranked = ranked[:maxFus]
		}
		for _, id := range ranked {
			fusedSet[id] = true
		}
	}

	root := buildTrie(m)
	const spaceID = tokenizer.ByteOffset + 32

	// Cache oracle cost per (word, precededBySpace) since vocabulary words repeat heavily.
	type cacheKey struct {
		word  string
		space bool
	}
	oracleCache := map[cacheKey]int{}
	var dp []int

	oracleWord := func(w string, precededBySpace bool) int {
		k := cacheKey{w, precededBySpace}
		if c, ok := oracleCache[k]; ok {
			return c
		}
		n := len(w)
		if cap(dp) < n+1 {
			dp = make([]int, n+1)
		} else {
			dp = dp[:n+1]
		}
		dp[n] = 0
		for i := n - 1; i >= 0; i-- {
			// Byte fallback always matches 1 byte with cost 1.
			best := 1 + dp[i+1]
			cur := root
			for j := i; j < n; j++ {
				nxt := cur.children[w[j]]
				if nxt == nil {
					break
				}
				cur = nxt
				if cur.pieceID >= 0 {
					if cand := 1 + dp[j+1]; cand < best {
						best = cand
					}
				}
			}
			dp[i] = best
		}
		cost := dp[0]
		if precededBySpace {
			// Option B: standalone space token + dp[0]
			best := 1 + dp[0]
			// Option A1: fused single-byte token at position 0
			if n > 0 && fusedSet[tokenizer.ByteOffset+int(w[0])] {
				if cand := 1 + dp[1]; cand < best {
					best = cand
				}
			}
			// Option A2: fused piece at position 0
			cur := root
			for j := 0; j < n; j++ {
				nxt := cur.children[w[j]]
				if nxt == nil {
					break
				}
				cur = nxt
				if cur.pieceID >= 0 && fusedSet[cur.pieceID] {
					if cand := 1 + dp[j+1]; cand < best {
						best = cand
					}
				}
			}
			cost = best
		}
		oracleCache[k] = cost
		return cost
	}

	buckets := map[string]*bucketStats{}
	allUsedBase := map[int]struct{}{}
	allUsedFused := map[int]struct{}{}
	var ids []int

	err = corpus.Read(*inputPath, func(r corpus.Record) error {
		st := buckets[r.Bucket]
		if st == nil {
			st = &bucketStats{
				usedBase:  map[int]struct{}{},
				usedFused: map[int]struct{}{},
			}
			buckets[r.Bucket] = st
		}
		norm := tokenizer.Normalize(r.Text)
		words := strings.Fields(norm)
		st.Examples++
		st.Words += len(words)

		ids = tok.AppendEncode(ids[:0], norm)
		if simFusion {
			// Apply the exact same space-fusion rewrite rule as BPE v2.
			for i := 0; i < len(ids); i++ {
				if ids[i] == spaceID && i+1 < len(ids) && fusedSet[ids[i+1]] {
					st.ActualTokens++
					st.usedFused[ids[i+1]] = struct{}{}
					allUsedFused[ids[i+1]] = struct{}{}
					i++ // skip next token since space+next became 1 fused token
				} else {
					st.ActualTokens++
					if ids[i] == spaceID {
						st.UnfusedSpaces++
					}
					st.usedBase[ids[i]] = struct{}{}
					allUsedBase[ids[i]] = struct{}{}
				}
			}
		} else {
			st.ActualTokens += len(ids)
			for _, id := range ids {
				if id == spaceID {
					st.UnfusedSpaces++
				}
				if id >= baseVocab {
					st.usedFused[id] = struct{}{}
					allUsedFused[id] = struct{}{}
				} else {
					st.usedBase[id] = struct{}{}
					allUsedBase[id] = struct{}{}
				}
			}
		}

		for wi, w := range words {
			st.OracleTokens += oracleWord(w, wi > 0)
		}
		return nil
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	totalWords, totalActual, totalOracle, totalUnfused := 0, 0, 0, 0
	for _, st := range buckets {
		st.UsedBaseIDs = len(st.usedBase)
		st.UsedFusedIDs = len(st.usedFused)
		if st.Words > 0 {
			st.ActualTPW = float64(st.ActualTokens) / float64(st.Words)
			st.OracleTPW = float64(st.OracleTokens) / float64(st.Words)
			st.MergeOrderGapTPW = st.ActualTPW - st.OracleTPW
			if st.ActualTokens > 0 {
				st.MergeOrderGapPct = 100 * float64(st.ActualTokens-st.OracleTokens) / float64(st.ActualTokens)
			}
		}
		totalWords += st.Words
		totalActual += st.ActualTokens
		totalOracle += st.OracleTokens
		totalUnfused += st.UnfusedSpaces
	}

	round4 := func(x float64) float64 { return math.Round(x*10000) / 10000 }
	out := map[string]any{
		"model":                 *modelPath,
		"algorithm":             m.Algorithm,
		"base_vocab":            baseVocab,
		"fused_ids":             len(fusedSet),
		"total_vocab":           baseVocab + len(fusedSet),
		"simulated_fusion":      simFusion,
		"total_words":           totalWords,
		"total_actual_tokens":   totalActual,
		"total_oracle_tokens":   totalOracle,
		"total_actual_tpw":      round4(float64(totalActual) / float64(max(1, totalWords))),
		"total_oracle_tpw":      round4(float64(totalOracle) / float64(max(1, totalWords))),
		"merge_order_gap_tpw":   round4(float64(totalActual-totalOracle) / float64(max(1, totalWords))),
		"merge_order_gap_pct":   round4(100 * float64(totalActual-totalOracle) / float64(max(1, totalActual))),
		"total_unfused_spaces":  totalUnfused,
		"total_used_base_ids":   len(allUsedBase),
		"total_used_fused_ids":  len(allUsedFused),
		"base_utilization_pct":  round4(100 * float64(len(allUsedBase)) / float64(baseVocab)),
		"fused_utilization_pct": round4(100 * float64(len(allUsedFused)) / float64(max(1, len(fusedSet)))),
		"buckets":               buckets,
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(out); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
