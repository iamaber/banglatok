package corpus

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/bits"
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/iamaber/banglatok/tokenizer"
)

var privateText = regexp.MustCompile(`(?i)([a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}|(?:\+?880|\b0)1[3-9][0-9]{8}\b|(?:api[_-]?key|password|secret)\s*[:=]\s*\S+)`)

// acceptable reports whether normalized text s, whose Key is key, may be kept.
func acceptable(s, key string) bool {
	n := utf8.RuneCountInString(s)
	return n >= 12 && n <= 2000 && !privateText.MatchString(s) && !strings.ContainsRune(s, '\uFFFD') && len(key) > 0
}

// splitRank orders splits so the strictest one claimed by any group member wins.
var splitRank = map[string]int{"validation": 1, "test": 2}

var rankSplit = [...]string{1: "validation", 2: "test"}

type groups struct{ parent []int }

func (g *groups) root(i int) int {
	for g.parent[i] != i {
		g.parent[i] = g.parent[g.parent[i]]
		i = g.parent[i]
	}
	return i
}
func (g *groups) join(a, b int) {
	a = g.root(a)
	b = g.root(b)
	if a > b {
		a, b = b, a
	}
	g.parent[b] = a
}

type prepared struct {
	records              []Record
	rejected, duplicates int
}

func prepareRecords(records []Record, st *Stats) (prepared, error) {
	g := groups{make([]int, len(records))}
	for i := range g.parent {
		g.parent[i] = i
	}
	keys := make([]string, len(records))
	byGroup := map[string]int{}
	exact := map[string]int{}
	type signature struct {
		index int
		hash  uint64
	}
	bands := map[uint64][]signature{}
	for i := range records {
		r := &records[i]
		if r.Group == "" || r.Source == "" || r.Bucket == "" {
			return prepared{}, fmt.Errorf("record %d requires group, source and bucket", i)
		}
		if r.Split != "" && r.Split != "train" && r.Split != "validation" && r.Split != "test" {
			return prepared{}, fmt.Errorf("invalid split %q", r.Split)
		}
		r.Text = tokenizer.Normalize(r.Text)
		if j, ok := byGroup[r.Group]; ok {
			g.join(i, j)
		} else {
			byGroup[r.Group] = i
		}
		key := keyNormalized(r.Text)
		keys[i] = key
		if key == "" {
			continue
		}
		if j, ok := exact[key]; ok {
			g.join(i, j)
		} else {
			exact[key] = i
		}
		h, ok := simhash(r.Text)
		if !ok {
			continue
		}
		for band := 0; band < 4; band++ {
			k := uint64(band)<<16 | ((h >> uint(16*band)) & 65535)
			for _, v := range bands[k] {
				if bits.OnesCount64(h^v.hash) <= 3 {
					if g.root(i) != g.root(v.index) {
						st.NearLinks++
						g.join(i, v.index)
					}
				}
			}
			bands[k] = append(bands[k], signature{i, h})
		}
	}
	priority := map[int]int{}
	groupName := map[int]string{}
	for i, r := range records {
		root := g.root(i)
		priority[root] = max(priority[root], splitRank[r.Split])
		if name, ok := groupName[root]; !ok || r.Group < name {
			groupName[root] = r.Group
		}
	}
	out := prepared{records: make([]Record, 0, len(records))}
	seen := map[string]bool{}
	for i, r := range records {
		key := keys[i]
		if !acceptable(r.Text, key) {
			out.rejected++
			continue
		}
		if seen[key] {
			out.duplicates++
			continue
		}
		seen[key] = true
		root := g.root(i)
		r.Group = groupName[root]
		r.Split = splitFor(r.Group)
		if p := priority[root]; p > 0 {
			r.Split = rankSplit[p]
		}
		out.records = append(out.records, r)
	}
	return out, nil
}

func splitFor(group string) string {
	h := sha256.Sum256([]byte("bn-corpus-v1:" + group))
	n := binary.BigEndian.Uint64(h[:8]) % 100
	if n < 2 {
		return "test"
	}
	if n < 4 {
		return "validation"
	}
	return "train"
}

func simhash(s string) (uint64, bool) {
	words := strings.Fields(strings.ToLower(s))
	if len(words) < 12 {
		return 0, false
	}
	var weights [64]int
	for _, w := range words {
		h := sha256.Sum256([]byte(w))
		v := binary.LittleEndian.Uint64(h[:8])
		for b := range 64 {
			if v&(uint64(1)<<b) != 0 {
				weights[b]++
			} else {
				weights[b]--
			}
		}
	}
	var h uint64
	for b, w := range weights {
		if w >= 0 {
			h |= uint64(1) << b
		}
	}
	return h, true
}
