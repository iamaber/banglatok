package tokenizer

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"math/bits"
	"os"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/iamaber/banglatok/internal/atomicfile"
)

// IDs 0..3 are reserved; 4..259 are literal UTF-8 bytes, never text aliases.
const ByteOffset = 4
const PieceOffset = 260

type Piece struct {
	Text  string  `json:"text"`
	Score float64 `json:"score"`
}

type Model struct {
	Version       int      `json:"version"`
	Algorithm     string   `json:"algorithm"`
	Normalization string   `json:"normalization"`
	PreTokenizer  string   `json:"pre_tokenizer,omitempty"`
	Stage1Merges  int      `json:"stage1_merges,omitempty"`
	Pieces        []Piece  `json:"pieces"`
	Merges        []Merge  `json:"merges,omitempty"`
	CacheWords    []string `json:"cache_words,omitempty"`
	SpaceFusion   []int    `json:"space_fusion,omitempty"`
}

type trieNode struct {
	id        int32
	edgeStart uint32
	edgeEnd   uint32
}

// Tokenizer is immutable after construction and safe for concurrent Encode calls.
type Tokenizer struct {
	model           Model
	trieNodes       []trieNode
	trieEdgeBytes   []byte
	trieEdgeChild   []int32
	trieRoot        [256]int32
	mergeRanks      mergeTable
	stage2Ranks     mergeTable
	stage2Flags     []uint8
	characters      map[rune]int
	denseCharacters []int32
	cache           *wordCache
	spaceFusion     []int
	maxPieceBytes   int
}

func New(m Model) (*Tokenizer, error) {
	m.Pieces = append([]Piece(nil), m.Pieces...)
	m.Merges = append([]Merge(nil), m.Merges...)
	m.CacheWords = append([]string(nil), m.CacheWords...)
	m.SpaceFusion = append([]int(nil), m.SpaceFusion...)
	return newOwned(m)
}

func newOwned(m Model) (*Tokenizer, error) {
	if uint64(len(m.Pieces))+uint64(len(m.SpaceFusion)) > math.MaxUint32-PieceOffset {
		return nil, fmt.Errorf("vocabulary exceeds 32-bit token IDs")
	}
	if (m.Version != 1 && m.Version != 2 && m.Version != 3) || (m.Algorithm != "unigram" && m.Algorithm != "bpe") || m.Normalization != Normalization {
		return nil, fmt.Errorf("unsupported model contract")
	}
	if len(m.SpaceFusion) > 0 && (m.Version != 2 || m.Algorithm != "bpe") {
		return nil, fmt.Errorf("space fusion requires version 2 BPE")
	}
	if m.Version == 3 {
		if m.Algorithm != "bpe" || !ValidPreTokenizer(m.PreTokenizer) || len(m.SpaceFusion) > 0 {
			return nil, fmt.Errorf("version 3 requires BPE, valid pre_tokenizer, and no space_fusion")
		}
		if m.Stage1Merges < 0 || m.Stage1Merges > len(m.Merges) {
			return nil, fmt.Errorf("invalid stage1_merges %d", m.Stage1Merges)
		}
	} else if m.PreTokenizer != "" || m.Stage1Merges != 0 {
		return nil, fmt.Errorf("pre_tokenizer and stage1_merges require version 3")
	}
	for _, word := range m.CacheWords {
		if !validCacheChunk(m.Version, word) {
			return nil, fmt.Errorf("invalid cache word")
		}
	}
	t := &Tokenizer{model: m}
	if len(m.SpaceFusion) > 0 {
		base := PieceOffset + len(m.Pieces)
		t.spaceFusion = make([]int, base)
		for i, id := range m.SpaceFusion {
			if id < ByteOffset || id >= base || id == ByteOffset+32 || t.spaceFusion[id] != 0 {
				return nil, fmt.Errorf("invalid or duplicate space fusion ID %d", id)
			}
			t.spaceFusion[id] = base + i
		}
	}
	// Only Unigram walks the trie; BPE needs just the duplicate check.
	var seen map[string]struct{}
	if m.Algorithm == "bpe" {
		seen = make(map[string]struct{}, len(m.Pieces))
	}
	maxPieceLen := 1
	for i, p := range m.Pieces {
		if p.Text == "" || !utf8.ValidString(p.Text) || math.IsNaN(p.Score) || math.IsInf(p.Score, 0) || p.Score > 0 {
			return nil, fmt.Errorf("invalid piece %d", i)
		}
		if len(p.Text) > maxPieceLen {
			maxPieceLen = len(p.Text)
		}
		if seen != nil {
			if _, ok := seen[p.Text]; ok {
				return nil, fmt.Errorf("duplicate piece %q", p.Text)
			}
			seen[p.Text] = struct{}{}
		}
	}
	if len(m.SpaceFusion) > 0 {
		t.maxPieceBytes = maxPieceLen + 1
	} else {
		t.maxPieceBytes = maxPieceLen
	}
	if m.Algorithm == "bpe" {
		if err := t.initBPE(); err != nil {
			return nil, err
		}
	} else if err := t.initUnigramTrie(); err != nil {
		return nil, err
	}
	return t, nil
}

func (t *Tokenizer) initUnigramTrie() error {
	for i := range t.trieRoot {
		t.trieRoot[i] = -1
	}
	pieces := t.model.Pieces
	if len(pieces) == 0 {
		t.trieNodes = []trieNode{{id: -1}}
		return nil
	}
	order := make([]int, len(pieces))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		return cmp.Compare(pieces[a].Text, pieces[b].Text)
	})
	for i := 1; i < len(order); i++ {
		if pieces[order[i]].Text == pieces[order[i-1]].Text {
			return fmt.Errorf("duplicate piece %q", pieces[order[i]].Text)
		}
	}
	type buildTask struct {
		nodeIdx int32
		lo, hi  int
		depth   int
	}
	t.trieNodes = make([]trieNode, 1, len(pieces)+1)
	t.trieNodes[0] = trieNode{id: -1}
	t.trieEdgeBytes = make([]byte, 0, len(pieces))
	t.trieEdgeChild = make([]int32, 0, len(pieces))
	queue := make([]buildTask, 1, len(pieces)+1)
	queue[0] = buildTask{nodeIdx: 0, lo: 0, hi: len(order), depth: 0}
	for head := 0; head < len(queue); head++ {
		task := queue[head]
		lo, hi, depth := task.lo, task.hi, task.depth
		if len(pieces[order[lo]].Text) == depth {
			t.trieNodes[task.nodeIdx].id = int32(order[lo])
			lo++
		}
		edgeStart := uint32(len(t.trieEdgeBytes))
		for lo < hi {
			b := pieces[order[lo]].Text[depth]
			subHi := lo + 1
			for subHi < hi && pieces[order[subHi]].Text[depth] == b {
				subHi++
			}
			child := int32(len(t.trieNodes))
			t.trieNodes = append(t.trieNodes, trieNode{id: -1})
			t.trieEdgeBytes = append(t.trieEdgeBytes, b)
			t.trieEdgeChild = append(t.trieEdgeChild, child)
			queue = append(queue, buildTask{nodeIdx: child, lo: lo, hi: subHi, depth: depth + 1})
			lo = subHi
		}
		t.trieNodes[task.nodeIdx].edgeStart = edgeStart
		t.trieNodes[task.nodeIdx].edgeEnd = uint32(len(t.trieEdgeBytes))
	}
	root := t.trieNodes[0]
	for e := root.edgeStart; e < root.edgeEnd; e++ {
		t.trieRoot[t.trieEdgeBytes[e]] = t.trieEdgeChild[e]
	}
	return nil
}

// Load reads a JSON model or a standalone compiled .bntok model, detecting
// the format by magic bytes. For JSON models, a compiled sidecar (see
// CompiledPath) replaces parsing and cache segmentation when it matches the JSON
// bytes exactly.
func Load(path string) (*Tokenizer, error) {
	if hasCompiledMagic(path) {
		return loadCompiledFile(path)
	}
	if CompiledPath(path) != path {
		if t, err := loadSidecar(path); err == nil {
			return t, nil
		}
	}
	source, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	t, _, _, err := loadJSON(source)
	return t, err
}

// loadJSON also returns the cache IDs and per-word ends for compilation.
func loadJSON(source []byte) (*Tokenizer, []uint32, []uint32, error) {
	var m Model
	if err := json.Unmarshal(source, &m); err != nil {
		return nil, nil, nil, err
	}
	t, err := newOwned(m)
	if err != nil {
		return nil, nil, nil, err
	}
	words := cacheWords(m)
	ids, ends := make([]uint32, 0, 2*len(words)), make([]uint32, len(words))
	var buffer []int
	for i, word := range words {
		if m.Version == 3 {
			buffer = t.appendBPEChunk(buffer[:0], word)
		} else {
			buffer = t.AppendEncode(buffer[:0], word)
		}
		for _, id := range buffer {
			ids = append(ids, uint32(id))
		}
		ends[i] = uint32(len(ids))
	}
	t.cache = newWordCache(words, ids, ends)
	return t, ids, ends, nil
}

func validCacheChunk(version int, word string) bool {
	if word == "" || len(word) > 1024 {
		return false
	}
	rest := word
	if version == 3 && rest[0] == ' ' {
		rest = rest[1:]
		if rest == "" {
			return false
		}
	}
	if alreadyNormalizedNoSpace(rest) {
		return true
	}
	return !strings.Contains(rest, " ") && rest == Normalize(rest)
}

// cacheWords lists vocabulary strings and optional training words, never
// caller text. Load computes their actual segmentation rather than assuming
// that every learned piece wins against competing Unigram paths or BPE ranks.
func cacheWords(m Model) []string {
	words := make([]string, 0, len(m.Pieces)+len(m.CacheWords))
	for _, piece := range m.Pieces {
		if validCacheChunk(m.Version, piece.Text) {
			words = append(words, piece.Text)
		}
	}
	return append(words, m.CacheWords...)
}

func (m Model) Save(path string) error {
	if _, err := newOwned(m); err != nil {
		return err
	}
	b, err := json.Marshal(m)
	if err != nil {
		return err
	}
	return atomicfile.Write(path, b, 0644)
}

// Encode returns deterministic IDs. Version 2 can fuse a space with the first
// token of the following word; literal markers and special-token strings round-trip.
func (t *Tokenizer) Encode(text string) []int {
	return t.AppendEncode(nil, text)
}

// AppendEncode appends the IDs of text to dst, letting callers reuse buffers.
func (t *Tokenizer) AppendEncode(dst []int, text string) []int {
	if dst == nil {
		dst = make([]int, 0, len(text)/4+8)
	}
	if t.model.Version == 3 {
		if ids, ok := t.appendV3IfNormalized(dst, text, 0); ok {
			return ids
		}
		return t.appendV3(dst, Normalize(text), 0)
	}
	var scratch []viterbiState
	if t.model.Algorithm != "bpe" {
		var local [128]viterbiState
		scratch = local[:]
	}
	if ids, ok := t.appendIfNormalized(dst, text, &scratch); ok {
		return ids
	}
	return t.appendNormalized(dst, Normalize(text), &scratch)
}

// AppendEncodeLimit appends up to limit IDs of text to dst (limit <= 0 encodes
// the full text). Output is identical to Encode(text)[:min(len, limit)].
func (t *Tokenizer) AppendEncodeLimit(dst []int, text string, limit int) []int {
	if limit <= 0 {
		return t.AppendEncode(dst, text)
	}
	if dst == nil {
		capHint := min(len(text)/4, limit) + 8
		dst = make([]int, 0, capHint)
	}
	if t.model.Version == 3 {
		if ids, ok := t.appendV3IfNormalized(dst, text, limit); ok {
			return ids
		}
		return t.appendV3(dst, Normalize(text), limit)
	}
	var scratch []viterbiState
	if t.model.Algorithm != "bpe" {
		var local [128]viterbiState
		scratch = local[:]
	}
	if ids, ok := t.appendIfNormalizedLimit(dst, text, &scratch, limit); ok {
		return ids
	}
	return t.appendNormalizedLimit(dst, Normalize(text), &scratch, limit)
}

// nextBoundarySafe reports whether s[i:] cannot modify the normalization or
// pre-tokenization of the already-completed chunks in s[:i].
func nextBoundarySafe(s string, i int) bool {
	if i >= len(s) {
		return true
	}
	b := s[i]
	if b < utf8.RuneSelf {
		return true
	}
	var r rune
	if b == 0xE0 && i+2 < len(s) && s[i+1]&0xE0 == 0xA0 && s[i+2]&0xC0 == 0x80 {
		r = rune(s[i+1]&0x3f)<<6 | rune(s[i+2]&0x3f)
	} else {
		r, _ = utf8.DecodeRuneInString(s[i:])
	}
	return nfcFlags(r)&nfcBoundaryBefore != 0
}

// appendV3IfNormalized encodes v3 text in a single pass when text is already in
// Normalize form (or up to limit when early-stopping at a safe boundary).
// Returns (dst, false) on any normalization or whitespace violation so the
// caller falls back to Normalize(text) + appendV3.
func (t *Tokenizer) appendV3IfNormalized(dst []int, text string, limit int) ([]int, bool) {
	n := len(text)
	if n == 0 {
		return dst, true
	}
	ids, first := dst, len(dst)
	cache := t.cache
	useStage2 := t.model.Stage1Merges > 0
	s2Flags := t.stage2Flags
	pending := first

	if t.model.PreTokenizer == PreTokenizerLeadSpace {
		i := 0
		for i < n {
			segLen := indexSpace(text[i:])
			if segLen == 0 {
				return dst, false
			}
			end := i + segLen
			trailingSpace := end == n-1
			tok := text[i:end]
			var c *wordSlot
			if i == 0 {
				c = cache.findSpaced(tok)
			} else {
				c = cache.find(text[i-1 : end])
			}
			oldLen := len(ids)
			if c != nil {
				cnt := c.count & slotCountMask
				if cnt == 1 {
					tokID := int(c.ids)
					if useStage2 {
						f := s2Flags[tokID]
						if len(ids) > pending && f&s2StartRight == 0 {
							newEnd := flushStage2Island(ids, pending, len(ids), &t.stage2Ranks)
							ids = ids[:newEnd]
							pending = newEnd
						}
						ids = append(ids, tokID)
						if f&s2EndLeft == 0 {
							if len(ids)-pending > 1 {
								newEnd := flushStage2Island(ids, pending, len(ids), &t.stage2Ranks)
								ids = ids[:newEnd]
							}
							pending = len(ids)
						}
					} else {
						ids = append(ids, tokID)
					}
				} else {
					for _, id := range cache.ids[c.ids : c.ids+uint32(cnt)] {
						ids = append(ids, int(id))
					}
					if useStage2 {
						ids, pending = t.advanceStage2(ids, pending, oldLen)
					}
				}
			} else {
				if !alreadyNormalized(tok) {
					return dst, false
				}
				ids = t.appendBPESpaced(ids, tok)
				if useStage2 {
					ids, pending = t.advanceStage2(ids, pending, oldLen)
				}
			}
			if limit > 0 {
				if useStage2 {
					if pending-first >= limit {
						return ids[:first+limit], true
					}
				} else if len(ids)-first >= limit {
					return ids[:first+limit], true
				}
			}
			if trailingSpace {
				return dst, false
			}
			i = min(end+1, n)
		}
		if useStage2 {
			ids = t.finishStage2(ids, pending)
			if limit > 0 && len(ids)-first > limit {
				ids = ids[:first+limit]
			}
		}
		return ids, true
	}

	// PreTokenizerUnicodeV1 fused single-pass loop.
	hasSpace := true
	i := 0
	for i < n {
		b := text[i]
		if b == ' ' {
			if hasSpace || i+1 == n {
				return dst, false
			}
			hasSpace = true
			i++
			continue
		}
		start := i
		triviallyNorm := false
		if b < utf8.RuneSelf {
			if (b|0x20)-'a' < 26 {
				i++
				triviallyNorm = true
				for i < n {
					c := text[i]
					if (c|0x20)-'a' < 26 {
						i++
						continue
					}
					if c < utf8.RuneSelf {
						break
					}
					nr, nw := utf8.DecodeRuneInString(text[i:])
					if classifyRune(nr) != clsLatin {
						break
					}
					triviallyNorm = false
					i += nw
				}
			} else if b-'0' < 10 {
				i++
				triviallyNorm = true
				for digits := 1; i < n && digits < 3; digits++ {
					if text[i]-'0' < 10 {
						i++
					} else {
						break
					}
				}
			} else if !hasSpace && b == '\'' {
				if clen := isEnglishContraction(text[i:]); clen > 0 {
					i += clen
					triviallyNorm = true
				} else {
					i++
					triviallyNorm = true
				}
			} else {
				if nfcLow[b] == 0 {
					return dst, false
				}
				i++
				triviallyNorm = true
			}
		} else if b == 0xE0 && i+2 < n && (text[i+1] == 0xA6 || text[i+1] == 0xA7) {
			b2 := text[i+2]
			if b2&0xC0 != 0x80 {
				return dst, false
			}
			if text[i+1] == 0xA7 && b2-0xA6 <= 9 {
				i += 3
				triviallyNorm = true
				for digits := 1; i+2 < n && digits < 3; digits++ {
					if text[i] == 0xE0 && text[i+1] == 0xA7 && text[i+2]-0xA6 <= 9 {
						i += 3
					} else {
						break
					}
				}
			} else {
				i += 3
				for i+2 < n {
					c0 := text[i]
					if c0 == 0xE0 {
						c1 := text[i+1]
						if c1 == 0xA6 {
							if text[i+2]&0xC0 != 0x80 {
								return dst, false
							}
							i += 3
							continue
						}
						if c1 == 0xA7 {
							c2 := text[i+2]
							if c2&0xC0 != 0x80 {
								return dst, false
							}
							if c2-0xA6 > 9 {
								i += 3
								continue
							}
						}
						break
					}
					if c0 == 0xE2 && text[i+1] == 0x80 && (text[i+2] == 0x8C || text[i+2] == 0x8D) {
						i += 3
						continue
					}
					break
				}
			}
		} else {
			r, w := utf8.DecodeRuneInString(text[i:])
			if r == utf8.RuneError && w == 1 {
				return dst, false
			}
			cls := classifyRune(r)
			i += w
			switch cls {
			case clsLatin, clsOtherLetter:
				for i < n && text[i] != ' ' {
					nr, nw := utf8.DecodeRuneInString(text[i:])
					if classifyRune(nr) != cls {
						break
					}
					i += nw
				}
			}
		}

		// Cache lookup with zero-copy leading space for start > 0.
		var c *wordSlot
		if !hasSpace {
			c = cache.find(text[start:i])
		} else if start > 0 {
			c = cache.find(text[start-1 : i])
		} else {
			c = cache.findSpaced(text[:i])
		}

		oldLen := len(ids)
		if c != nil {
			if !hasSpace && !triviallyNorm && c.count&slotBoundaryBefore == 0 {
				return dst, false
			}
			cnt := c.count & slotCountMask
			if cnt == 1 {
				tokID := int(c.ids)
				if useStage2 {
					f := s2Flags[tokID]
					if f == 0 {
						if len(ids)-pending > 1 {
							newEnd := flushStage2Island(ids, pending, len(ids), &t.stage2Ranks)
							ids = ids[:newEnd]
						}
						ids = append(ids, tokID)
						pending = len(ids)
					} else {
						if len(ids) > pending && f&s2StartRight == 0 {
							newEnd := flushStage2Island(ids, pending, len(ids), &t.stage2Ranks)
							ids = ids[:newEnd]
							pending = newEnd
						}
						ids = append(ids, tokID)
						if f&s2EndLeft == 0 {
							if len(ids)-pending > 1 {
								newEnd := flushStage2Island(ids, pending, len(ids), &t.stage2Ranks)
								ids = ids[:newEnd]
							}
							pending = len(ids)
						}
					}
				} else {
					ids = append(ids, tokID)
				}
			} else {
				for _, id := range cache.ids[c.ids : c.ids+uint32(cnt)] {
					ids = append(ids, int(id))
				}
				if useStage2 {
					ids, pending = t.advanceStage2(ids, pending, oldLen)
				}
			}
		} else {
			tok := text[start:i]
			if !triviallyNorm {
				if !alreadyNormalized(tok) || (!hasSpace && !nextBoundarySafe(tok, 0)) {
					return dst, false
				}
			}
			if hasSpace {
				ids = t.appendBPESpaced(ids, tok)
			} else {
				ids = t.appendBPEChunk(ids, tok)
			}
			if useStage2 {
				ids, pending = t.advanceStage2(ids, pending, oldLen)
			}
		}
		hasSpace = false
		if limit > 0 {
			if useStage2 {
				if pending-first >= limit {
					if nextBoundarySafe(text, i) {
						return ids[:first+limit], true
					}
					return dst, false
				}
			} else if len(ids)-first >= limit {
				if nextBoundarySafe(text, i) {
					return ids[:first+limit], true
				}
				return dst, false
			}
		}
	}
	if useStage2 {
		ids = t.finishStage2(ids, pending)
		if limit > 0 && len(ids)-first > limit {
			ids = ids[:first+limit]
		}
	}
	return ids, true
}

func (t *Tokenizer) appendV3(dst []int, norm string, limit int) []int {
	if len(norm) == 0 {
		return dst
	}
	ids, first := dst, len(dst)
	cache := t.cache
	useStage2 := t.model.Stage1Merges > 0
	pending := first
	stopped := false
	PreTokenize(t.model.PreTokenizer, norm, func(hasSpace bool, tok string) {
		if stopped {
			return
		}
		var c *wordSlot
		if !hasSpace {
			c = cache.find(tok)
		} else {
			c = cache.findSpaced(tok)
		}
		oldLen := len(ids)
		if c != nil {
			cnt := c.count & slotCountMask
			if cnt == 1 {
				ids = append(ids, int(c.ids))
			} else {
				for _, id := range cache.ids[c.ids : c.ids+uint32(cnt)] {
					ids = append(ids, int(id))
				}
			}
		} else if hasSpace {
			ids = t.appendBPESpaced(ids, tok)
		} else {
			ids = t.appendBPEChunk(ids, tok)
		}
		if useStage2 {
			ids, pending = t.advanceStage2(ids, pending, oldLen)
			if limit > 0 && pending-first >= limit {
				ids = ids[:first+limit]
				stopped = true
			}
		} else if limit > 0 && len(ids)-first >= limit {
			ids = ids[:first+limit]
			stopped = true
		}
	})
	if useStage2 && !stopped {
		ids = t.finishStage2(ids, pending)
		if limit > 0 && len(ids)-first > limit {
			ids = ids[:first+limit]
		}
	}
	return ids
}

// appendIfNormalized encodes text only when it is already in Normalize form,
// skipping a full normalization pass for the common case.
func (t *Tokenizer) appendIfNormalized(dst []int, s string, scratch *[]viterbiState) ([]int, bool) {
	ids, first := dst, len(dst)
	for len(s) > 0 {
		n := indexSpace(s)
		if n == 0 || n == len(s)-1 {
			return dst, false
		}
		w := s[:n]
		c := t.cache.find(w)
		if c == nil && !alreadyNormalized(w) {
			return dst, false
		}
		ids = t.appendWord(ids, first, w, c, scratch)
		s = s[min(n+1, len(s)):]
	}
	return ids, true
}

func (t *Tokenizer) appendIfNormalizedLimit(dst []int, s string, scratch *[]viterbiState, limit int) ([]int, bool) {
	ids, first := dst, len(dst)
	for len(s) > 0 {
		n := indexSpace(s)
		if n == 0 {
			return dst, false
		}
		trailingSpace := n == len(s)-1
		w := s[:n]
		c := t.cache.find(w)
		if c == nil && !alreadyNormalized(w) {
			return dst, false
		}
		ids = t.appendWord(ids, first, w, c, scratch)
		if len(ids)-first >= limit {
			return ids[:first+limit], true
		}
		if trailingSpace {
			return dst, false
		}
		s = s[min(n+1, len(s)):]
	}
	return ids, true
}

func indexSpace(s string) int {
	n := 0
	for ; n+8 <= len(s); n += 8 {
		x := load64(s[n:]) ^ 0x2020202020202020
		if z := (x - 0x0101010101010101) &^ x & 0x8080808080808080; z != 0 {
			return n + bits.TrailingZeros64(z)>>3
		}
	}
	for n < len(s) && s[n] != ' ' {
		n++
	}
	return n
}

func (t *Tokenizer) appendNormalized(dst []int, s string, scratch *[]viterbiState) []int {
	ids, first := dst, len(dst)
	for len(s) > 0 {
		w, rest, _ := strings.Cut(s, " ")
		ids = t.appendWord(ids, first, w, t.cache.find(w), scratch)
		s = rest
	}
	return ids
}

func (t *Tokenizer) appendNormalizedLimit(dst []int, s string, scratch *[]viterbiState, limit int) []int {
	ids, first := dst, len(dst)
	for len(s) > 0 {
		w, rest, _ := strings.Cut(s, " ")
		ids = t.appendWord(ids, first, w, t.cache.find(w), scratch)
		if len(ids)-first >= limit {
			return ids[:first+limit]
		}
		s = rest
	}
	return ids
}

func (t *Tokenizer) appendWord(ids []int, first int, w string, c *wordSlot, scratch *[]viterbiState) []int {
	if len(ids) > first {
		ids = append(ids, ByteOffset+32)
	}
	start := len(ids)
	if c != nil {
		cnt := c.count & slotCountMask
		if cnt == 1 {
			firstID := int(c.ids)
			if start > first && len(t.spaceFusion) > 0 {
				if fused := t.spaceFusion[firstID]; fused != 0 {
					ids[start-1] = fused
					return ids
				}
			}
			return append(ids, firstID)
		}
		cached := t.cache.ids[c.ids : c.ids+uint32(cnt)]
		if start > first && len(t.spaceFusion) > 0 {
			if fused := t.spaceFusion[cached[0]]; fused != 0 {
				ids[start-1] = fused
				cached = cached[1:]
			}
		}
		for _, id := range cached {
			ids = append(ids, int(id))
		}
		return ids
	}
	if t.model.Algorithm == "bpe" {
		ids = t.appendBPE(ids, w)
	} else {
		if len(*scratch) < len(w)+1 {
			*scratch = make([]viterbiState, len(w)+1)
		}
		ids = t.appendUnigram(ids, w, (*scratch)[:len(w)+1])
	}
	if start > first && len(t.spaceFusion) > 0 {
		if fused := t.spaceFusion[ids[start]]; fused != 0 {
			ids[start-1] = fused
			copy(ids[start:], ids[start+1:])
			ids = ids[:len(ids)-1]
		}
	}
	return ids
}

// Vocabulary returns learned piece texts in ID order, starting at PieceOffset,
// and the base IDs that fused IDs expand to after a space, in fused-ID order.
func (t *Tokenizer) Vocabulary() (pieces []string, spaceFusion []int) {
	pieces = make([]string, len(t.model.Pieces))
	for i, p := range t.model.Pieces {
		pieces[i] = p.Text
	}
	return pieces, append([]int(nil), t.model.SpaceFusion...)
}

// Algorithm reports "unigram" or "bpe".
func (t *Tokenizer) Algorithm() string { return t.model.Algorithm }

// Version reports the model format version (1, 2, or 3).
func (t *Tokenizer) Version() int { return t.model.Version }

// PreTokenizer reports the v3 pre-tokenizer mode, or "" for v1/v2.
func (t *Tokenizer) PreTokenizer() string { return t.model.PreTokenizer }

// Stage1Merges reports the Stage-1 merge boundary for v3 SuperBPE models, or 0.
func (t *Tokenizer) Stage1Merges() int { return t.model.Stage1Merges }

// Merges returns a copy of the BPE merge rules in rank order; Unigram has none.
func (t *Tokenizer) Merges() []Merge { return append([]Merge(nil), t.model.Merges...) }

// Decode rejects reserved or invalid IDs instead of dropping text without an error.
func (t *Tokenizer) Decode(ids []int) (string, error) {
	var b strings.Builder
	base := PieceOffset + len(t.model.Pieces)
	vocab := t.VocabSize()
	stripSpace := t.model.Version == 3
	hasNonASCIIByte := false
	pieces := t.model.Pieces
	for _, id := range ids {
		if id >= base && id < vocab {
			b.WriteByte(' ')
			id = t.model.SpaceFusion[id-base]
		}
		switch {
		case id >= PieceOffset && id < base:
			text := pieces[id-PieceOffset].Text
			if stripSpace {
				stripSpace = false
				if len(text) > 0 && text[0] == ' ' {
					text = text[1:]
				}
			}
			b.WriteString(text)
		case id >= ByteOffset && id < PieceOffset:
			ch := byte(id - ByteOffset)
			if stripSpace {
				stripSpace = false
				if ch == ' ' {
					continue
				}
			}
			if ch >= utf8.RuneSelf {
				hasNonASCIIByte = true
			}
			b.WriteByte(ch)
		default:
			return "", fmt.Errorf("invalid or reserved token ID %d", id)
		}
	}
	out := b.String()
	if hasNonASCIIByte && !utf8.ValidString(out) {
		return "", fmt.Errorf("token sequence is not valid UTF-8")
	}
	return out, nil
}

// ErrInvalidTokenID indicates a reserved or out-of-range token ID during decode.
var ErrInvalidTokenID = fmt.Errorf("invalid or reserved token ID")

// ErrInvalidUTF8 indicates a decoded byte sequence is not valid UTF-8.
var ErrInvalidUTF8 = fmt.Errorf("token sequence is not valid UTF-8")

// ErrDecodeSize indicates a decoded sequence exceeds the caller's byte budget.
var ErrDecodeSize = fmt.Errorf("decoded batch is too large")

// DecodedLen computes the exact UTF-8 byte length of ids without allocating,
// returning ErrDecodeSize early if it would exceed limit.
func (t *Tokenizer) DecodedLen(ids []uint32, skipSpecial bool, limit int) (int, error) {
	total := 0
	base := uint32(PieceOffset + len(t.model.Pieces))
	vocab := uint32(t.VocabSize())
	firstByteChecked := false
	stripLeadingSpace := false
	for _, id := range ids {
		if skipSpecial && id < ByteOffset {
			continue
		}
		add := 0
		if id >= base && id < vocab {
			add = 1
			id = uint32(t.model.SpaceFusion[id-base])
		}
		switch {
		case id >= PieceOffset && id < base:
			text := t.model.Pieces[id-PieceOffset].Text
			if !firstByteChecked && len(text) > 0 {
				firstByteChecked = true
				stripLeadingSpace = t.model.Version == 3 && text[0] == ' '
			}
			add += len(text)
		case id >= ByteOffset && id < PieceOffset:
			if !firstByteChecked {
				firstByteChecked = true
				stripLeadingSpace = t.model.Version == 3 && byte(id-ByteOffset) == ' '
			}
			add++
		default:
			return 0, fmt.Errorf("%w %d", ErrInvalidTokenID, id)
		}
		if stripLeadingSpace {
			add--
			stripLeadingSpace = false
		}
		if add > limit-total {
			return 0, ErrDecodeSize
		}
		total += add
	}
	return total, nil
}

// AppendDecode appends decoded UTF-8 bytes for uint32 token IDs to dst.
// Reserved control IDs (< ByteOffset) are skipped when skipSpecial is true.
func (t *Tokenizer) AppendDecode(dst []byte, ids []uint32, skipSpecial bool) ([]byte, error) {
	return t.AppendDecodeLimit(dst, ids, skipSpecial, math.MaxInt)
}

// AppendDecodeLimit decodes ids in a single pass, returning ErrDecodeSize
// before writing past limit bytes.
func (t *Tokenizer) AppendDecodeLimit(dst []byte, ids []uint32, skipSpecial bool, limit int) ([]byte, error) {
	if limit < 0 {
		return dst, ErrDecodeSize
	}
	start := len(dst)
	base := uint32(PieceOffset + len(t.model.Pieces))
	vocab := uint32(t.VocabSize())
	stripSpace := t.model.Version == 3
	hasNonASCIIByte := false
	pieces := t.model.Pieces
	written := 0
	for _, id := range ids {
		if skipSpecial && id < ByteOffset {
			continue
		}
		hasFusedSpace := false
		if id >= base && id < vocab {
			hasFusedSpace = true
			id = uint32(t.model.SpaceFusion[id-base])
		}
		switch {
		case id >= PieceOffset && id < base:
			text := pieces[id-PieceOffset].Text
			if stripSpace {
				stripSpace = false
				if hasFusedSpace {
					hasFusedSpace = false
				} else if len(text) > 0 && text[0] == ' ' {
					text = text[1:]
				}
			}
			add := len(text)
			if hasFusedSpace {
				add++
			}
			if add > limit-written {
				return dst[:start], ErrDecodeSize
			}
			if hasFusedSpace {
				dst = append(dst, ' ')
			}
			dst = append(dst, text...)
			written += add
		case id >= ByteOffset && id < PieceOffset:
			ch := byte(id - ByteOffset)
			if stripSpace {
				stripSpace = false
				if hasFusedSpace {
					hasFusedSpace = false
				} else if ch == ' ' {
					continue
				}
			}
			add := 1
			if hasFusedSpace {
				add = 2
			}
			if add > limit-written {
				return dst[:start], ErrDecodeSize
			}
			if hasFusedSpace {
				dst = append(dst, ' ')
			}
			if ch >= utf8.RuneSelf {
				hasNonASCIIByte = true
			}
			dst = append(dst, ch)
			written += add
		default:
			return dst[:start], fmt.Errorf("%w %d", ErrInvalidTokenID, id)
		}
	}
	if hasNonASCIIByte && !utf8.Valid(dst[start:]) {
		return dst[:start], ErrInvalidUTF8
	}
	return dst, nil
}

// MaxDecodedBytesPerID returns an upper bound on decoded UTF-8 bytes per token ID.
func (t *Tokenizer) MaxDecodedBytesPerID() int {
	return t.maxPieceBytes
}

func (t *Tokenizer) VocabSize() int {
	return PieceOffset + len(t.model.Pieces) + len(t.model.SpaceFusion)
}

// Expand returns base token IDs, undoing space fusion without decoding text.
// It rejects reserved or out-of-range IDs; Decode checks UTF-8 validity.
func (t *Tokenizer) Expand(ids []int) ([]int, error) {
	base := PieceOffset + len(t.model.Pieces)
	result := make([]int, 0, len(ids))
	for _, id := range ids {
		if id < ByteOffset || id >= t.VocabSize() {
			return nil, fmt.Errorf("invalid or reserved token ID %d", id)
		}
		if id >= base {
			result = append(result, ByteOffset+32, t.model.SpaceFusion[id-base])
		} else {
			result = append(result, id)
		}
	}
	return result, nil
}
