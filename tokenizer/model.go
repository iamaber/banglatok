package tokenizer

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"hash/maphash"
	"math"
	"math/bits"
	"os"
	"slices"
	"strings"
	"unicode/utf8"
	"unsafe"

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
	// Scalar fields and SpaceFusion only; Pieces is kept just for Unigram scores.
	model           Model
	text            string
	offsets         []uint32
	merges          int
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

type mergeRule [3]uint32

type packedModel struct {
	text      string // piece texts in ID order, then cache words
	offsets   []uint32
	cacheEnds []uint32
	scores    []float64 // nil when every score is zero
	merges    []mergeRule
}

func (p *packedModel) piece(i int) string { return p.text[p.offsets[i]:p.offsets[i+1]] }

func packModel(m Model, withCache bool) (*packedModel, error) {
	size := 0
	for _, piece := range m.Pieces {
		size += len(piece.Text)
	}
	if withCache {
		for _, w := range m.CacheWords {
			size += len(w)
		}
	}
	if uint64(size) > math.MaxUint32 {
		return nil, fmt.Errorf("model text exceeds 4 GiB")
	}
	text := make([]byte, 0, size)
	p := &packedModel{offsets: make([]uint32, 1, len(m.Pieces)+1)}
	for i, piece := range m.Pieces {
		text = append(text, piece.Text...)
		p.offsets = append(p.offsets, uint32(len(text)))
		if piece.Score != 0 && p.scores == nil {
			p.scores = make([]float64, len(m.Pieces))
		}
		if p.scores != nil {
			p.scores[i] = piece.Score
		}
	}
	if withCache {
		p.cacheEnds = make([]uint32, len(m.CacheWords))
		for i, w := range m.CacheWords {
			text = append(text, w...)
			p.cacheEnds[i] = uint32(len(text))
		}
	}
	p.text = unsafe.String(unsafe.SliceData(text), len(text))
	if m.Algorithm == "bpe" {
		// An index outside uint32 saturates; initBPE rejects it in rank order.
		p.merges = make([]mergeRule, len(m.Merges))
		for i, merge := range m.Merges {
			for j, v := range [3]int{merge.Left, merge.Right, merge.Result} {
				p.merges[i][j] = uint32(min(uint(v), math.MaxUint32))
			}
		}
	}
	return p, nil
}

func New(m Model) (*Tokenizer, error) {
	m.SpaceFusion = append([]int(nil), m.SpaceFusion...)
	return newOwned(m)
}

// newOwned retains m.SpaceFusion without copying, so callers must pass a slice they own.
func newOwned(m Model) (*Tokenizer, error) {
	t, _, err := buildModel(m, false)
	return t, err
}

func buildModel(m Model, withCache bool) (*Tokenizer, *packedModel, error) {
	if err := checkContract(m, len(m.Pieces), len(m.Merges)); err != nil {
		return nil, nil, err
	}
	for _, word := range m.CacheWords {
		if !validCacheChunk(m.Version, word) {
			return nil, nil, fmt.Errorf("invalid cache word")
		}
	}
	p, err := packModel(m, withCache)
	if err != nil {
		return nil, nil, err
	}
	t, err := newTokenizer(m, p)
	return t, p, err
}

func checkContract(m Model, pieces, merges int) error {
	if uint64(pieces)+uint64(len(m.SpaceFusion)) > math.MaxUint32-PieceOffset {
		return fmt.Errorf("vocabulary exceeds 32-bit token IDs")
	}
	if (m.Version != 1 && m.Version != 2 && m.Version != 3) || (m.Algorithm != "unigram" && m.Algorithm != "bpe") || m.Normalization != Normalization {
		return fmt.Errorf("unsupported model contract")
	}
	if len(m.SpaceFusion) > 0 && (m.Version != 2 || m.Algorithm != "bpe") {
		return fmt.Errorf("space fusion requires version 2 BPE")
	}
	if m.Version == 3 {
		if m.Algorithm != "bpe" || !ValidPreTokenizer(m.PreTokenizer) || len(m.SpaceFusion) > 0 {
			return fmt.Errorf("version 3 requires BPE, valid pre_tokenizer, and no space_fusion")
		}
		if m.Stage1Merges < 0 || m.Stage1Merges > merges {
			return fmt.Errorf("invalid stage1_merges %d", m.Stage1Merges)
		}
	} else if m.PreTokenizer != "" || m.Stage1Merges != 0 {
		return fmt.Errorf("pre_tokenizer and stage1_merges require version 3")
	}
	return nil
}

// newTokenizer takes ownership of p and reads only m's scalar fields and SpaceFusion.
func newTokenizer(m Model, p *packedModel) (*Tokenizer, error) {
	n := len(p.offsets) - 1
	t := &Tokenizer{
		model: Model{
			Version:       m.Version,
			Algorithm:     m.Algorithm,
			Normalization: m.Normalization,
			PreTokenizer:  m.PreTokenizer,
			Stage1Merges:  m.Stage1Merges,
			SpaceFusion:   m.SpaceFusion,
		},
		text:    p.text,
		offsets: p.offsets,
		merges:  len(p.merges),
	}
	if len(m.SpaceFusion) > 0 {
		base := PieceOffset + n
		t.spaceFusion = make([]int, base)
		for i, id := range m.SpaceFusion {
			if id < ByteOffset || id >= base || id == ByteOffset+32 || t.spaceFusion[id] != 0 {
				return nil, fmt.Errorf("invalid or duplicate space fusion ID %d", id)
			}
			t.spaceFusion[id] = base + i
		}
	}
	// Unigram's trie build rejects duplicates itself; for BPE an index set is far smaller than a map.
	var seen []int32
	var seed maphash.Seed
	if m.Algorithm == "bpe" {
		bits := uint(3)
		for 1<<bits < 2*n {
			bits++
		}
		seen, seed = make([]int32, 1<<bits), maphash.MakeSeed()
	}
	maxPieceLen := 1
	for i := range n {
		text := p.piece(i)
		score := 0.0
		if p.scores != nil {
			score = p.scores[i]
		}
		if text == "" || !utf8.ValidString(text) || math.IsNaN(score) || math.IsInf(score, 0) || score > 0 {
			return nil, fmt.Errorf("invalid piece %d", i)
		}
		maxPieceLen = max(maxPieceLen, len(text))
		if seen != nil {
			mask := uint64(len(seen) - 1)
			j := maphash.String(seed, text) & mask
			for ; seen[j] != 0; j = (j + 1) & mask {
				if p.piece(int(seen[j]-1)) == text {
					return nil, fmt.Errorf("duplicate piece %q", text)
				}
			}
			seen[j] = int32(i + 1)
		}
	}
	t.maxPieceBytes = maxPieceLen
	if len(m.SpaceFusion) > 0 {
		t.maxPieceBytes++
	}
	if m.Algorithm == "unigram" {
		t.model.Pieces = make([]Piece, n)
		for i := range t.model.Pieces {
			t.model.Pieces[i].Text = p.piece(i)
			if p.scores != nil {
				t.model.Pieces[i].Score = p.scores[i]
			}
		}
		if err := t.initUnigramTrie(); err != nil {
			return nil, err
		}
		return t, nil
	}
	if err := t.initBPE(p.merges); err != nil {
		return nil, err
	}
	return t, nil
}

func (t *Tokenizer) piece(i int) string { return t.text[t.offsets[i]:t.offsets[i+1]] }

func (t *Tokenizer) pieceCount() int { return len(t.offsets) - 1 }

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

// Load reads a JSON or compiled model, detected by magic bytes. A JSON path uses a matching
// compiled file at CompiledPath(path) instead of parsing.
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

func loadJSON(source []byte) (*Tokenizer, Model, cacheIDs, error) {
	var m Model
	if err := json.Unmarshal(source, &m); err != nil {
		return nil, m, cacheIDs{}, err
	}
	t, p, err := buildModel(m, true)
	if err != nil {
		return nil, m, cacheIDs{}, err
	}
	valid, words := p.cacheablePieces(m.Version)
	words += len(p.cacheEnds)
	out := cacheIDs{ids: make([]uint32, 0, 2*words), ends: make([]uint32, 0, words)}
	cache := newWordCache(t.text, words, nil, t.stage2Flags)
	var buffer []int
	p.eachCacheWord(valid, func(offset, length uint32) bool {
		buffer = t.encodeCacheWord(buffer[:0], t.text[offset:offset+length])
		start := uint32(len(out.ids))
		for _, id := range buffer {
			out.ids = append(out.ids, uint32(id))
		}
		out.ends = append(out.ends, uint32(len(out.ids)))
		cache.add(offset, length, out.ids[start:], start)
		return true
	})
	cache.ids = out.ids
	t.cache = cache
	return t, m, out, nil
}

type cacheIDs struct{ ids, ends []uint32 }

// Version 3 caches Stage-1 IDs only; Stage 2 merges across words at encode time.
func (t *Tokenizer) encodeCacheWord(dst []int, word string) []int {
	if t.model.Version == 3 {
		return t.appendBPE(dst, word)
	}
	return t.AppendEncode(dst, word)
}

func (p *packedModel) cacheablePieces(version int) ([]uint64, int) {
	n := len(p.offsets) - 1
	valid, count := make([]uint64, (n+63)/64), 0
	for i := range n {
		if validCacheChunk(version, p.piece(i)) {
			valid[i/64] |= 1 << (i % 64)
			count++
		}
	}
	return valid, count
}

func (p *packedModel) eachCacheWord(valid []uint64, visit func(offset, length uint32) bool) {
	n := len(p.offsets) - 1
	for i := range n {
		if valid[i/64]&(1<<(i%64)) != 0 && !visit(p.offsets[i], p.offsets[i+1]-p.offsets[i]) {
			return
		}
	}
	start := p.offsets[n]
	for _, end := range p.cacheEnds {
		if !visit(start, end-start) {
			return
		}
		start = end
	}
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

// Encode is deterministic; marker and special-token strings in text round-trip literally.
func (t *Tokenizer) Encode(text string) []int {
	return t.AppendEncodeLimit(nil, text, 0)
}

func (t *Tokenizer) AppendEncode(dst []int, text string) []int {
	return t.AppendEncodeLimit(dst, text, 0)
}

// AppendEncodeLimit appends at most limit IDs of Encode(text); limit <= 0 appends all.
func (t *Tokenizer) AppendEncodeLimit(dst []int, text string, limit int) []int {
	limit = max(limit, 0)
	if dst == nil {
		capHint := len(text) / 4
		if limit > 0 {
			capHint = min(capHint, limit)
		}
		dst = make([]int, 0, capHint+8)
	}
	var scratch []viterbiState
	if t.model.Algorithm != "bpe" {
		var local [128]viterbiState
		scratch = local[:]
	}
	v3 := t.model.Version == 3
	ids, first, pending, window := dst, len(dst), len(dst), 0
	for {
		// The fast path needs every earlier ID to be final, so an open Stage-2 island stays on the
		// slow path until it closes.
		if pending == len(ids) {
			var resume int
			var done bool
			if v3 {
				left := max(limit-(len(ids)-first), 0)
				ids, pending, resume, done = t.appendV3IfNormalized(ids, text, left)
			} else {
				ids, resume, done = t.appendIfNormalized(ids, first, text, &scratch, limit)
			}
			if done {
				return ids
			}
			if resume >= minFastBytes {
				window = 0
			}
			text = text[resume:]
		}
		// NFC never joins text across ASCII whitespace, so any such cut is safe.
		cut := len(text)
		if window < cut {
			if n := strings.IndexAny(text[window:], asciiSpaces); n >= 0 {
				cut = window + n
			}
		}
		norm, usedNFC := normalize(text[:cut])
		var done bool
		if v3 {
			ids, pending, done = t.appendV3From(ids, first, pending, norm, limit)
		} else {
			ids, done = t.appendNormalized(ids, first, norm, &scratch, limit)
			pending = len(ids)
		}
		if done {
			return ids
		}
		text = strings.TrimLeft(text[cut:], asciiSpaces)
		if text == "" {
			return t.finishV3(ids, first, pending, limit)
		}
		if usedNFC {
			window = max(window, minNFCWindow)
		}
		window = min(2*window+minFastBytes, maxSlowWindow)
	}
}

const (
	asciiSpaces = " \t\n\v\f\r"
	// The slow path takes one run, then windows that double until the fast path advances at least
	// minFastBytes, so text that keeps failing is normalized in bulk.
	minFastBytes  = 16
	minNFCWindow  = 512
	maxSlowWindow = 1 << 16
)

func hasNFCBoundaryBefore(s string) bool {
	b := s[0]
	if b < utf8.RuneSelf {
		return true
	}
	r, ok := decodeThreeBytes(s)
	if !ok {
		r, _ = utf8.DecodeRuneInString(s)
	}
	return nfcFlags(r)&nfcBoundaryBefore != 0
}

// v3Run is the start of a whitespace-delimited run whose earlier IDs are all final.
type v3Run struct{ start, ids int }

// Normalize never joins text across whitespace, so the slow path resumes at the failing token if
// whitespace precedes it, else at the last run that started with no open Stage-2 island.
func resumeV3(ids []int, pending, start int, hasSpace bool, run v3Run) ([]int, int, int, bool) {
	if hasSpace {
		return ids, pending, start, false
	}
	return ids[:run.ids], run.ids, run.start, false
}

// appendV3IfNormalized stops at the first text that may need Normalize and returns where to resume.
func (t *Tokenizer) appendV3IfNormalized(dst []int, text string, limit int) (ids []int, pending, resume int, done bool) {
	n := len(text)
	ids, first := dst, len(dst)
	pending = first
	if n == 0 {
		return ids, pending, 0, true
	}
	cache := t.cache
	useStage2 := t.model.Stage1Merges > 0

	if t.model.PreTokenizer == PreTokenizerLeadSpace {
		i := 0
		for i < n {
			segLen := indexSpace(text[i:])
			if segLen == 0 {
				return ids, pending, i, false
			}
			end := i + segLen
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
						f := uint8(c.count>>slotStage2Shift) & (s2EndLeft | s2StartRight)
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
					return ids, pending, i, false
				}
				ids = t.appendBPESpaced(ids, tok)
				if useStage2 {
					ids, pending = t.advanceStage2(ids, pending, oldLen)
				}
			}
			if limit > 0 {
				if useStage2 {
					if pending-first >= limit {
						return ids[:first+limit], pending, 0, true
					}
				} else if len(ids)-first >= limit {
					return ids[:first+limit], pending, 0, true
				}
			}
			i = min(end+1, n)
		}
		return t.finishV3(ids, first, pending, limit), pending, 0, true
	}

	hasSpace := true
	var run v3Run
	i := 0
	for i < n {
		b := text[i]
		if b == ' ' || (b >= '\t' && b <= '\r') {
			hasSpace = true
			i++
			continue
		}
		start := i
		if hasSpace && (!useStage2 || pending == len(ids)) {
			run = v3Run{start, len(ids)}
		}
		triviallyNorm := false
		if b < utf8.RuneSelf {
			// Every other ASCII byte is NFC on its own with boundaries on both sides.
			i++
			triviallyNorm = true
			if (b|0x20)-'a' < 26 {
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
				for digits := 1; i < n && digits < 3; digits++ {
					if text[i]-'0' < 10 {
						i++
					} else {
						break
					}
				}
			} else if !hasSpace && b == '\'' {
				if clen := isEnglishContraction(text[start:]); clen > 0 {
					i = start + clen
				}
			}
		} else if b == 0xE0 && i+2 < n && (text[i+1] == 0xA6 || text[i+1] == 0xA7) {
			b2 := text[i+2]
			if b2&0xC0 != 0x80 {
				return resumeV3(ids, pending, start, hasSpace, run)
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
								return resumeV3(ids, pending, start, hasSpace, run)
							}
							i += 3
							continue
						}
						if c1 == 0xA7 {
							c2 := text[i+2]
							if c2&0xC0 != 0x80 {
								return resumeV3(ids, pending, start, hasSpace, run)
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
				return resumeV3(ids, pending, start, hasSpace, run)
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

		var c *wordSlot
		if !hasSpace {
			c = cache.find(text[start:i])
		} else if start > 0 && text[start-1] == ' ' {
			c = cache.find(text[start-1 : i])
		} else {
			c = cache.findSpaced(text[start:i])
		}

		oldLen := len(ids)
		if c != nil {
			if !hasSpace && !triviallyNorm && c.count&slotBoundaryBefore == 0 {
				return resumeV3(ids, pending, start, hasSpace, run)
			}
			cnt := c.count & slotCountMask
			if cnt == 1 {
				tokID := int(c.ids)
				if useStage2 {
					f := uint8(c.count>>slotStage2Shift) & (s2EndLeft | s2StartRight)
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
			if !triviallyNorm && !isNormalizedNoSpaceChunk(tok, !hasSpace) {
				return resumeV3(ids, pending, start, hasSpace, run)
			}
			if hasSpace {
				ids = t.appendBPESpaced(ids, tok)
			} else {
				ids = t.appendBPE(ids, tok)
			}
			if useStage2 {
				ids, pending = t.advanceStage2(ids, pending, oldLen)
			}
		}
		hasSpace = false
		canStopAtRunEnd := limit > 0 && (i == n || text[i] < utf8.RuneSelf || (text[i] >= 0xE4 && text[i] <= 0xE9)) && canStopBefore(text, i)
		if canStopAtRunEnd {
			finalized := len(ids)
			if useStage2 {
				finalized = pending
			}
			if finalized-first >= limit {
				return ids[:first+limit], pending, 0, true
			}
		}
	}
	return t.finishV3(ids, first, pending, limit), pending, 0, true
}

func (t *Tokenizer) finishV3(ids []int, first, pending, limit int) []int {
	if t.model.Stage1Merges > 0 {
		ids = t.finishStage2(ids, pending)
	}
	if limit > 0 && len(ids)-first > limit {
		ids = ids[:first+limit]
	}
	return ids
}

func (t *Tokenizer) appendV3(dst []int, norm string, limit int) []int {
	ids, pending, _ := t.appendV3From(dst, len(dst), len(dst), norm, limit)
	return t.finishV3(ids, len(dst), pending, limit)
}

// appendV3From requires norm to follow whitespace. ids[:first] belong to the caller and
// ids[pending:] are an open Stage-2 island, which stays open unless the limit is reached.
func (t *Tokenizer) appendV3From(ids []int, first, pending int, norm string, limit int) ([]int, int, bool) {
	cache := t.cache
	useStage2 := t.model.Stage1Merges > 0
	stopped := false
	preTokenize(t.model.PreTokenizer, norm, func(hasSpace bool, tok string) bool {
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
			ids = t.appendBPE(ids, tok)
		}
		if useStage2 {
			ids, pending = t.advanceStage2(ids, pending, oldLen)
		} else {
			pending = len(ids)
		}
		stopped = limit > 0 && pending-first >= limit
		return !stopped
	})
	if stopped {
		return ids[:first+limit], pending, true
	}
	return ids, pending, false
}

// Normalize never joins text across a space, so when done is false the caller can continue with
// appendNormalized on Normalize(s[resume:]).
func (t *Tokenizer) appendIfNormalized(ids []int, first int, s string, scratch *[]viterbiState, limit int) (_ []int, resume int, done bool) {
	for pos := 0; pos < len(s); {
		n := indexSpace(s[pos:])
		if n == 0 {
			return ids, pos, false
		}
		w := s[pos : pos+n]
		c := t.cache.find(w)
		if c == nil && !alreadyNormalized(w) {
			return ids, pos, false
		}
		ids = t.appendWord(ids, first, w, c, scratch)
		if limit > 0 && len(ids)-first >= limit {
			return ids[:first+limit], 0, true
		}
		pos += n + 1
	}
	return ids, 0, true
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

func (t *Tokenizer) appendNormalized(ids []int, first int, s string, scratch *[]viterbiState, limit int) ([]int, bool) {
	for len(s) > 0 {
		w, rest, _ := strings.Cut(s, " ")
		ids = t.appendWord(ids, first, w, t.cache.find(w), scratch)
		if limit > 0 && len(ids)-first >= limit {
			return ids[:first+limit], true
		}
		s = rest
	}
	return ids, false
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
	pieces = make([]string, t.pieceCount())
	for i := range pieces {
		pieces[i] = t.piece(i)
	}
	return pieces, append([]int(nil), t.model.SpaceFusion...)
}

func (t *Tokenizer) Algorithm() string { return t.model.Algorithm }

func (t *Tokenizer) Version() int { return t.model.Version }

func (t *Tokenizer) PreTokenizer() string { return t.model.PreTokenizer }

func (t *Tokenizer) Stage1Merges() int { return t.model.Stage1Merges }

// Merges returns a copy of the BPE merge rules in rank order.
func (t *Tokenizer) Merges() []Merge {
	if t.merges == 0 {
		return nil
	}
	merges := make([]Merge, t.merges)
	for _, table := range []*mergeTable{&t.mergeRanks, &t.stage2Ranks} {
		table.each(func(left, right, rank, result int) {
			merges[rank] = Merge{left - PieceOffset, right - PieceOffset, result - PieceOffset}
		})
	}
	return merges
}

var ErrInvalidTokenID = errors.New("invalid or reserved token ID")

var ErrInvalidUTF8 = errors.New("token sequence is not valid UTF-8")

var ErrDecodeSize = errors.New("decoded batch is too large")

// Decode rejects bad input instead of dropping text; errors wrap ErrInvalidTokenID or ErrInvalidUTF8.
func (t *Tokenizer) Decode(ids []int) (string, error) {
	b, _, err := appendDecoded(t, nil, ids, false, math.MaxInt, false)
	if err != nil {
		return "", err
	}
	return unsafe.String(unsafe.SliceData(b), len(b)), nil
}

func (t *Tokenizer) DecodedLen(ids []uint32, skipSpecial bool, limit int) (int, error) {
	_, n, err := appendDecoded(t, nil, ids, skipSpecial, limit, true)
	return n, err
}

// AppendDecode skips reserved control IDs (< ByteOffset) only when skipSpecial is true.
func (t *Tokenizer) AppendDecode(dst []byte, ids []uint32, skipSpecial bool) ([]byte, error) {
	return t.AppendDecodeLimit(dst, ids, skipSpecial, math.MaxInt)
}

// AppendDecodeLimit returns ErrDecodeSize rather than append more than limit bytes.
func (t *Tokenizer) AppendDecodeLimit(dst []byte, ids []uint32, skipSpecial bool, limit int) ([]byte, error) {
	dst, _, err := appendDecoded(t, dst, ids, skipSpecial, limit, false)
	return dst, err
}

var byteText = func() string {
	var b [256]byte
	for i := range b {
		b[i] = byte(i)
	}
	return string(b[:])
}()

// appendDecoded drops version 3's leading space from the first token and returns dst unchanged on
// error. With measure set it only counts bytes and skips the UTF-8 check.
func appendDecoded[T int | uint32](t *Tokenizer, dst []byte, ids []T, skipSpecial bool, limit int, measure bool) ([]byte, int, error) {
	if limit < 0 {
		return dst, 0, ErrDecodeSize
	}
	start := len(dst)
	pieces := t.pieceCount()
	base, vocab := PieceOffset+pieces, t.VocabSize()
	stripSpace := t.model.Version == 3
	hasNonASCIIByte := false
	written := 0
	for _, raw := range ids {
		id := int(raw)
		if skipSpecial && id >= 0 && id < ByteOffset {
			continue
		}
		fusedSpace := id >= base && id < vocab
		if fusedSpace {
			id = t.model.SpaceFusion[id-base]
		}
		var text string
		switch {
		case id >= PieceOffset && id < base:
			text = t.piece(id - PieceOffset)
		case id >= ByteOffset && id < PieceOffset:
			text = byteText[id-ByteOffset : id-ByteOffset+1]
			hasNonASCIIByte = hasNonASCIIByte || text[0] >= utf8.RuneSelf
		default:
			return dst[:start], 0, fmt.Errorf("%w %d", ErrInvalidTokenID, raw)
		}
		if stripSpace {
			// Only version 3 strips, and it has no space fusion.
			stripSpace = false
			text = strings.TrimPrefix(text, " ")
		}
		add := len(text)
		if fusedSpace {
			add++
		}
		if add > limit-written {
			return dst[:start], 0, ErrDecodeSize
		}
		written += add
		if measure {
			continue
		}
		if fusedSpace {
			dst = append(dst, ' ')
		}
		dst = append(dst, text...)
	}
	if !measure && hasNonASCIIByte && !utf8.Valid(dst[start:]) {
		return dst[:start], 0, ErrInvalidUTF8
	}
	return dst, written, nil
}

func (t *Tokenizer) MaxDecodedBytesPerID() int {
	return t.maxPieceBytes
}

func (t *Tokenizer) VocabSize() int {
	return PieceOffset + t.pieceCount() + len(t.model.SpaceFusion)
}

// Expand undoes space fusion, returning base token IDs; it does not check UTF-8 validity.
func (t *Tokenizer) Expand(ids []int) ([]int, error) {
	base := PieceOffset + t.pieceCount()
	result := make([]int, 0, len(ids))
	for _, id := range ids {
		if id < ByteOffset || id >= t.VocabSize() {
			return nil, fmt.Errorf("%w %d", ErrInvalidTokenID, id)
		}
		if id >= base {
			result = append(result, ByteOffset+32, t.model.SpaceFusion[id-base])
		} else {
			result = append(result, id)
		}
	}
	return result, nil
}
