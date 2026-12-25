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
	// model holds the contract fields and SpaceFusion. Only Unigram keeps
	// Pieces, for scores; merges and cache words are not retained.
	model           Model
	text            string   // piece texts in ID order, then cache words
	offsets         []uint32 // piece i is text[offsets[i]:offsets[i+1]]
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

// mergeRule is a Merge as piece indexes: left, right, result.
type mergeRule [3]uint32

// packedModel holds a model's variable-size data in the runtime layout.
type packedModel struct {
	text      string    // piece texts in ID order, then cache words
	offsets   []uint32  // piece i is text[offsets[i]:offsets[i+1]]
	cacheEnds []uint32  // cache word j ends at text[cacheEnds[j]]
	scores    []float64 // nil when every score is zero
	merges    []mergeRule
}

func (p *packedModel) piece(i int) string { return p.text[p.offsets[i]:p.offsets[i+1]] }

// packModel copies m into the runtime layout, including cache words when
// withCache is set.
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

// newOwned builds a tokenizer from m without a word cache. It keeps
// m.SpaceFusion, so callers pass a slice they own.
func newOwned(m Model) (*Tokenizer, error) {
	t, _, err := buildModel(m, false)
	return t, err
}

// buildModel validates m and packs it, with its cache words when withCache
// is set.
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

// checkContract validates m's scalar fields and space fusion for a model with
// the given numbers of pieces and merges.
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

// newTokenizer indexes a model whose variable-size data is in p. It reads
// only the scalar fields and SpaceFusion of m, and takes ownership of p.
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
	// BPE needs a duplicate check; Unigram's trie build has its own. An
	// open-addressing set of piece indexes is far smaller than a string map.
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

// piece returns the text of piece i (token ID PieceOffset+i).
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

// Load reads a JSON or compiled .bntok model. It uses the file's magic bytes
// to identify the format. For a JSON model, a matching compiled file at
// CompiledPath(path) avoids parsing JSON and segmenting cached words.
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

// loadJSON also returns the model and the cache IDs and per-word ends for
// compilation.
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
	t.cache = newWordCache(t.text, words, nil, t.stage2Flags)
	var buffer []int
	p.eachCacheWord(valid, func(offset, length uint32) bool {
		buffer = t.encodeCacheWord(buffer[:0], t.text[offset:offset+length])
		start := uint32(len(out.ids))
		for _, id := range buffer {
			out.ids = append(out.ids, uint32(id))
		}
		out.ends = append(out.ends, uint32(len(out.ids)))
		t.cache.add(offset, length, out.ids[start:], start)
		return true
	})
	t.cache.ids = out.ids
	return t, m, out, nil
}

// cacheIDs are the IDs of every cached word, concatenated, and where each
// word's IDs end.
type cacheIDs struct{ ids, ends []uint32 }

// encodeCacheWord segments one cached word without the cache: Stage-1 BPE
// for version 3, the full encoder otherwise.
func (t *Tokenizer) encodeCacheWord(dst []int, word string) []int {
	if t.model.Version == 3 {
		return t.appendBPE(dst, word)
	}
	return t.AppendEncode(dst, word)
}

// cacheablePieces marks the pieces that are cached words and counts them.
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

// eachCacheWord visits the cached words in order, the pieces marked in valid
// and then the cache words, until visit returns false.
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

// Encode returns deterministic IDs. Version 2 can fuse a space with the first
// token of the following word; literal markers and special-token strings round-trip.
func (t *Tokenizer) Encode(text string) []int {
	return t.AppendEncodeLimit(nil, text, 0)
}

// AppendEncode appends the IDs of text to dst so callers can reuse buffers.
func (t *Tokenizer) AppendEncode(dst []int, text string) []int {
	return t.AppendEncodeLimit(dst, text, 0)
}

// AppendEncodeLimit appends up to limit IDs from Encode(text) to dst.
// A nonpositive limit appends all IDs.
func (t *Tokenizer) AppendEncodeLimit(dst []int, text string, limit int) []int {
	limit = max(limit, 0)
	if dst == nil {
		capHint := len(text) / 4
		if limit > 0 {
			capHint = min(capHint, limit)
		}
		dst = make([]int, 0, capHint+8)
	}
	if t.model.Version == 3 {
		ids, pending, resume, done := t.appendV3IfNormalized(dst, text, limit)
		if done {
			return ids
		}
		return t.appendV3From(ids, len(dst), pending, Normalize(text[resume:]), limit)
	}
	var scratch []viterbiState
	if t.model.Algorithm != "bpe" {
		var local [128]viterbiState
		scratch = local[:]
	}
	ids, resume, done := t.appendIfNormalized(dst, text, &scratch, limit)
	if done {
		return ids
	}
	return t.appendNormalized(ids, len(dst), Normalize(text[resume:]), &scratch, limit)
}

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

// v3Run marks where the current whitespace-delimited run began: its byte
// offset, len(ids) at that point, and whether every ID before it was final.
type v3Run struct {
	start, ids int
	final      bool
}

// resumeV3 decides where the slow path takes over after the fast path fails
// on the token at start. Normalize never joins text across whitespace, so
// when whitespace precedes the token the slow path continues from it with the
// current state. Otherwise it restarts at the beginning of the token's run if
// the IDs before the run were final, or else at the beginning of text.
func resumeV3(ids []int, first, pending, start int, hasSpace bool, run v3Run) ([]int, int, int, bool) {
	if hasSpace {
		return ids, pending, start, false
	}
	if run.final {
		return ids[:run.ids], run.ids, run.start, false
	}
	return ids[:first], first, 0, false
}

// appendV3IfNormalized encodes text without normalizing it while every token
// is provably unchanged by Normalize. If it meets one that may change, it
// returns done=false with the IDs and Stage-2 pending index from which
// appendV3From continues with Normalize(text[resume:]).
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
			// A single trailing space normalizes away.
			i = min(end+1, n)
		}
		if useStage2 {
			ids = t.finishStage2(ids, pending)
			if limit > 0 && len(ids)-first > limit {
				ids = ids[:first+limit]
			}
		}
		return ids, pending, 0, true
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
		if hasSpace {
			run = v3Run{start, len(ids), !useStage2 || pending == len(ids)}
		}
		triviallyNorm := false
		if b < utf8.RuneSelf {
			// Every ASCII byte other than the whitespace above is listed as
			// NFC on its own with boundaries on both sides.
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
				return resumeV3(ids, first, pending, start, hasSpace, run)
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
								return resumeV3(ids, first, pending, start, hasSpace, run)
							}
							i += 3
							continue
						}
						if c1 == 0xA7 {
							c2 := text[i+2]
							if c2&0xC0 != 0x80 {
								return resumeV3(ids, first, pending, start, hasSpace, run)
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
				return resumeV3(ids, first, pending, start, hasSpace, run)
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
				return resumeV3(ids, first, pending, start, hasSpace, run)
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
				return resumeV3(ids, first, pending, start, hasSpace, run)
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
		canStopAtRunEnd := limit > 0 && (i == n || text[i] == ' ' || (text[i] >= '\t' && text[i] <= '\r'))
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
	if useStage2 {
		ids = t.finishStage2(ids, pending)
		if limit > 0 && len(ids)-first > limit {
			ids = ids[:first+limit]
		}
	}
	return ids, pending, 0, true
}

// appendV3 encodes already-normalized text.
func (t *Tokenizer) appendV3(dst []int, norm string, limit int) []int {
	return t.appendV3From(dst, len(dst), len(dst), norm, limit)
}

// appendV3From appends the IDs of normalized text norm, which follows
// whitespace, to ids. IDs before first belong to the caller; IDs from pending
// on are an open Stage-2 island. It stops pre-tokenizing once limit IDs are
// final.
func (t *Tokenizer) appendV3From(ids []int, first, pending int, norm string, limit int) []int {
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
			stopped = limit > 0 && pending-first >= limit
		} else {
			stopped = limit > 0 && len(ids)-first >= limit
		}
		return !stopped
	})
	if useStage2 && !stopped {
		ids = t.finishStage2(ids, pending)
	}
	if limit > 0 && len(ids)-first > limit {
		ids = ids[:first+limit]
	}
	return ids
}

// appendIfNormalized encodes words without normalizing them while each is
// provably unchanged by Normalize. If one may change, it returns done=false
// with the IDs so far; appendNormalized continues with
// Normalize(s[resume:]), since Normalize never joins text across a space.
func (t *Tokenizer) appendIfNormalized(dst []int, s string, scratch *[]viterbiState, limit int) (ids []int, resume int, done bool) {
	ids, first := dst, len(dst)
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
		// A single trailing space normalizes away.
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

// appendNormalized appends the IDs of normalized s to ids, where IDs before
// first belong to the caller.
func (t *Tokenizer) appendNormalized(ids []int, first int, s string, scratch *[]viterbiState, limit int) []int {
	for len(s) > 0 {
		w, rest, _ := strings.Cut(s, " ")
		ids = t.appendWord(ids, first, w, t.cache.find(w), scratch)
		if limit > 0 && len(ids)-first >= limit {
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
	pieces = make([]string, t.pieceCount())
	for i := range pieces {
		pieces[i] = t.piece(i)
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
// It rebuilds them from the merge tables, which hold every rule once.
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

// ErrInvalidTokenID indicates a reserved or out-of-range token ID during decode.
var ErrInvalidTokenID = errors.New("invalid or reserved token ID")

// ErrInvalidUTF8 indicates a decoded byte sequence is not valid UTF-8.
var ErrInvalidUTF8 = errors.New("token sequence is not valid UTF-8")

// ErrDecodeSize indicates a decoded sequence exceeds the caller's byte budget.
var ErrDecodeSize = errors.New("decoded batch is too large")

// Decode rejects reserved or invalid IDs instead of dropping text without an
// error. Errors wrap ErrInvalidTokenID or ErrInvalidUTF8.
func (t *Tokenizer) Decode(ids []int) (string, error) {
	b, _, err := appendDecoded(t, nil, ids, false, math.MaxInt, false)
	if err != nil {
		return "", err
	}
	return unsafe.String(unsafe.SliceData(b), len(b)), nil
}

// DecodedLen computes the exact UTF-8 byte length of ids without allocating.
// It returns ErrDecodeSize if the decoded text would exceed limit.
func (t *Tokenizer) DecodedLen(ids []uint32, skipSpecial bool, limit int) (int, error) {
	_, n, err := appendDecoded(t, nil, ids, skipSpecial, limit, true)
	return n, err
}

// AppendDecode appends decoded UTF-8 bytes for uint32 token IDs to dst.
// Reserved control IDs (< ByteOffset) are skipped when skipSpecial is true.
func (t *Tokenizer) AppendDecode(dst []byte, ids []uint32, skipSpecial bool) ([]byte, error) {
	return t.AppendDecodeLimit(dst, ids, skipSpecial, math.MaxInt)
}

// AppendDecodeLimit decodes ids in a single pass. It returns ErrDecodeSize
// before appending more than limit bytes.
func (t *Tokenizer) AppendDecodeLimit(dst []byte, ids []uint32, skipSpecial bool, limit int) ([]byte, error) {
	dst, _, err := appendDecoded(t, dst, ids, skipSpecial, limit, false)
	return dst, err
}

// byteText holds every byte value at its own offset, so byte token IDs decode
// to one-byte substrings.
var byteText = func() string {
	var b [256]byte
	for i := range b {
		b[i] = byte(i)
	}
	return string(b[:])
}()

// appendDecoded is the one decoder. Version 3 drops the leading space of the
// first token. With measure set it only counts bytes and skips the UTF-8
// check. On error it returns dst unchanged.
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

// MaxDecodedBytesPerID returns an upper bound on decoded UTF-8 bytes per token ID.
func (t *Tokenizer) MaxDecodedBytesPerID() int {
	return t.maxPieceBytes
}

func (t *Tokenizer) VocabSize() int {
	return PieceOffset + t.pieceCount() + len(t.model.SpaceFusion)
}

// Expand returns base token IDs, undoing space fusion without decoding text.
// It rejects reserved or out-of-range IDs; Decode checks UTF-8 validity.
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
