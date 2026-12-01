package tokenizer

import (
	"encoding/json"
	"fmt"
	"math"
	"math/bits"
	"os"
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
	Pieces        []Piece  `json:"pieces"`
	Merges        []Merge  `json:"merges,omitempty"`
	CacheWords    []string `json:"cache_words,omitempty"`
	SpaceFusion   []int    `json:"space_fusion,omitempty"`
}

type node struct {
	next map[byte]int
	id   int
}

// Tokenizer is immutable after construction and safe for concurrent Encode calls.
type Tokenizer struct {
	model           Model
	trie            []node
	mergeRanks      mergeTable
	characters      map[rune]int
	denseCharacters []int32
	cache           *wordCache
	spaceFusion     []int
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
	if (m.Version != 1 && m.Version != 2) || (m.Algorithm != "unigram" && m.Algorithm != "bpe") || m.Normalization != Normalization {
		return nil, fmt.Errorf("unsupported model contract")
	}
	if len(m.SpaceFusion) > 0 && (m.Version != 2 || m.Algorithm != "bpe") {
		return nil, fmt.Errorf("space fusion requires version 2 BPE")
	}
	for _, word := range m.CacheWords {
		if word == "" || len(word) > 1024 || strings.Contains(word, " ") || word != Normalize(word) {
			return nil, fmt.Errorf("invalid cache word")
		}
	}
	t := &Tokenizer{model: m, trie: []node{{id: -1}}}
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
	for i, p := range m.Pieces {
		if p.Text == "" || !utf8.ValidString(p.Text) || math.IsNaN(p.Score) || math.IsInf(p.Score, 0) || p.Score > 0 {
			return nil, fmt.Errorf("invalid piece %d", i)
		}
		if seen != nil {
			if _, ok := seen[p.Text]; ok {
				return nil, fmt.Errorf("duplicate piece %q", p.Text)
			}
			seen[p.Text] = struct{}{}
			continue
		}
		n := 0
		for j := range len(p.Text) {
			if t.trie[n].next == nil {
				t.trie[n].next = make(map[byte]int)
			}
			v, ok := t.trie[n].next[p.Text[j]]
			if !ok {
				v = len(t.trie)
				t.trie[n].next[p.Text[j]] = v
				t.trie = append(t.trie, node{id: -1})
			}
			n = v
		}
		if t.trie[n].id >= 0 {
			return nil, fmt.Errorf("duplicate piece %q", p.Text)
		}
		t.trie[n].id = i
	}
	if m.Algorithm == "bpe" {
		if err := t.initBPE(); err != nil {
			return nil, err
		}
	}
	return t, nil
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
		buffer = t.AppendEncode(buffer[:0], word)
		for _, id := range buffer {
			ids = append(ids, uint32(id))
		}
		ends[i] = uint32(len(ids))
	}
	t.cache = newWordCache(words, ids, ends)
	t.cache.fuse(t.spaceFusion)
	return t, ids, ends, nil
}

// cacheWords lists vocabulary strings and optional training words, never
// caller text. Load computes their actual segmentation rather than assuming
// that every learned piece wins against competing Unigram paths or BPE ranks.
func cacheWords(m Model) []string {
	words := make([]string, 0, len(m.Pieces)+len(m.CacheWords))
	for _, piece := range m.Pieces {
		if !strings.Contains(piece.Text, " ") && piece.Text == Normalize(piece.Text) {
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
		// Hits carry their space-fused first ID precomputed.
		cached := t.cache.ids[c.ids : c.ids+c.count]
		if start > first && c.fused != 0 {
			ids[start-1] = int(c.fused)
			cached = cached[1:]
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

// Merges returns a copy of the BPE merge rules in rank order; Unigram has none.
func (t *Tokenizer) Merges() []Merge { return append([]Merge(nil), t.model.Merges...) }

// Decode rejects reserved or invalid IDs instead of dropping text without an error.
func (t *Tokenizer) Decode(ids []int) (string, error) {
	var b strings.Builder
	base := PieceOffset + len(t.model.Pieces)
	for _, id := range ids {
		if id >= base && id < t.VocabSize() {
			b.WriteByte(' ')
			id = t.model.SpaceFusion[id-base]
		}
		switch {
		case id >= ByteOffset && id < PieceOffset:
			b.WriteByte(byte(id - ByteOffset))
		case id >= PieceOffset && id < PieceOffset+len(t.model.Pieces):
			b.WriteString(t.model.Pieces[id-PieceOffset].Text)
		default:
			return "", fmt.Errorf("invalid or reserved token ID %d", id)
		}
	}
	if !utf8.ValidString(b.String()) {
		return "", fmt.Errorf("token sequence is not valid UTF-8")
	}
	return b.String(), nil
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
		case id >= ByteOffset && id < PieceOffset:
			add++
		case id >= PieceOffset && id < base:
			add += len(t.model.Pieces[id-PieceOffset].Text)
		default:
			return 0, fmt.Errorf("%w %d", ErrInvalidTokenID, id)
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
	start := len(dst)
	base := uint32(PieceOffset + len(t.model.Pieces))
	vocab := uint32(t.VocabSize())
	for _, id := range ids {
		if skipSpecial && id < ByteOffset {
			continue
		}
		if id >= base && id < vocab {
			dst = append(dst, ' ')
			id = uint32(t.model.SpaceFusion[id-base])
		}
		switch {
		case id >= ByteOffset && id < PieceOffset:
			dst = append(dst, byte(id-ByteOffset))
		case id >= PieceOffset && id < base:
			dst = append(dst, t.model.Pieces[id-PieceOffset].Text...)
		default:
			return dst[:start], fmt.Errorf("%w %d", ErrInvalidTokenID, id)
		}
	}
	if !utf8.Valid(dst[start:]) {
		return dst[:start], ErrInvalidUTF8
	}
	return dst, nil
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
