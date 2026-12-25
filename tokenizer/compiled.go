package tokenizer

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"unsafe"

	"github.com/iamaber/banglatok/internal/atomicfile"
)

const compiledMagic = "BNTOKBIN"

// compiledVersion covers the layout and the segmentation the payload caches.
// Bump it whenever encoding output for a word could change.
const compiledVersion = 1

const compiledHeader = len(compiledMagic) + 4 + 2*sha256.Size

// CompiledPath is the sidecar location for a JSON model path.
func CompiledPath(path string) string {
	return strings.TrimSuffix(path, ".json") + ".bntok"
}

// WriteCompiled writes the sidecar for the JSON model at path.
func WriteCompiled(path string) error {
	source, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	b, err := compile(source)
	if err != nil {
		return err
	}
	return atomicfile.Write(CompiledPath(path), b, 0644)
}

func compile(source []byte) ([]byte, error) {
	_, m, cache, err := loadJSON(source)
	if err != nil {
		return nil, err
	}
	var p []byte
	u32 := func(v int) { p = binary.LittleEndian.AppendUint32(p, uint32(v)) }
	str := func(s string) { u32(len(s)); p = append(p, s...) }
	u32(m.Version)
	str(m.Algorithm)
	str(m.Normalization)
	u32(len(m.Pieces))
	for _, piece := range m.Pieces {
		str(piece.Text)
		p = binary.LittleEndian.AppendUint64(p, math.Float64bits(piece.Score))
	}
	u32(len(m.Merges))
	for _, merge := range m.Merges {
		u32(merge.Left)
		u32(merge.Right)
		u32(merge.Result)
	}
	u32(len(m.SpaceFusion))
	for _, id := range m.SpaceFusion {
		u32(id)
	}
	u32(len(m.CacheWords))
	for _, word := range m.CacheWords {
		str(word)
	}
	u32(len(cache.ids))
	for _, id := range cache.ids {
		u32(int(id))
	}
	u32(len(cache.ends))
	for _, end := range cache.ends {
		u32(int(end))
	}
	if m.Version == 3 {
		str(m.PreTokenizer)
		u32(m.Stage1Merges)
	}
	sourceSum, payloadSum := sha256.Sum256(source), sha256.Sum256(p)
	b := make([]byte, 0, compiledHeader+len(p))
	b = append(b, compiledMagic...)
	b = binary.LittleEndian.AppendUint32(b, compiledVersion)
	b = append(append(append(b, sourceSum[:]...), payloadSum[:]...), p...)
	return b, nil
}

// compiledReader streams a payload through a small buffer. Any overrun or
// read error sets bad and yields zeros.
type compiledReader struct {
	src      io.Reader
	buf      []byte
	pos, end int
	unread   int64 // payload bytes not yet read into buf
	bad      bool
}

// left reports the payload bytes not yet consumed.
func (r *compiledReader) left() int64 { return int64(r.end-r.pos) + r.unread }

func (r *compiledReader) refill() bool {
	if r.bad || r.unread == 0 {
		r.bad = true
		return false
	}
	kept := copy(r.buf, r.buf[r.pos:r.end])
	n := int(min(int64(len(r.buf)-kept), r.unread))
	got, err := io.ReadFull(r.src, r.buf[kept:kept+n])
	r.unread -= int64(got)
	r.pos, r.end = 0, kept+got
	if err != nil {
		r.bad = true
	}
	return !r.bad
}

func (r *compiledReader) read(dst []byte) {
	for len(dst) > 0 {
		if r.pos == r.end && !r.refill() {
			return
		}
		n := copy(dst, r.buf[r.pos:r.end])
		r.pos += n
		dst = dst[n:]
	}
}

func (r *compiledReader) u32() uint32 {
	if r.end-r.pos < 4 && !r.refill() {
		return 0
	}
	v := binary.LittleEndian.Uint32(r.buf[r.pos:])
	r.pos += 4
	return v
}

func (r *compiledReader) u64() uint64 {
	return uint64(r.u32()) | uint64(r.u32())<<32
}

// count reads a length whose items take at least size bytes each, so a
// corrupt count cannot force a huge allocation.
func (r *compiledReader) count(size int) int {
	n := int64(r.u32())
	if n > r.left()/int64(size) {
		r.bad = true
		return 0
	}
	return int(n)
}

func (r *compiledReader) str() string {
	b := make([]byte, r.count(1))
	r.read(b)
	return unsafe.String(unsafe.SliceData(b), len(b))
}

// appendStr appends the next string to text, doubling its capacity when it
// must grow.
func (r *compiledReader) appendStr(text []byte) []byte {
	n := r.count(1)
	if len(text)+n > math.MaxUint32 {
		r.bad = true
		return text
	}
	if cap(text)-len(text) < n {
		text = reserve(text, max(n, cap(text)))
	}
	text = text[:len(text)+n]
	r.read(text[len(text)-n:])
	return text
}

// reserve returns text with room for n more bytes.
func reserve(text []byte, n int) []byte {
	if cap(text)-len(text) >= n {
		return text
	}
	grown := make([]byte, len(text), len(text)+n)
	copy(grown, text)
	return grown
}

func hasCompiledMagic(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	var magic [len(compiledMagic)]byte
	n, _ := io.ReadFull(f, magic[:])
	return n == len(compiledMagic) && string(magic[:]) == compiledMagic
}

func loadCompiledFile(path string) (*Tokenizer, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	return decodeCompiled(f, info.Size(), nil)
}

func loadSidecar(path string) (*Tokenizer, error) {
	f, err := os.Open(CompiledPath(path))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	source, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer source.Close()
	return decodeCompiled(f, info.Size(), source)
}

// decodeCompiled reads a compiled model of size bytes from r in one pass,
// hashing the payload concurrently. When source is non-nil, the model must
// have been compiled from it.
func decodeCompiled(r io.ReaderAt, size int64, source io.Reader) (*Tokenizer, error) {
	var header [compiledHeader]byte
	if size < int64(compiledHeader) {
		return nil, fmt.Errorf("unsupported compiled model")
	}
	if n, err := r.ReadAt(header[:], 0); n < len(header) {
		return nil, err
	}
	if string(header[:len(compiledMagic)]) != compiledMagic ||
		binary.LittleEndian.Uint32(header[len(compiledMagic):]) != compiledVersion {
		return nil, fmt.Errorf("unsupported compiled model")
	}
	sums := header[len(compiledMagic)+4:]
	payloadSize := size - int64(compiledHeader)
	payloadOK, sourceOK := make(chan bool, 1), make(chan bool, 1)
	go func() {
		h := sha256.New()
		_, err := io.Copy(h, io.NewSectionReader(r, int64(compiledHeader), payloadSize))
		payloadOK <- err == nil && bytes.Equal(sums[sha256.Size:], h.Sum(nil))
	}()
	if source == nil {
		sourceOK <- true
	} else {
		go func() {
			h := sha256.New()
			_, err := io.Copy(h, source)
			sourceOK <- err == nil && bytes.Equal(sums[:sha256.Size], h.Sum(nil))
		}()
	}
	// A version 3 payload ends with stage1_merges, which splits the merges
	// read long before it; take it from the end of the file now.
	var last [4]byte
	stage1 := -1
	if n, _ := r.ReadAt(last[:], size-4); n == len(last) && payloadSize >= 4 {
		stage1 = int(binary.LittleEndian.Uint32(last[:]))
	}
	t, err := decodePayload(&compiledReader{
		src:    io.NewSectionReader(r, int64(compiledHeader), payloadSize),
		buf:    make([]byte, 64<<10),
		unread: payloadSize,
	}, stage1)
	if payloadMatches, sourceMatches := <-payloadOK, <-sourceOK; !payloadMatches || !sourceMatches {
		return nil, fmt.Errorf("stale or corrupt compiled model")
	}
	return t, err
}

func decodePayload(r *compiledReader, stage1 int) (*Tokenizer, error) {
	malformed := fmt.Errorf("malformed compiled model")
	m := Model{Version: int(r.u32()), Algorithm: r.str(), Normalization: r.str()}
	p := &packedModel{}
	pieces := r.count(12)
	p.offsets = make([]uint32, 1, pieces+1)
	text := make([]byte, 0, min(16*int64(pieces), r.left()))
	for i := 0; i < pieces && !r.bad; i++ {
		text = r.appendStr(text)
		p.offsets = append(p.offsets, uint32(len(text)))
		score := math.Float64frombits(r.u64())
		if score != 0 && p.scores == nil {
			p.scores = make([]float64, pieces)
		}
		if p.scores != nil {
			p.scores[i] = score
		}
	}
	p.merges = make([]mergeRule, r.count(12))
	for i := range p.merges {
		p.merges[i] = mergeRule{r.u32(), r.u32(), r.u32()}
	}
	m.SpaceFusion = make([]int, r.count(4))
	for i := range m.SpaceFusion {
		m.SpaceFusion[i] = int(r.u32())
	}
	if len(m.SpaceFusion) == 0 {
		m.SpaceFusion = nil // as JSON omits it
	}
	if r.bad {
		return nil, malformed
	}
	// Build the tokenizer now so the cache can copy Stage-2 flags as it
	// fills. The pre-tokenizer comes last, so check a placeholder for now.
	early := m
	if m.Version == 3 {
		m.Stage1Merges = stage1
		early.Stage1Merges, early.PreTokenizer = stage1, PreTokenizerLeadSpace
	}
	if err := checkContract(early, pieces, len(p.merges)); err != nil {
		return nil, err
	}
	p.text = unsafe.String(unsafe.SliceData(text), len(text))
	t, err := newTokenizer(m, p)
	if err != nil {
		return nil, err
	}
	p.merges = nil

	// Cache words follow the piece texts in one string. The rest of the
	// payload holds two ID counts and at least one ID and one end per word,
	// which bounds the cache text so it needs one allocation.
	valid, words := p.cacheablePieces(m.Version)
	cacheWords := r.count(4)
	words += cacheWords
	trailer := int64(0)
	if m.Version == 3 {
		trailer = 8
	}
	text = reserve(text, int(max(0, r.left()-4*int64(cacheWords)-8-8*int64(words)-trailer)))
	p.cacheEnds = make([]uint32, cacheWords)
	for i := 0; i < cacheWords && !r.bad; i++ {
		text = r.appendStr(text)
		p.cacheEnds[i] = uint32(len(text))
	}
	p.text = unsafe.String(unsafe.SliceData(text), len(text))
	t.text = p.text
	cacheStart := p.offsets[pieces]
	for _, end := range p.cacheEnds {
		if !r.bad && !validCacheChunk(m.Version, p.text[cacheStart:end]) {
			return nil, fmt.Errorf("invalid cache word")
		}
		cacheStart = end
	}

	limit := uint32(PieceOffset + pieces)
	ids := make([]uint32, r.count(4))
	for i := range ids {
		if ids[i] = r.u32(); ids[i] < ByteOffset || ids[i] >= limit {
			r.bad = true
		}
	}
	if r.count(4) != words {
		r.bad = true
	}
	// Build the cache while the ends stream in, and keep a spread of words
	// to re-encode afterwards.
	cache := newWordCache(p.text, words, ids, t.stage2Flags)
	type sample struct{ offset, length, start, end uint32 }
	var samples []sample
	step := max(1, words/256)
	index, start := 0, uint32(0)
	p.eachCacheWord(valid, func(offset, length uint32) bool {
		end := r.u32()
		if r.bad || end <= start || end > uint32(len(ids)) || end-start > length {
			r.bad = true
			return false
		}
		cache.add(offset, length, ids[start:end], start)
		if index%step == 0 {
			samples = append(samples, sample{offset, length, start, end})
		}
		index, start = index+1, end
		return true
	})
	if start != uint32(len(ids)) {
		r.bad = true
	}
	if m.Version == 3 {
		m.PreTokenizer = r.str()
		if int(r.u32()) != m.Stage1Merges {
			r.bad = true
		}
	}
	if r.bad || r.left() != 0 {
		return nil, malformed
	}
	if err := checkContract(m, pieces, t.merges); err != nil {
		return nil, err
	}
	t.model.PreTokenizer = m.PreTokenizer
	// The checksums rule out corruption; also re-encode a spread of words in
	// case the payload came from a build whose segmentation differs.
	var got []int
	for _, s := range samples {
		got = t.encodeCacheWord(got[:0], p.text[s.offset:s.offset+s.length])
		want := ids[s.start:s.end]
		if len(got) != len(want) {
			return nil, fmt.Errorf("compiled cache disagrees with encoder")
		}
		for j, id := range got {
			if uint32(id) != want[j] {
				return nil, fmt.Errorf("compiled cache disagrees with encoder")
			}
		}
	}
	t.cache = cache
	return t, nil
}
