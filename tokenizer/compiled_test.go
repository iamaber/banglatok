package tokenizer

import (
	"bytes"
	"crypto/sha256"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"unsafe"
)

var compiledTexts = []string{"", "abab aaaa আমি বাংলা", " aaaa\tabab ", "🙂🙂🙂 banglish \xff", "é কা"}

func writeCompiledModel(t *testing.T, m Model) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.json")
	if err := m.Save(path); err != nil {
		t.Fatal(err)
	}
	if err := WriteCompiled(path); err != nil {
		t.Fatal(err)
	}
	return path
}

func encodeAll(tok *Tokenizer) [][]int {
	var out [][]int
	for _, text := range compiledTexts {
		out = append(out, tok.Encode(text))
	}
	return out
}

func loadSidecar(path string) (*Tokenizer, error) {
	files, err := Open(path)
	if err != nil {
		return nil, err
	}
	defer files.Close()
	return loadCompiled(files.Compiled, files.Model)
}

func TestCompiledMatchesJSON(t *testing.T) {
	fused := smallBPE(t)
	fused.Version, fused.SpaceFusion = 2, []int{PieceOffset, ByteOffset + 0xf0}
	fused.CacheWords = []string{"abab", "aaaa", "আমি", "🙂🙂🙂"}
	for _, m := range []Model{smallBPE(t), fused, readModel(t, "../src/banglatok/data/demo-unigram.json")} {
		path := writeCompiledModel(t, m)
		source, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		compiled, err := loadSidecar(path)
		if err != nil {
			t.Fatal(err)
		}
		plain, _, _, err := loadJSON(source)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(compiled.model, plain.model) {
			t.Fatalf("%s: compiled model differs", m.Algorithm)
		}
		if got, want := encodeAll(compiled), encodeAll(plain); !reflect.DeepEqual(got, want) {
			t.Fatalf("%s: %v != %v", m.Algorithm, got, want)
		}
	}
}

func TestLoadStandaloneCompiled(t *testing.T) {
	fused := smallBPE(t)
	fused.Version, fused.SpaceFusion = 2, []int{PieceOffset, ByteOffset + 0xf0}
	fused.CacheWords = []string{"abab", "aaaa", "আমি"}
	jsonPath := writeCompiledModel(t, fused)
	binPath := CompiledPath(jsonPath)
	plain, err := Load(jsonPath)
	if err != nil {
		t.Fatal(err)
	}
	want := encodeAll(plain)
	if err := os.Remove(jsonPath); err != nil {
		t.Fatal(err)
	}
	standalone, err := Load(binPath)
	if err != nil {
		t.Fatal(err)
	}
	if got := encodeAll(standalone); !reflect.DeepEqual(got, want) {
		t.Fatalf("standalone mismatch: %v != %v", got, want)
	}
	raw, err := os.ReadFile(binPath)
	if err != nil {
		t.Fatal(err)
	}
	raw[len(raw)-1] ^= 1
	if err := os.WriteFile(binPath, raw, 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(binPath); err == nil {
		t.Fatal("accepted corrupt standalone .bntok")
	}
}

func TestLoadDetectsFormatByMagic(t *testing.T) {
	m := smallBPE(t)
	dir := t.TempDir()
	jsonWithBntokExt := filepath.Join(dir, "model.bntok")
	if err := m.Save(jsonWithBntokExt); err != nil {
		t.Fatal(err)
	}
	loadedJSON, err := Load(jsonWithBntokExt)
	if err != nil {
		t.Fatalf("Load JSON with .bntok suffix: %v", err)
	}
	jsonPath := filepath.Join(dir, "model.json")
	if err := m.Save(jsonPath); err != nil {
		t.Fatal(err)
	}
	if err := WriteCompiled(jsonPath); err != nil {
		t.Fatal(err)
	}
	compiledDat := filepath.Join(dir, "compiled.dat")
	if err := os.Rename(CompiledPath(jsonPath), compiledDat); err != nil {
		t.Fatal(err)
	}
	loadedBin, err := Load(compiledDat)
	if err != nil {
		t.Fatalf("Load compiled with .dat suffix: %v", err)
	}
	if !reflect.DeepEqual(encodeAll(loadedJSON), encodeAll(loadedBin)) {
		t.Fatal("magic-detected JSON vs compiled encoding mismatch")
	}
}

func TestCompiledRejectsDamage(t *testing.T) {
	m := smallBPE(t)
	m.CacheWords = []string{"abab", "aaaa"}
	path := writeCompiledModel(t, m)
	source, _ := os.ReadFile(path)
	good, _ := os.ReadFile(CompiledPath(path))
	plain, _, _, err := loadJSON(source)
	if err != nil {
		t.Fatal(err)
	}
	want := encodeAll(plain)
	check := func(name string, sidecar, json []byte) {
		t.Helper()
		if err := os.WriteFile(CompiledPath(path), sidecar, 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, json, 0644); err != nil {
			t.Fatal(err)
		}
		if _, err := loadSidecar(path); err == nil {
			t.Fatalf("%s: accepted", name)
		}
		tok, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Equal(json, source) && !reflect.DeepEqual(encodeAll(tok), want) {
			t.Fatalf("%s: fallback changed IDs", name)
		}
	}
	for i := range good {
		damaged := bytes.Clone(good)
		damaged[i] ^= 1
		check("flip", damaged, source)
	}
	for _, n := range []int{0, 8, compiledHeader - 1, compiledHeader, len(good) - 1} {
		check("truncate", good[:n], source)
	}
	check("trailing", append(bytes.Clone(good), 0), source)
	check("stale", good, append(bytes.Clone(source), ' '))
	// Flip the last cached ID and rehash, so the checksum cannot catch it.
	forged := bytes.Clone(good)
	forged[len(forged)-4*cachedWordCount(t, m)-8] ^= 1
	sum := sha256.Sum256(forged[compiledHeader:])
	copy(forged[compiledHeader-sha256.Size:], sum[:])
	check("forged", forged, source)
}

func TestBundledCompiledCurrent(t *testing.T) {
	for _, path := range bundledModels {
		source, err := os.ReadFile(path)
		if err != nil {
			t.Skip(err)
		}
		want, err := compile(source)
		if err != nil {
			t.Fatal(err)
		}
		got, err := os.ReadFile(CompiledPath(path))
		if err != nil || !bytes.Equal(got, want) {
			t.Fatalf("%s is stale; run go run ./cmd/bntok compile %s", CompiledPath(path), path)
		}
		if _, err := loadSidecar(path); err != nil {
			t.Fatal(err)
		}
	}
}

func FuzzCompiledPayload(f *testing.F) {
	m := smallBPE(f)
	m.CacheWords = []string{"abab", "aaaa"}
	path := filepath.Join(f.TempDir(), "model.json")
	if err := m.Save(path); err != nil {
		f.Fatal(err)
	}
	source, _ := os.ReadFile(path)
	good, err := compile(source)
	if err != nil {
		f.Fatal(err)
	}
	f.Add(good[compiledHeader:])
	f.Fuzz(func(t *testing.T, payload []byte) {
		// Rehash so that parsing and validation, not the checksum, are tested.
		b := append(bytes.Clone(good[:compiledHeader]), payload...)
		sum := sha256.Sum256(payload)
		copy(b[compiledHeader-sha256.Size:], sum[:])
		if tok, err := decodeCompiled(bytes.NewReader(b), int64(len(b)), bytes.NewReader(source)); err == nil {
			for _, text := range compiledTexts {
				if _, err := tok.Decode(tok.Encode(text)); err != nil {
					t.Fatal(err)
				}
			}
		}
	})
}

func cachedWordCount(t *testing.T, m Model) int {
	t.Helper()
	p, err := packModel(m, true)
	if err != nil {
		t.Fatal(err)
	}
	_, n := p.cacheablePieces(m.Version)
	return n + len(m.CacheWords)
}

func TestDecodeCompiledDetachesPayload(t *testing.T) {
	singleWord := Model{
		Version:       3,
		Algorithm:     "bpe",
		Normalization: Normalization,
		PreTokenizer:  PreTokenizerUnicodeV1,
		Pieces:        []Piece{{Text: "a"}},
	}
	singleCacheOnly := Model{
		Version:       3,
		Algorithm:     "bpe",
		Normalization: Normalization,
		PreTokenizer:  PreTokenizerUnicodeV1,
		Pieces:        []Piece{{Text: " "}},
		CacheWords:    []string{"a"},
	}
	dupCache := smallBPE(t)
	dupCache.CacheWords = []string{"abab", "abab", "aaaa"}

	for _, m := range []Model{singleWord, singleCacheOnly, dupCache} {
		path := filepath.Join(t.TempDir(), "model.json")
		if err := m.Save(path); err != nil {
			t.Fatal(err)
		}
		source, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		raw, err := compile(source)
		if err != nil {
			t.Fatal(err)
		}
		tok, err := decodeCompiled(bytes.NewReader(raw), int64(len(raw)), nil)
		if err != nil {
			t.Fatal(err)
		}
		base := uintptr(unsafe.Pointer(unsafe.SliceData(raw)))
		end := base + uintptr(len(raw))
		check := func(name, s string) {
			if len(s) == 0 {
				return
			}
			ptr := uintptr(unsafe.Pointer(unsafe.StringData(s)))
			if ptr >= base && ptr < end {
				t.Fatalf("%s (%q) still points inside raw compiled payload", name, s)
			}
		}
		check("Algorithm", tok.model.Algorithm)
		check("Normalization", tok.model.Normalization)
		check("PreTokenizer", tok.model.PreTokenizer)
		check("text", tok.text)
		if tok.cache != nil {
			check("cache.words", tok.cache.words)
		}
		if got, want := tok.Encode("a abab"), mustLoadJSON(t, source).Encode("a abab"); !reflect.DeepEqual(got, want) {
			t.Fatalf("compiled %v != JSON %v", got, want)
		}
	}
}

func mustLoadJSON(t *testing.T, source []byte) *Tokenizer {
	t.Helper()
	tok, _, _, err := loadJSON(source)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestCompiledReaderShortU32SetsBad(t *testing.T) {
	for n := 1; n <= 3; n++ {
		raw := make([]byte, n)
		r := &compiledReader{src: bytes.NewReader(raw), buf: make([]byte, 16), unread: int64(n)}
		if got := r.u32(); got != 0 || !r.bad || r.pos > r.end {
			t.Fatalf("len=%d: u32=%d bad=%v pos=%d end=%d", n, got, r.bad, r.pos, r.end)
		}
	}
}
