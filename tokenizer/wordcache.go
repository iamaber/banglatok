package tokenizer

import (
	"math/bits"
	"math/rand/v2"
	"strings"
	"unicode/utf8"
)

// wordCache maps a word to its IDs without per-entry pointers: words and IDs
// live in two flat arrays and a linear-probing table holds their offsets.
type wordCache struct {
	seed  [3]uint64
	slots []wordSlot
	shift uint
	words string
	ids   []uint32
}

const (
	// slotBoundaryBefore marks words whose first non-space rune has NFC
	// BoundaryBefore, so a cache hit after another chunk without an intervening
	// space cannot compose or reorder across the chunk boundary.
	slotBoundaryBefore uint16 = 1 << 15
	slotCountMask      uint16 = slotBoundaryBefore - 1
)

// wordSlot is 16 bytes (4 per cache line). A slot is empty when length == 0;
// cached words are 1..1024 bytes. When count == 1, ids stores the single token
// ID inline so hits skip the c.ids array lookup; otherwise ids is the start
// offset in c.ids.
type wordSlot struct {
	hash   uint32
	word   uint32
	ids    uint32
	length uint16
	count  uint16
}

// newWordCache indexes words[i], whose IDs are ids[ends[i-1]:ends[i]].
// A repeated word keeps its last IDs.
func newWordCache(words []string, ids []uint32, ends []uint32) *wordCache {
	bits := uint(3)
	for 1<<bits < 2*len(words) {
		bits++
	}
	c := &wordCache{
		seed:  [3]uint64{rand.Uint64(), rand.Uint64(), rand.Uint64()},
		slots: make([]wordSlot, 1<<bits),
		shift: 64 - bits,
		words: strings.Join(words, ""),
		ids:   ids,
	}
	mask := uint64(len(c.slots) - 1)
	offset, start := uint32(0), uint32(0)
	for i, w := range words {
		h := c.hash(w)
		cnt := ends[i] - start
		slotIDs := start
		if cnt == 1 {
			slotIDs = ids[start]
		}
		var flags uint16
		rest := w
		if len(rest) > 0 && rest[0] == ' ' {
			rest = rest[1:]
		}
		if len(rest) > 0 {
			var r rune
			if rest[0] < utf8.RuneSelf {
				r = rune(rest[0])
			} else if b, ok := decodeThreeBytes(rest); ok {
				r = b
			} else {
				r, _ = utf8.DecodeRuneInString(rest)
			}
			if nfcFlags(r)&nfcBoundaryBefore != 0 {
				flags = slotBoundaryBefore
			}
		}
		s := wordSlot{
			hash:   uint32(h),
			word:   offset,
			ids:    slotIDs,
			length: uint16(len(w)),
			count:  uint16(cnt) | flags,
		}
		j := h >> c.shift
		for c.slots[j].length != 0 && c.word(&c.slots[j]) != w {
			j = (j + 1) & mask
		}
		c.slots[j] = s
		offset, start = offset+uint32(len(w)), ends[i]
	}
	return c
}

func (c *wordCache) word(s *wordSlot) string { return c.words[s.word : s.word+uint32(s.length)] }

func (c *wordCache) hash(w string) uint64 {
	n := len(w)
	var a, b uint64
	seed := c.seed[0]
	switch {
	case n > 16:
		for p := w; len(p) > 16; p = p[16:] {
			seed = mix(load64(p)^c.seed[1], load64(p[8:])^seed)
		}
		a, b = load64(w[n-16:]), load64(w[n-8:])
	case n >= 8:
		a, b = load64(w), load64(w[n-8:])
	case n >= 4:
		a, b = uint64(load32(w)), uint64(load32(w[n-4:]))
	case n > 0:
		a = uint64(w[0])<<16 | uint64(w[n>>1])<<8 | uint64(w[n-1])
	}
	return mix(mix(a^c.seed[1], b^seed)^c.seed[2], uint64(n)^c.seed[1])
}

// hashSpaced computes the exact same hash as hash(" " + tok) without allocating
// or copying tok into a temporary buffer.
func (c *wordCache) hashSpaced(tok string) uint64 {
	m := len(tok)
	n := m + 1
	var a, b uint64
	seed := c.seed[0]
	switch {
	case n > 16:
		seed = mix(load64Spaced(tok)^c.seed[1], load64(tok[7:])^seed)
		for p := tok[15:]; len(p) > 16; p = p[16:] {
			seed = mix(load64(p)^c.seed[1], load64(p[8:])^seed)
		}
		a, b = load64(tok[m-16:]), load64(tok[m-8:])
	case n >= 8:
		a = load64Spaced(tok)
		if m == 7 {
			b = a
		} else {
			b = load64(tok[m-8:])
		}
	case n >= 4:
		a = uint64(load32Spaced(tok))
		if m == 3 {
			b = a
		} else {
			b = uint64(load32(tok[m-4:]))
		}
	default:
		if m == 0 {
			a = uint64(' ')<<16 | uint64(' ')<<8 | uint64(' ')
		} else if m == 1 {
			a = uint64(' ')<<16 | uint64(tok[0])<<8 | uint64(tok[0])
		} else {
			a = uint64(' ')<<16 | uint64(tok[0])<<8 | uint64(tok[1])
		}
	}
	return mix(mix(a^c.seed[1], b^seed)^c.seed[2], uint64(n)^c.seed[1])
}

func mix(a, b uint64) uint64 {
	hi, lo := bits.Mul64(a, b)
	return hi ^ lo
}

func load64(s string) uint64 {
	_ = s[7]
	return uint64(s[0]) | uint64(s[1])<<8 | uint64(s[2])<<16 | uint64(s[3])<<24 |
		uint64(s[4])<<32 | uint64(s[5])<<40 | uint64(s[6])<<48 | uint64(s[7])<<56
}

func load32(s string) uint32 {
	_ = s[3]
	return uint32(s[0]) | uint32(s[1])<<8 | uint32(s[2])<<16 | uint32(s[3])<<24
}

func load64Spaced(s string) uint64 {
	_ = s[6]
	return uint64(' ') | uint64(s[0])<<8 | uint64(s[1])<<16 | uint64(s[2])<<24 |
		uint64(s[3])<<32 | uint64(s[4])<<40 | uint64(s[5])<<48 | uint64(s[6])<<56
}

func load32Spaced(s string) uint32 {
	_ = s[2]
	return uint32(' ') | uint32(s[0])<<8 | uint32(s[1])<<16 | uint32(s[2])<<24
}

// find returns nil for a miss or a nil cache.
func (c *wordCache) find(w string) *wordSlot {
	if c == nil || len(w) > 1024 {
		return nil
	}
	h := c.hash(w)
	mask := uint64(len(c.slots) - 1)
	wlen := uint16(len(w))
	for i := h >> c.shift; ; i = (i + 1) & mask {
		s := &c.slots[i]
		if s.length == 0 {
			return nil
		}
		if s.hash == uint32(h) && s.length == wlen && c.word(s) == w {
			return s
		}
	}
}

// findSpaced looks up " " + tok without allocating or copying tok.
func (c *wordCache) findSpaced(tok string) *wordSlot {
	if c == nil || len(tok) >= 1024 {
		return nil
	}
	h := c.hashSpaced(tok)
	mask := uint64(len(c.slots) - 1)
	wlen := uint16(len(tok) + 1)
	for i := h >> c.shift; ; i = (i + 1) & mask {
		s := &c.slots[i]
		if s.length == 0 {
			return nil
		}
		if s.hash == uint32(h) && s.length == wlen && c.words[s.word] == ' ' && c.words[s.word+1:s.word+uint32(wlen)] == tok {
			return s
		}
	}
}
