package tokenizer

import (
	"math/bits"
	"math/rand/v2"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

type wordCache struct {
	seed  [3]uint64
	slots []wordSlot
	shift uint
	words string
	ids   []uint32
	// stage2Flags are the model's Stage-2 flags by token ID, if it has any.
	stage2Flags []uint8
}

// wordSlot.count holds the ID count in its low 11 bits; a cached word has at
// most 1024 bytes and every ID covers at least one byte. For a one-ID word,
// bits 11 and 12 copy that ID's Stage-2 flags so the encoder needs no second
// load, and the top bit records an NFC boundary before the word.
const (
	slotCountMask      uint16 = 1<<11 - 1
	slotStage2Shift           = 11
	slotBoundaryBefore uint16 = 1 << 15
)

type wordSlot struct {
	hash   uint32
	word   uint32
	ids    uint32
	length uint16
	count  uint16
}

// newWordCache sizes a cache for the given number of words of text, whose
// IDs will be in ids. stage2Flags may be nil.
func newWordCache(text string, words int, ids []uint32, stage2Flags []uint8) *wordCache {
	bits := uint(3)
	for 1<<bits < 2*words {
		bits++
	}
	return &wordCache{
		seed:        [3]uint64{rand.Uint64(), rand.Uint64(), rand.Uint64()},
		slots:       make([]wordSlot, 1<<bits),
		shift:       64 - bits,
		words:       text,
		ids:         ids,
		stage2Flags: stage2Flags,
	}
}

// add indexes text[offset:offset+length], whose IDs are wordIDs, starting at
// c.ids[start]. A repeated word keeps its last IDs.
func (c *wordCache) add(offset, length uint32, wordIDs []uint32, start uint32) {
	w := c.words[offset : offset+length]
	slotIDs := start
	var flags uint16
	if len(wordIDs) == 1 {
		slotIDs = wordIDs[0]
		if c.stage2Flags != nil {
			flags = uint16(c.stage2Flags[slotIDs]) << slotStage2Shift
		}
	}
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
		f := nfcFlags(r)
		if f&nfcBoundaryBefore != 0 || (f == 0 && norm.NFC.PropertiesString(rest).BoundaryBefore()) {
			flags |= slotBoundaryBefore
		}
	}
	h := c.hash(w)
	mask := uint64(len(c.slots) - 1)
	j := h >> c.shift
	for c.slots[j].length != 0 && c.word(&c.slots[j]) != w {
		j = (j + 1) & mask
	}
	c.slots[j] = wordSlot{
		hash:   uint32(h),
		word:   offset,
		ids:    slotIDs,
		length: uint16(length),
		count:  uint16(len(wordIDs)) | flags,
	}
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
