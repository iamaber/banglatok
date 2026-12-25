// Package tokenizer implements joint Unicode Unigram and BPE tokenizers in pure Go.
package tokenizer

import (
	"cmp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

const Normalization = "nfc-whitespace-v1"

// Normalize applies NFC, trims whitespace and collapses Unicode whitespace.
// It preserves case, joiners, punctuation, accents and spelling variants.
// Invalid UTF-8 is replaced with U+FFFD before normalization.
func Normalize(s string) string {
	if alreadyNormalized(s) {
		return s
	}
	s = nfc(strings.ToValidUTF8(s, "\uFFFD"))
	previousSpace := true
	for _, r := range s {
		if unicode.IsSpace(r) {
			if r != ' ' || previousSpace {
				return strings.Join(strings.Fields(s), " ")
			}
			previousSpace = true
		} else {
			previousSpace = false
		}
	}
	return strings.TrimSuffix(s, " ")
}

// nfc returns the canonical composition of valid UTF-8 s. x/text is exact for
// most text, but three of its shortcuts are not NFC: it keys composition pairs
// by uint16, so U+20041 U+0301 becomes U+00C1; its stream-safe mode inserts
// U+034F after 30 non-starters; and it lets a mark compose across a class-zero
// rune that combines backward, so "a\u0B57\u0308" becomes "\u00E4\u0B57".
// Text that could hit any of them goes through nfcExact instead.
func nfc(s string) string {
	if needsExactNFC(s) {
		return nfcExact(s)
	}
	return norm.NFC.String(s)
}

// needsExactNFC reports whether x/text might not produce NFC for s: s has a
// supplementary rune, a class-zero rune without a boundary before it is
// followed by another rune without one, or a run of runes without a boundary
// is long enough for x/text to insert U+034F. A rune decomposes to at most two
// non-starters and a starter carries at most three, so runs shorter than 13
// stay below x/text's limit of 30.
func needsExactNFC(s string) bool {
	run, afterMaybe := 0, false
	for i := 0; i < len(s); {
		b := s[i]
		if b < utf8.RuneSelf {
			run, afterMaybe, i = 0, false, i+1
			continue
		}
		if b >= 0xf0 {
			return true
		}
		p := norm.NFC.PropertiesString(s[i:])
		i += max(p.Size(), 1)
		if p.BoundaryBefore() {
			run, afterMaybe = 0, false
			continue
		}
		if run++; run > 12 || afterMaybe {
			return true
		}
		afterMaybe = p.CCC() == 0
	}
	return false
}

type cccRune struct {
	r   rune
	ccc uint8
}

// Hangul syllables compose algorithmically (Unicode section 3.12).
const (
	hangulSBase  = 0xac00
	hangulLBase  = 0x1100
	hangulVBase  = 0x1161
	hangulTBase  = 0x11a7
	hangulVCount = 21
	hangulTCount = 28
	hangulNCount = hangulVCount * hangulTCount
	hangulSCount = 19 * hangulNCount
)

// nfcExact implements UAX #15 directly: full canonical decomposition, an
// unbounded stable sort of non-starters by combining class, then canonical
// composition with the last unblocked starter.
func nfcExact(s string) string {
	runes := make([]cccRune, 0, len(s))
	var buf [utf8.UTFMax]byte
	for _, r := range s {
		if offset := r - hangulSBase; offset >= 0 && offset < hangulSCount {
			runes = append(runes, cccRune{hangulLBase + offset/hangulNCount, 0},
				cccRune{hangulVBase + offset%hangulNCount/hangulTCount, 0})
			if t := offset % hangulTCount; t != 0 {
				runes = append(runes, cccRune{hangulTBase + t, 0})
			}
			continue
		}
		p := norm.NFD.Properties(utf8.AppendRune(buf[:0], r))
		decomposition := p.Decomposition()
		if decomposition == nil {
			runes = append(runes, cccRune{r, p.CCC()})
			continue
		}
		for len(decomposition) > 0 {
			q := norm.NFD.Properties(decomposition)
			d, size := utf8.DecodeRune(decomposition)
			runes = append(runes, cccRune{d, q.CCC()})
			decomposition = decomposition[size:]
		}
	}
	for i := 0; i < len(runes); {
		j := i
		for j < len(runes) && runes[j].ccc != 0 {
			j++
		}
		if j-i > 1 {
			slices.SortStableFunc(runes[i:j], func(x, y cccRune) int { return cmp.Compare(x.ccc, y.ccc) })
		}
		i = max(j, i+1)
	}
	out, starter := runes[:0], -1
	for _, c := range runes {
		if starter >= 0 {
			last := out[len(out)-1].ccc
			if len(out)-1 == starter || (last != 0 && last < c.ccc) {
				if composite := composePair(out[starter].r, c.r); composite >= 0 {
					out[starter].r = composite
					continue
				}
			}
		}
		if c.ccc == 0 {
			starter = len(out)
		}
		out = append(out, c)
	}
	b := make([]byte, 0, len(s))
	for _, c := range out {
		b = utf8.AppendRune(b, c.r)
	}
	return string(b)
}

// supplementaryComposites lists every canonical composition involving a
// supplementary rune in the golang.org/x/text/unicode/norm tables, ordered by
// composite. TestSupplementaryComposites recomputes it.
var supplementaryComposites = [...][3]rune{
	{0x105d2, 0x0307, 0x105c9}, {0x105da, 0x0307, 0x105e4}, {0x11099, 0x110ba, 0x1109a},
	{0x1109b, 0x110ba, 0x1109c}, {0x110a5, 0x110ba, 0x110ab}, {0x11131, 0x11127, 0x1112e},
	{0x11132, 0x11127, 0x1112f}, {0x11347, 0x1133e, 0x1134b}, {0x11347, 0x11357, 0x1134c},
	{0x11382, 0x113c9, 0x11383}, {0x11384, 0x113bb, 0x11385}, {0x1138b, 0x113c2, 0x1138e},
	{0x11390, 0x113c9, 0x11391}, {0x113c2, 0x113c2, 0x113c5}, {0x113c2, 0x113b8, 0x113c7},
	{0x113c2, 0x113c9, 0x113c8}, {0x114b9, 0x114ba, 0x114bb}, {0x114b9, 0x114b0, 0x114bc},
	{0x114b9, 0x114bd, 0x114be}, {0x115b8, 0x115af, 0x115ba}, {0x115b9, 0x115af, 0x115bb},
	{0x11935, 0x11930, 0x11938}, {0x1611e, 0x1611e, 0x16121}, {0x1611e, 0x16129, 0x16122},
	{0x1611e, 0x1611f, 0x16123}, {0x16129, 0x1611f, 0x16124}, {0x1611e, 0x16120, 0x16125},
	{0x16121, 0x1611f, 0x16126}, {0x16122, 0x1611f, 0x16127}, {0x16121, 0x16120, 0x16128},
	{0x16d67, 0x16d67, 0x16d68}, {0x16d63, 0x16d67, 0x16d69}, {0x16d69, 0x16d67, 0x16d6a},
}

// composePair returns the primary composite of starter a and b, or -1.
func composePair(a, b rune) rune {
	if l, v := a-hangulLBase, b-hangulVBase; l >= 0 && l < 19 && v >= 0 && v < hangulVCount {
		return hangulSBase + (l*hangulVCount+v)*hangulTCount
	}
	if s, t := a-hangulSBase, b-hangulTBase; s >= 0 && s < hangulSCount && s%hangulTCount == 0 && t > 0 && t < hangulTCount {
		return a + t
	}
	if a > 0xffff || b > 0xffff {
		for _, c := range supplementaryComposites {
			if c[0] == a && c[1] == b {
				return c[2]
			}
		}
		return -1
	}
	// x/text composes BMP pairs exactly; only supplementary keys collide.
	var pair, composed [2 * utf8.UTFMax]byte
	in := utf8.AppendRune(utf8.AppendRune(pair[:0], a), b)
	if norm.NFC.Properties(in).BoundaryAfter() {
		return -1
	}
	result := norm.NFC.Append(composed[:0], in...)
	if r, size := utf8.DecodeRune(result); size == len(result) {
		return r
	}
	return -1
}

// Per-rune NFC facts for the scripts this tokenizer targets. A rune is listed
// only if NFC leaves it unchanged on its own.
const (
	nfcListed = 1 << iota
	nfcBoundaryBefore
	nfcBoundaryAfter
	// Combining class zero without a boundary before (for example Bengali
	// U+09BE): it can only compose with the immediately preceding rune.
	nfcStarterMaybe
)

// fastRanges are ASCII, Bengali, danda, joiners, punctuation, symbols and
// emoji. ASCII whitespace other than U+0020 is left unlisted; none of the
// other ranges contains Unicode whitespace.
var fastRanges = [][2]rune{
	{0x00, 0x7f}, {0x0964, 0x0965}, {0x0980, 0x09ff}, {0x200c, 0x200d}, {0x2010, 0x2027},
	{0x2030, 0x205e}, {0x20a0, 0x20c0}, {0x2100, 0x27bf}, {0xfe00, 0xfe0f}, {0x1f000, 0x1faff},
}

type nfcSegment struct {
	first rune
	flags []uint8
}

// nfcLowLimit bounds the directly indexed table; rarer ranges use segments.
const nfcLowLimit = 0x2800

var (
	nfcLow      [nfcLowLimit]uint8
	nfcSegments []nfcSegment
)

// composingPairs holds every pair of runes with nfcFlags whose second rune is a
// starter that composes with the first. TestNFCFlagsAndComposingPairs
// recomputes it from x/text.
var composingPairs = [...][2]rune{{0x09c7, 0x09be}, {0x09c7, 0x09d7}}

func init() { buildNFCFlags() }

func buildNFCFlags() {
	var buf [utf8.UTFMax]byte
	for _, span := range fastRanges {
		flags := nfcLow[:]
		first := rune(0)
		if span[0] >= nfcLowLimit {
			first, flags = span[0], make([]uint8, span[1]-span[0]+1)
			nfcSegments = append(nfcSegments, nfcSegment{first, flags})
		}
		for r := span[0]; r <= span[1]; r++ {
			if r < utf8.RuneSelf && unicode.IsSpace(r) && r != ' ' {
				continue
			}
			text := utf8.AppendRune(buf[:0], r)
			p := norm.NFC.Properties(text)
			// A rune without a decomposition is NFC on its own; the few
			// with one need the full check.
			if p.Decomposition() != nil && !norm.NFC.IsNormal(text) {
				continue
			}
			value := uint8(nfcListed)
			if p.BoundaryBefore() {
				value |= nfcBoundaryBefore
			} else if p.CCC() == 0 {
				value |= nfcStarterMaybe
			}
			if p.BoundaryAfter() {
				value |= nfcBoundaryAfter
			}
			flags[r-first] = value
		}
	}
}

func nfcFlags(r rune) uint8 {
	if r < nfcLowLimit {
		return nfcLow[r]
	}
	for _, segment := range nfcSegments {
		if offset := r - segment.first; offset >= 0 && int(offset) < len(segment.flags) {
			return segment.flags[offset]
		}
	}
	return 0
}

func composes(a, b rune) bool {
	for _, pair := range composingPairs {
		if pair == [2]rune{a, b} {
			return true
		}
	}
	return false
}

// alreadyNormalized proves, without allocating, that Normalize(s) == s for
// common Bangla/English/Banglish text. False means "unknown", not "changes".
// NFC cannot change a string of listed runes when every adjacent pair has a
// normalization boundary between them. Marks with nonzero combining classes
// have no boundary on either side, so any pair that could reorder fails. A
// class-zero rune without a boundary before can only compose with the rune
// immediately before it, which composingPairs answers exactly.
func alreadyNormalized(s string) bool { return scanNormalized(s, true) }

// alreadyNormalizedNoSpace is alreadyNormalized for a non-empty chunk without
// ASCII spaces.
func alreadyNormalizedNoSpace(s string) bool { return s != "" && scanNormalized(s, false) }

func scanNormalized(s string, spaces bool) bool {
	previous, previousFlags := rune(-1), uint8(nfcBoundaryAfter)
	for i := 0; i < len(s); {
		r, width := rune(s[i]), 1
		if r >= utf8.RuneSelf {
			if bengali, ok := decodeThreeBytes(s[i:]); ok {
				r, width = bengali, 3
			} else {
				r, width = utf8.DecodeRuneInString(s[i:])
			}
		} else if r == ' ' && (!spaces || previous == ' ' || previous < 0) {
			return false
		}
		i += width
		flags := nfcFlags(r)
		if flags == 0 {
			return false
		}
		if previousFlags&nfcBoundaryAfter == 0 && flags&nfcBoundaryBefore == 0 &&
			(flags&nfcStarterMaybe == 0 || composes(previous, r)) {
			return false
		}
		previous, previousFlags = r, flags
	}
	return previous != ' '
}

// isNormalizedNoSpaceChunk reports whether tok (which must be non-empty and
// contain no ASCII space) is unchanged by Normalize. When requireBoundaryBefore
// is true, it also verifies that tok begins with an NFC boundary so appending
// it to an already-normalized prefix cannot compose or reorder across the join.
func isNormalizedNoSpaceChunk(tok string, requireBoundaryBefore bool) bool {
	if alreadyNormalizedNoSpace(tok) {
		return !requireBoundaryBefore || hasNFCBoundaryBefore(tok)
	}
	if !utf8.ValidString(tok) {
		return false
	}
	if requireBoundaryBefore && !norm.NFC.PropertiesString(tok).BoundaryBefore() {
		return false
	}
	if needsExactNFC(tok) || !norm.NFC.IsNormalString(tok) {
		return false
	}
	for _, r := range tok {
		if unicode.IsSpace(r) {
			return false
		}
	}
	return true
}

// decodeThreeBytes decodes a valid three-byte UTF-8 rune, such as Bengali,
// at the start of s; it reports false for anything else.
func decodeThreeBytes(s string) (rune, bool) {
	if len(s) < 3 || s[0]&0xf0 != 0xe0 || s[1]&0xc0 != 0x80 || s[2]&0xc0 != 0x80 {
		return 0, false
	}
	r := rune(s[0]&0x0f)<<12 | rune(s[1]&0x3f)<<6 | rune(s[2]&0x3f)
	return r, r >= 0x800 && (r < 0xd800 || r > 0xdfff)
}
