// Package tokenizer implements lossless BPE and Unigram subword tokenizers for
// Bangla (Bengali), Banglish, English, and code-mixed text in pure Go.
//
// Load reads a JSON or compiled .bntok model. A loaded Tokenizer is safe for
// concurrent Encode and Decode calls.
package tokenizer

import (
	"bytes"
	"cmp"
	"slices"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

const Normalization = "nfc-whitespace-v1"

// Normalize applies NFC, trims and collapses Unicode whitespace and replaces invalid UTF-8 with
// U+FFFD. It preserves case, joiners, punctuation, accents and spelling variants.
func Normalize(s string) string {
	out, _ := normalize(s)
	return out
}

// normalize also reports whether it fell back to full NFC.
func normalize(s string) (string, bool) {
	previous, previousFlags := rune(-1), uint8(nfcBoundaryAfter)
	for i := 0; i < len(s); {
		r, width := rune(s[i]), 1
		if r >= utf8.RuneSelf {
			if three, ok := decodeThreeBytes(s[i:]); ok {
				r, width = three, 3
			} else {
				r, width = utf8.DecodeRuneInString(s[i:])
			}
		} else if r == ' ' && (previous == ' ' || previous < 0) {
			return normalizeFrom(s, i, previous)
		}
		flags := nfcFlags(r)
		if flags == 0 {
			if r == 0x09dc || r == 0x09dd || r == 0x09df || unicode.IsSpace(r) {
				return normalizeFrom(s, i, previous)
			}
			return collapseSpaces(nfc(strings.ToValidUTF8(s, "\uFFFD"))), true
		}
		if previousFlags&nfcBoundaryAfter == 0 && flags&nfcBoundaryBefore == 0 &&
			(flags&nfcStarterMaybe == 0 || composes(previous, r)) {
			return collapseSpaces(nfc(strings.ToValidUTF8(s, "\uFFFD"))), true
		}
		i += width
		previous, previousFlags = r, flags
	}
	if previous == ' ' {
		return s[:len(s)-1], false
	}
	return s, false
}

// normalizeFrom handles strings that are already normalized before i except for trailing spaces,
// expanding U+09DC, U+09DD and U+09DF and collapsing whitespace in one pass.
func normalizeFrom(s string, i int, previous rune) (string, bool) {
	var b strings.Builder
	b.Grow(len(s) + 16)
	b.WriteString(s[:i])
	from, previousFlags := i, uint8(nfcBoundaryAfter)
	for i < len(s) {
		start := i
		r, width := rune(s[i]), 1
		if r >= utf8.RuneSelf {
			if three, ok := decodeThreeBytes(s[i:]); ok {
				r, width = three, 3
			} else {
				r, width = utf8.DecodeRuneInString(s[i:])
			}
		}
		i += width
		flags := nfcFlags(r)
		if flags == 0 {
			switch {
			case r == 0x09dc || r == 0x09dd || r == 0x09df:
				b.WriteString(s[from:start])
				// U+09A1, U+09A2 and U+09AF all have nfcBoundaryBefore.
				switch r {
				case 0x09dc:
					b.WriteString("\u09a1\u09bc")
				case 0x09dd:
					b.WriteString("\u09a2\u09bc")
				default:
					b.WriteString("\u09af\u09bc")
				}
				from = i
				previous, previousFlags = 0x09bc, nfcLow[0x09bc]
			case unicode.IsSpace(r):
				b.WriteString(s[from:start])
				if previous >= 0 && previous != ' ' {
					b.WriteByte(' ')
					previous, previousFlags = ' ', nfcLow[' ']
				}
				from = i
			default:
				return collapseSpaces(nfc(strings.ToValidUTF8(s, "\uFFFD"))), true
			}
			continue
		}
		if r == ' ' {
			if previous < 0 || previous == ' ' {
				b.WriteString(s[from:start])
				from = i
				continue
			}
			previous, previousFlags = ' ', flags
			continue
		}
		if previousFlags&nfcBoundaryAfter == 0 && flags&nfcBoundaryBefore == 0 &&
			(flags&nfcStarterMaybe == 0 || composes(previous, r)) {
			return collapseSpaces(nfc(strings.ToValidUTF8(s, "\uFFFD"))), true
		}
		previous, previousFlags = r, flags
	}
	b.WriteString(s[from:])
	out := b.String()
	if previous == ' ' {
		return out[:len(out)-1], false
	}
	return out, false
}

func collapseSpaces(s string) string {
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

// x/text is not exact NFC: it truncates pair keys to uint16 (U+20041 U+0301 gives U+00C1), inserts
// U+034F after 30 non-starters and composes across a backward-combining starter (e U+09D7 U+0329 U+0302).
func nfc(s string) string {
	if needsExactNFC(s) {
		return nfcExact(s)
	}
	return norm.NFC.String(s)
}

// A rune decomposes to at most two non-starters and a starter carries at most three, so runs of
// runes without a boundary that are shorter than 13 stay below x/text's limit of 30.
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

var (
	supplementaryOnce       sync.Once
	supplementaryComposites [][3]rune
)

// Derived from the active x/text tables, not hardcoded, to stay in step with its Unicode version.
func getSupplementaryComposites() [][3]rune {
	supplementaryOnce.Do(func() {
		var buf [utf8.UTFMax]byte
		for c := rune(0x10000); c <= utf8.MaxRune; c++ {
			text := utf8.AppendRune(buf[:0], c)
			d := norm.NFD.Properties(text).Decomposition()
			if len(d) == 0 || utf8.RuneCount(d) < 2 || !bytes.Equal(norm.NFC.Bytes(text), text) {
				continue
			}
			b, size := utf8.DecodeLastRune(d)
			prefix := norm.NFC.Bytes(d[:len(d)-size])
			a, n := utf8.DecodeRune(prefix)
			if n != len(prefix) {
				continue
			}
			supplementaryComposites = append(supplementaryComposites, [3]rune{a, b, c})
		}
	})
	return supplementaryComposites
}

func composePair(a, b rune) rune {
	if l, v := a-hangulLBase, b-hangulVBase; l >= 0 && l < 19 && v >= 0 && v < hangulVCount {
		return hangulSBase + (l*hangulVCount+v)*hangulTCount
	}
	if s, t := a-hangulSBase, b-hangulTBase; s >= 0 && s < hangulSCount && s%hangulTCount == 0 && t > 0 && t < hangulTCount {
		return a + t
	}
	if a > 0xffff || b > 0xffff {
		for _, c := range getSupplementaryComposites() {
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

// A rune is listed only if NFC leaves it unchanged on its own.
const (
	nfcListed = 1 << iota
	nfcBoundaryBefore
	nfcBoundaryAfter
	// Combining class zero without a boundary before (for example Bengali
	// U+09BE): it can only compose with the immediately preceding rune.
	nfcStarterMaybe
)

// ASCII whitespace other than U+0020 is left unlisted; none of the other ranges contains Unicode
// whitespace.
var fastRanges = [][2]rune{
	{0x00, 0x7f}, {0x0964, 0x0965}, {0x0980, 0x09ff}, {0x200c, 0x200d}, {0x2010, 0x2027},
	{0x2030, 0x205e}, {0x20a0, 0x20c0}, {0x2100, 0x27bf}, {0xfe00, 0xfe0f}, {0x1f000, 0x1faff},
}

type nfcSegment struct {
	first rune
	flags []uint8
}

const nfcLowLimit = 0x2800

var (
	nfcLow      [nfcLowLimit]uint8
	nfcSegments []nfcSegment
)

// composingPairs holds every listed pair whose second rune is a starter that composes with the
// first. TestNFCFlagsAndComposingPairs recomputes it from x/text.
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
			// A rune without a decomposition is NFC on its own, so IsNormal runs only for the rest.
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

// False means unknown, not changed. Listed runes with a boundary between each pair cannot change;
// a class-zero rune without one composes only with its predecessor (see composingPairs).
func alreadyNormalized(s string) bool { return scanNormalized(s, true) }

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

func isNormalizedNoSpaceChunk(tok string, requireBoundaryBefore bool) bool {
	if alreadyNormalizedNoSpace(tok) {
		return !requireBoundaryBefore || hasNFCBoundaryBefore(tok)
	}
	// Precomposed Bengali nukta letters always expand in NFC; skip x/text for them.
	if len(tok) >= 3 && tok[0] == 0xe0 && (tok[1] == 0xa6 || tok[1] == 0xa7) {
		for i := 0; i+2 < len(tok); i++ {
			if tok[i] == 0xe0 && tok[i+1] == 0xa7 && (tok[i+2] == 0x9c || tok[i+2] == 0x9d || tok[i+2] == 0x9f) {
				return false
			}
		}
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

func decodeThreeBytes(s string) (rune, bool) {
	if len(s) < 3 || s[0]&0xf0 != 0xe0 || s[1]&0xc0 != 0x80 || s[2]&0xc0 != 0x80 {
		return 0, false
	}
	r := rune(s[0]&0x0f)<<12 | rune(s[1]&0x3f)<<6 | rune(s[2]&0x3f)
	return r, r >= 0x800 && (r < 0xd800 || r > 0xdfff)
}
