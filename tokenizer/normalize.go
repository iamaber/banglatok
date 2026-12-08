// Package tokenizer implements joint Unicode Unigram and BPE tokenizers in pure Go.
package tokenizer

import (
	"bytes"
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
	s = norm.NFC.String(strings.ToValidUTF8(s, "\uFFFD"))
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
	// composingPairs holds every listed pair whose second rune is a starter
	// that composes with the first, such as U+09C7 U+09BE.
	composingPairs [][2]rune
)

func init() {
	var maybe []rune
	var buf [2 * utf8.UTFMax]byte
	// One reused iterator compares NFC output segment by segment; Form.IsNormal
	// and Form.String allocate a reorder buffer per call.
	var it norm.Iter
	isNormal := func(s []byte) bool {
		it.Init(norm.NFC, s)
		for !it.Done() {
			segment := it.Next()
			if !bytes.HasPrefix(s, segment) {
				return false
			}
			s = s[len(segment):]
		}
		return len(s) == 0
	}
	for _, span := range fastRanges {
		flags := nfcLow[:]
		first := rune(0)
		if span[0] >= nfcLowLimit {
			first, flags = span[0], make([]uint8, span[1]-span[0]+1)
			nfcSegments = append(nfcSegments, nfcSegment{first, flags})
		}
		for r := span[0]; r <= span[1]; r++ {
			text := utf8.AppendRune(buf[:0], r)
			if !isNormal(text) || (r < utf8.RuneSelf && unicode.IsSpace(r) && r != ' ') {
				continue
			}
			p := norm.NFC.Properties(text)
			value := uint8(nfcListed)
			if p.BoundaryBefore() {
				value |= nfcBoundaryBefore
			} else if p.CCC() == 0 {
				value |= nfcStarterMaybe
				maybe = append(maybe, r)
			}
			if p.BoundaryAfter() {
				value |= nfcBoundaryAfter
			}
			flags[r-first] = value
		}
	}
	for _, span := range fastRanges {
		for a := span[0]; a <= span[1]; a++ {
			if nfcFlags(a) == 0 {
				continue
			}
			prefix := utf8.AppendRune(buf[:0], a)
			for _, b := range maybe {
				if !isNormal(utf8.AppendRune(prefix, b)) {
					composingPairs = append(composingPairs, [2]rune{a, b})
				}
			}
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
func alreadyNormalized(s string) bool {
	previous, previousFlags := rune(-1), uint8(nfcBoundaryAfter)
	nonBoundary := 0
	for i := 0; i < len(s); {
		r, width := rune(s[i]), 1
		if r >= utf8.RuneSelf {
			if bengali, ok := decodeThreeBytes(s[i:]); ok {
				r, width = bengali, 3
			} else {
				r, width = utf8.DecodeRuneInString(s[i:])
			}
		}
		i += width
		flags := nfcFlags(r)
		if flags == 0 || (r == ' ' && (previous == ' ' || previous < 0)) {
			return false
		}
		if previousFlags&nfcBoundaryAfter == 0 && flags&nfcBoundaryBefore == 0 &&
			(flags&nfcStarterMaybe == 0 || composes(previous, r)) {
			return false
		}
		if flags&nfcBoundaryBefore != 0 {
			nonBoundary = 0
		} else {
			nonBoundary++
			if nonBoundary >= 30 {
				return false
			}
		}
		previous, previousFlags = r, flags
	}
	return previous != ' '
}

func alreadyNormalizedNoSpace(s string) bool {
	if len(s) == 0 {
		return false
	}
	previous, previousFlags := rune(-1), uint8(nfcBoundaryAfter)
	nonBoundary := 0
	for i := 0; i < len(s); {
		r, width := rune(s[i]), 1
		if r >= utf8.RuneSelf {
			if bengali, ok := decodeThreeBytes(s[i:]); ok {
				r, width = bengali, 3
			} else {
				r, width = utf8.DecodeRuneInString(s[i:])
			}
		} else if r == ' ' {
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
		if flags&nfcBoundaryBefore != 0 {
			nonBoundary = 0
		} else {
			nonBoundary++
			if nonBoundary >= 30 {
				return false
			}
		}
		previous, previousFlags = r, flags
	}
	return true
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
	if !norm.NFC.IsNormalString(tok) {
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
