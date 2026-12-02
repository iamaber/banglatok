package tokenizer

import (
	"unicode"
	"unicode/utf8"
)

const (
	// PreTokenizerLeadSpace attaches a leading ASCII space to every
	// whitespace-delimited word (uniform dummy prefix, stripped on Decode).
	PreTokenizerLeadSpace = "leadspace"

	// PreTokenizerUnicodeV1 splits normalized text on script transitions
	// (Bengali / Latin / other letters), max-3-digit numeric runs, and
	// punctuation/symbols, attaching a single leading space to the chunk
	// that follows it (uniform dummy prefix on the first chunk).
	PreTokenizerUnicodeV1 = "unicode-v1"
)

// ValidPreTokenizer reports whether mode is a supported v3 pre-tokenizer.
func ValidPreTokenizer(mode string) bool {
	return mode == PreTokenizerLeadSpace || mode == PreTokenizerUnicodeV1
}

type runeClass uint8

const (
	clsOther runeClass = iota
	clsBengali
	clsLatin
	clsOtherLetter
	clsDigitASCII
	clsDigitBengali
	clsJoiner
)

func classifyRune(r rune) runeClass {
	if r < utf8.RuneSelf {
		switch {
		case (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z'):
			return clsLatin
		case r >= '0' && r <= '9':
			return clsDigitASCII
		default:
			return clsOther
		}
	}
	switch {
	case r >= 0x09E6 && r <= 0x09EF:
		return clsDigitBengali
	case r >= 0x0980 && r <= 0x09FF:
		return clsBengali
	case r == 0x200C || r == 0x200D:
		return clsJoiner
	case r < 0x0250 && unicode.IsLetter(r):
		return clsLatin
	case unicode.IsLetter(r):
		return clsOtherLetter
	default:
		return clsOther
	}
}

func isEnglishContraction(s string) int {
	if len(s) < 2 || s[0] != '\'' {
		return 0
	}
	c1 := s[1] | 0x20
	if len(s) >= 3 {
		c2 := s[2] | 0x20
		if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
			if len(s) == 3 {
				return 3
			}
			r, _ := utf8.DecodeRuneInString(s[3:])
			if classifyRune(r) != clsLatin {
				return 3
			}
		}
	}
	if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
		if len(s) == 2 {
			return 2
		}
		r, _ := utf8.DecodeRuneInString(s[2:])
		if classifyRune(r) != clsLatin {
			return 2
		}
	}
	return 0
}

// PreTokenize partitions an already-normalized string norm into contiguous
// chunks, passing (hasSpace, chunk) to emit. Concatenating (" " if hasSpace)
// + chunk reproduces " " + norm byte-for-byte for every non-empty normalized
// string.
func PreTokenize(mode, norm string, emit func(hasSpace bool, token string)) {
	if len(norm) == 0 {
		return
	}
	if mode == PreTokenizerLeadSpace {
		for len(norm) > 0 {
			n := indexSpace(norm)
			emit(true, norm[:n])
			norm = norm[min(n+1, len(norm)):]
		}
		return
	}

	// PreTokenizerUnicodeV1
	hasSpace := true
	i := 0
	n := len(norm)
	for i < n {
		if norm[i] == ' ' {
			hasSpace = true
			i++
			continue
		}
		start := i
		r, w := utf8.DecodeRuneInString(norm[i:])
		if !hasSpace && r == '\'' {
			if clen := isEnglishContraction(norm[i:]); clen > 0 {
				i += clen
				emit(false, norm[start:i])
				continue
			}
		}
		cls := classifyRune(r)
		i += w
		switch cls {
		case clsBengali:
			for i < n && norm[i] != ' ' {
				nr, nw := utf8.DecodeRuneInString(norm[i:])
				nc := classifyRune(nr)
				if nc != clsBengali && nc != clsJoiner {
					break
				}
				i += nw
			}
		case clsLatin, clsOtherLetter:
			for i < n && norm[i] != ' ' {
				nr, nw := utf8.DecodeRuneInString(norm[i:])
				if classifyRune(nr) != cls {
					break
				}
				i += nw
			}
		case clsDigitASCII, clsDigitBengali:
			digits := 1
			for i < n && norm[i] != ' ' && digits < 3 {
				nr, nw := utf8.DecodeRuneInString(norm[i:])
				if classifyRune(nr) != cls {
					break
				}
				i += nw
				digits++
			}
		default:
			// clsOther / standalone clsJoiner: emit a single rune so
			// punctuation and symbols never glue onto words or bloat vocab.
		}
		emit(hasSpace, norm[start:i])
		hasSpace = false
	}
}

// PieceIsWordOnly reports whether a piece text (ignoring any leading space)
// contains only letters/Bengali marks/joiners (no punctuation, symbols, or
// digits). Used to keep Stage-2 SuperBPE merges off punctuation and numbers.
func PieceIsWordOnly(text string) bool {
	if len(text) > 0 && text[0] == ' ' {
		text = text[1:]
	}
	if len(text) == 0 {
		return false
	}
	for _, r := range text {
		if r == ' ' {
			continue
		}
		c := classifyRune(r)
		if c != clsBengali && c != clsLatin && c != clsOtherLetter && c != clsJoiner {
			return false
		}
	}
	return true
}
