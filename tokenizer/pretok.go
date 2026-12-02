package tokenizer

import (
	"unicode"
	"unicode/utf8"
)

const (
	PreTokenizerLeadSpace = "leadspace"
	PreTokenizerUnicodeV1 = "unicode-v1"
)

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
			if r, _ := utf8.DecodeRuneInString(s[3:]); classifyRune(r) != clsLatin {
				return 3
			}
		}
	}
	if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
		if len(s) == 2 {
			return 2
		}
		if r, _ := utf8.DecodeRuneInString(s[2:]); classifyRune(r) != clsLatin {
			return 2
		}
	}
	return 0
}

// PreTokenize partitions an already-normalized string norm into contiguous
// chunks such that concatenating (" " if hasSpace) + token reproduces " " + norm.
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

	hasSpace := true
	i, n := 0, len(norm)
	for i < n {
		b := norm[i]
		if b == ' ' {
			hasSpace = true
			i++
			continue
		}
		start := i
		// Fast path: ASCII letters, digits, contractions, and punctuation.
		if b < utf8.RuneSelf {
			if (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') {
				i++
				for i < n {
					c := norm[i]
					if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') {
						i++
						continue
					}
					if c < utf8.RuneSelf {
						break
					}
					nr, nw := utf8.DecodeRuneInString(norm[i:])
					if classifyRune(nr) != clsLatin {
						break
					}
					i += nw
				}
				emit(hasSpace, norm[start:i])
				hasSpace = false
				continue
			}
			if b >= '0' && b <= '9' {
				i++
				for digits := 1; i < n && digits < 3; digits++ {
					if c := norm[i]; c >= '0' && c <= '9' {
						i++
					} else {
						break
					}
				}
				emit(hasSpace, norm[start:i])
				hasSpace = false
				continue
			}
			if !hasSpace && b == '\'' {
				if clen := isEnglishContraction(norm[i:]); clen > 0 {
					i += clen
					emit(false, norm[start:i])
					continue
				}
			}
			i++
			emit(hasSpace, norm[start:i])
			hasSpace = false
			continue
		}
		// Fast path: Bengali block (U+0980..U+09FF is 0xE0 0xA6/0xA7 0x80..0xBF).
		if b == 0xE0 && i+2 < n && (norm[i+1] == 0xA6 || norm[i+1] == 0xA7) {
			if norm[i+1] == 0xA7 && norm[i+2] >= 0xA6 && norm[i+2] <= 0xAF {
				i += 3
				for digits := 1; i+2 < n && digits < 3; digits++ {
					if norm[i] == 0xE0 && norm[i+1] == 0xA7 && norm[i+2] >= 0xA6 && norm[i+2] <= 0xAF {
						i += 3
					} else {
						break
					}
				}
				emit(hasSpace, norm[start:i])
				hasSpace = false
				continue
			}
			i += 3
			for i+2 < n {
				c0 := norm[i]
				if c0 == 0xE0 && (norm[i+1] == 0xA6 || (norm[i+1] == 0xA7 && !(norm[i+2] >= 0xA6 && norm[i+2] <= 0xAF))) {
					i += 3
					continue
				}
				if c0 == 0xE2 && norm[i+1] == 0x80 && (norm[i+2] == 0x8C || norm[i+2] == 0x8D) {
					i += 3
					continue
				}
				break
			}
			emit(hasSpace, norm[start:i])
			hasSpace = false
			continue
		}
		r, w := utf8.DecodeRuneInString(norm[i:])
		cls := classifyRune(r)
		i += w
		switch cls {
		case clsLatin, clsOtherLetter:
			for i < n && norm[i] != ' ' {
				nr, nw := utf8.DecodeRuneInString(norm[i:])
				if classifyRune(nr) != cls {
					break
				}
				i += nw
			}
		}
		emit(hasSpace, norm[start:i])
		hasSpace = false
	}
}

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
