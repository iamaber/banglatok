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
		if uint32(r|0x20)-'a' < 26 {
			return clsLatin
		}
		if uint32(r-'0') < 10 {
			return clsDigitASCII
		}
		return clsOther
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
			if b := s[3]; b < utf8.RuneSelf {
				if (b|0x20)-'a' >= 26 {
					return 3
				}
			} else if r, _ := utf8.DecodeRuneInString(s[3:]); classifyRune(r) != clsLatin {
				return 3
			}
		}
	}
	if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
		if len(s) == 2 {
			return 2
		}
		if b := s[2]; b < utf8.RuneSelf {
			if (b|0x20)-'a' >= 26 {
				return 2
			}
		} else if r, _ := utf8.DecodeRuneInString(s[2:]); classifyRune(r) != clsLatin {
			return 2
		}
	}
	return 0
}

// canStopBefore reports whether the chunks of text[:i], the last of which ends at i, are the same
// whatever text[i:] holds. A later mark can change the class of text[i]: K + U+0301 is U+1E30, which
// is not clsLatin, so it joins the 好 of 好K and turns the ' of 'sK into 's. ASCII after ASCII is safe
// except after ', and an ideograph never composes. Other pairs may be safe but are not claimed.
func canStopBefore(text string, i int) bool {
	if i == len(text) {
		return true
	}
	b := text[i]
	if b < utf8.RuneSelf {
		return b == ' ' || (b >= '\t' && b <= '\r') || (text[i-1] < utf8.RuneSelf && text[i-1] != '\'')
	}
	return b >= 0xE4 && b <= 0xE9 && isCJKIdeographStart(text[i:])
}

func isCJKIdeographStart(s string) bool {
	if len(s) < 3 {
		return false
	}
	b0, b1, b2 := s[0], s[1], s[2]
	return b1&0xC0 == 0x80 && b2&0xC0 == 0x80 && (b0 > 0xE4 || b1 >= 0xB8)
}

// PreTokenize partitions an already-normalized string norm into contiguous
// chunks such that concatenating (" " if hasSpace) + token reproduces " " + norm.
func PreTokenize(mode, norm string, emit func(hasSpace bool, token string)) {
	preTokenize(mode, norm, func(hasSpace bool, token string) bool {
		emit(hasSpace, token)
		return true
	})
}

func preTokenize(mode, norm string, emit func(hasSpace bool, token string) bool) {
	if len(norm) == 0 {
		return
	}
	if mode == PreTokenizerLeadSpace {
		for len(norm) > 0 {
			n := indexSpace(norm)
			if !emit(true, norm[:n]) {
				return
			}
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
		if b < utf8.RuneSelf {
			if (b|0x20)-'a' < 26 {
				i++
				for i < n {
					c := norm[i]
					if (c|0x20)-'a' < 26 {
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
				if !emit(hasSpace, norm[start:i]) {
					return
				}
				hasSpace = false
				continue
			}
			if b-'0' < 10 {
				i++
				for digits := 1; i < n && digits < 3; digits++ {
					if norm[i]-'0' < 10 {
						i++
					} else {
						break
					}
				}
				if !emit(hasSpace, norm[start:i]) {
					return
				}
				hasSpace = false
				continue
			}
			if !hasSpace && b == '\'' {
				if clen := isEnglishContraction(norm[i:]); clen > 0 {
					i += clen
					if !emit(false, norm[start:i]) {
						return
					}
					continue
				}
			}
			i++
			if !emit(hasSpace, norm[start:i]) {
				return
			}
			hasSpace = false
			continue
		}
		// UTF-8 for U+0980..U+09FF is 0xE0 0xA6..0xA7 0x80..0xBF.
		if b == 0xE0 && i+2 < n && (norm[i+1] == 0xA6 || norm[i+1] == 0xA7) {
			if norm[i+1] == 0xA7 && norm[i+2]-0xA6 <= 9 {
				i += 3
				for digits := 1; i+2 < n && digits < 3; digits++ {
					if norm[i] == 0xE0 && norm[i+1] == 0xA7 && norm[i+2]-0xA6 <= 9 {
						i += 3
					} else {
						break
					}
				}
				if !emit(hasSpace, norm[start:i]) {
					return
				}
				hasSpace = false
				continue
			}
			i += 3
			for i+2 < n {
				c0 := norm[i]
				if c0 == 0xE0 {
					c1 := norm[i+1]
					if c1 == 0xA6 || (c1 == 0xA7 && norm[i+2]-0xA6 > 9) {
						i += 3
						continue
					}
					break
				}
				if c0 == 0xE2 && norm[i+1] == 0x80 && (norm[i+2] == 0x8C || norm[i+2] == 0x8D) {
					i += 3
					continue
				}
				break
			}
			if !emit(hasSpace, norm[start:i]) {
				return
			}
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
		if !emit(hasSpace, norm[start:i]) {
			return
		}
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

func IsStage2TrailingPunct(r rune) bool {
	switch r {
	case '।', '.', ',', '?', '!':
		return true
	default:
		return false
	}
}

// PieceIsStrictWordOnly reports whether text is unicode-v1 word atoms after an optional space,
// with ZWJ/ZWNJ allowed only as continuations of a Bengali run.
func PieceIsStrictWordOnly(text string) bool {
	if len(text) > 0 && text[0] == ' ' {
		text = text[1:]
	}
	if len(text) == 0 || text[len(text)-1] == ' ' {
		return false
	}
	inBengali := false
	tokenLen := 0
	for _, r := range text {
		if r == ' ' {
			if tokenLen == 0 {
				return false
			}
			inBengali = false
			tokenLen = 0
			continue
		}
		switch classifyRune(r) {
		case clsBengali:
			inBengali = true
		case clsJoiner:
			if !inBengali {
				return false
			}
		case clsLatin, clsOtherLetter:
			inBengali = false
		default:
			return false
		}
		tokenLen++
	}
	return tokenLen > 0
}

// PieceIsWordOrTrailingPunct also accepts a word piece and one punctuation rune with no space.
func PieceIsWordOrTrailingPunct(text string) (ok bool, hasPunct bool) {
	if len(text) == 0 {
		return false, false
	}
	last, size := utf8.DecodeLastRuneInString(text)
	if IsStage2TrailingPunct(last) {
		if size == len(text) {
			return true, true
		}
		prefix := text[:len(text)-size]
		if prefix[len(prefix)-1] == ' ' {
			return false, false
		}
		return PieceIsStrictWordOnly(prefix), true
	}
	return PieceIsStrictWordOnly(text), false
}

// Stage2AllowWordPunct keeps the unicode-v1 word+trailing-punctuation boundary that must match
// Hugging Face export.
func Stage2AllowWordPunct(left, right string) bool {
	if !PieceIsStrictWordOnly(left) {
		return false
	}
	ok, _ := PieceIsWordOrTrailingPunct(right)
	return ok
}
