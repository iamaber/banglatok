package tokenizer

import (
	"strings"
	"testing"
	"unicode/utf8"
)

// v4ReferenceNormalize specifies nfc-preserve-ws-v1 for tests only. Reuse the
// package's exact NFC implementation, bypassing v3's whitespace handling.
func v4ReferenceNormalize(s string) string {
	return nfc(strings.ToValidUTF8(s, "\uFFFD"))
}

// These literal expectations also serve as round-trip fixtures for future v4
// encoders. Keep whitespace visible and joiners unambiguous in the source.
var v4WhitespaceSpecCases = []struct {
	name, input, wantV4, wantV3 string
}{
	{
		"python",
		"def greet(name):\n    return 'Hello, ' + name\n",
		"def greet(name):\n    return 'Hello, ' + name\n",
		"def greet(name): return 'Hello, ' + name",
	},
	{
		"go",
		"func main() {\n\tprintln(\"হ্যালো\")\n}\n",
		"func main() {\n\tprintln(\"হ্যালো\")\n}\n",
		"func main() { println(\"হ্যালো\") }",
	},
	{
		"markdown",
		"- First  \n- Second\n\n```py\nif ok:\n    run()\n```\n",
		"- First  \n- Second\n\n```py\nif ok:\n    run()\n```\n",
		"- First - Second ```py if ok: run() ```",
	},
	{
		"bengali-matras",
		"ক\u09c7\u09be কো\nক\u09c7\u09d7 কৌ",
		"কো কো\nকৌ কৌ",
		"কো কো কৌ কৌ",
	},
	{
		"bengali-joiners",
		"র\u200d্যাব\tর\u200c্যাব  হঠাৎ",
		"র\u200d্যাব\tর\u200c্যাব  হঠাৎ",
		"র\u200d্যাব র\u200c্যাব হঠাৎ",
	},
	{
		"banglish-chat",
		"A: kemon acho?\r\nB: bhalo! তুমি?\r\n\r\nA: amio :)\r\n",
		"A: kemon acho?\r\nB: bhalo! তুমি?\r\n\r\nA: amio :)\r\n",
		"A: kemon acho? B: bhalo! তুমি? A: amio :)",
	},
	{
		"emoji-and-digits",
		"  👩\u200d💻  ১২৩  ",
		"  👩\u200d💻  ১২৩  ",
		"👩\u200d💻 ১২৩",
	},
	{
		"unicode-spaces",
		"\u00a0a\u2003\u2009b\u2028c\u2029",
		"\u00a0a\u2003\u2009b\u2028c\u2029",
		"a b c",
	},
	{
		"invalid-utf8-runs",
		"\xff\xfe\te\u0301\x80\n\xe0\xa6",
		"\uFFFD\té\uFFFD\n\uFFFD",
		"\uFFFD é\uFFFD \uFFFD",
	},
	{"mixed-line-endings", "a\rb\r\nc\nd", "a\rb\r\nc\nd", "a b c d"},
	{"blank-lines", "\n\n \t\n\n", "\n\n \t\n\n", ""},
	{"single-space", " ", " ", ""},
	{"ordinary-text", "হঠাৎ rain", "হঠাৎ rain", "হঠাৎ rain"},
	{"empty", "", "", ""},
}

func TestV4ReferenceNormalize(t *testing.T) {
	for _, tc := range v4WhitespaceSpecCases {
		t.Run(tc.name, func(t *testing.T) {
			got := v4ReferenceNormalize(tc.input)
			if got != tc.wantV4 {
				t.Errorf("v4ReferenceNormalize(%+q) = %+q, want %+q", tc.input, got, tc.wantV4)
			}
			if !utf8.ValidString(got) {
				t.Errorf("invalid UTF-8: %+q", got)
			}
			if again := v4ReferenceNormalize(got); again != got {
				t.Errorf("second normalization changed %+q to %+q", got, again)
			}
		})
	}
}

// Normalize remains the v3 contract. It trims even whitespace-only inputs
// and collapses internal newlines and indentation to a single ASCII space.
func TestV4WhitespaceSpecV3Delta(t *testing.T) {
	for _, tc := range v4WhitespaceSpecCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := Normalize(tc.input); got != tc.wantV3 {
				t.Errorf("v3 Normalize(%+q) = %+q, want %+q", tc.input, got, tc.wantV3)
			}
		})
	}
}
