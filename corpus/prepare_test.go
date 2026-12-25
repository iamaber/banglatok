package corpus

import (
	"fmt"
	"math/bits"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func preparationFixture() []Record {
	return []Record{
		{Text: "  Cafe\u0301   has good coffee  ", Bucket: "english", Source: "fixture", Group: "solo", Attribution: "A&B"},
		{Text: "one two three four five six seven eight nine ten eleven twelve", Bucket: "english", Source: "fixture", Group: "z-near", Split: "train"},
		{Text: "twelve eleven ten nine eight seven six five four three two one", Bucket: "english", Source: "fixture", Group: "y-near", Split: "validation"},
		{Text: "tiny bridge", Bucket: "english", Source: "fixture", Group: "y-near"},
		{Text: "TINY BRIDGE!", Bucket: "english", Source: "fixture", Group: "a-heldout", Split: "test"},
		{Text: "আমি আজ অনেক ভালো আছি", Bucket: "bangla", Source: "fixture", Group: "a-heldout"},
		{Text: "ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE!!!", Bucket: "english", Source: "duplicate", Group: "copy"},
		{Text: "A separate validation sentence", Bucket: "english", Source: "fixture", Group: "validation-only", Split: "validation"},
		{Text: "Please email person@example.com", Bucket: "english", Source: "fixture", Group: "private"},
	}
}

func TestPrepareFilteredBridge(t *testing.T) {
	records := []Record{
		{Text: "A sentence from the training side", Bucket: "english", Source: "fixture", Group: "z-train", Split: "train"},
		{Text: "tiny", Bucket: "english", Source: "fixture", Group: "z-train"},
		{Text: "TINY!", Bucket: "english", Source: "fixture", Group: "a-test", Split: "test"},
	}
	out := t.TempDir()
	st, err := Prepare(records, out)
	if err != nil {
		t.Fatal(err)
	}
	if st.Rejected != 2 || st.Duplicates != 0 || st.Counts["test/english"] != 1 {
		t.Fatalf("rejected bridge must carry test priority: %+v", st)
	}
	if err := Read(filepath.Join(out, "test.jsonl"), func(r Record) error {
		if r.Group != "a-test" || r.Split != "test" {
			return fmt.Errorf("wrong connected group: %+v", r)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestPrepareFiltersBeforeDedupe(t *testing.T) {
	records := []Record{
		{Text: "password = value here", Bucket: "english", Source: "private", Group: "heldout", Split: "test"},
		{Text: "password value here", Bucket: "english", Source: "first-acceptable", Group: "copy"},
		{Text: "PASSWORD VALUE HERE!", Bucket: "english", Source: "duplicate", Group: "copy"},
	}
	out := t.TempDir()
	st, err := Prepare(records, out)
	if err != nil {
		t.Fatal(err)
	}
	if st.Rejected != 1 || st.Duplicates != 1 || st.Counts["test/english"] != 1 {
		t.Fatalf("unexpected accounting: %+v", st)
	}
	if err := Read(filepath.Join(out, "test.jsonl"), func(r Record) error {
		if r.Source != "first-acceptable" {
			return fmt.Errorf("lost first acceptable provenance: %+v", r)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestPrepareErrorTiming(t *testing.T) {
	for _, invalid := range []Record{
		{Text: "  leave   untouched ", Bucket: "english", Source: "fixture"},
		{Text: "  leave   untouched ", Bucket: "english", Source: "fixture", Group: "bad", Split: "invalid"},
	} {
		t.Run(invalid.Split+invalid.Group, func(t *testing.T) {
			records := preparationFixture()[:3]
			records = append(records, invalid, Record{Text: "  also   untouched "})
			out := filepath.Join(t.TempDir(), "not-created")
			st, err := Prepare(records, out)
			if err == nil || st.Input != 5 || st.NearLinks != 1 || st.Rejected != 0 || len(st.Counts) != 0 {
				t.Fatalf("unexpected validation result: %+v, %v", st, err)
			}
			if records[0].Text != "Café has good coffee" || records[3] != invalid || records[4].Text != "  also   untouched " {
				t.Fatalf("wrong normalization boundary: %+v", records)
			}
			if _, err := os.Stat(out); !os.IsNotExist(err) {
				t.Fatalf("validation must precede output creation: %v", err)
			}
		})
	}
	t.Run("output creation", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "file")
		if err := os.WriteFile(out, nil, 0644); err != nil {
			t.Fatal(err)
		}
		records := preparationFixture()
		st, err := Prepare(records, out)
		if err == nil || st.NearLinks != 1 || st.Rejected != 0 || st.Duplicates != 0 || len(st.Counts) != 0 || len(st.Characters) != 0 {
			t.Fatalf("filtering ran before output creation: %+v, %v", st, err)
		}
		if records[0].Text != "Café has good coffee" {
			t.Fatal("normalization must precede output creation")
		}
	})
}

// Literal output bytes are a contract.
func TestPrepareOutputBaseline(t *testing.T) {
	records := preparationFixture()
	before := append([]Record(nil), records...)
	out := t.TempDir()
	st, err := Prepare(records, out)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"train.jsonl":      `{"text":"Café has good coffee","bucket":"english","source":"fixture","group":"solo","attribution":"A\u0026B","split":"train"}` + "\n",
		"validation.jsonl": `{"text":"A separate validation sentence","bucket":"english","source":"fixture","group":"validation-only","attribution":"","split":"validation"}` + "\n",
		"test.jsonl": `{"text":"one two three four five six seven eight nine ten eleven twelve","bucket":"english","source":"fixture","group":"a-heldout","attribution":"","split":"test"}
{"text":"twelve eleven ten nine eight seven six five four three two one","bucket":"english","source":"fixture","group":"a-heldout","attribution":"","split":"test"}
{"text":"TINY BRIDGE!","bucket":"english","source":"fixture","group":"a-heldout","attribution":"","split":"test"}
{"text":"আমি আজ অনেক ভালো আছি","bucket":"bangla","source":"fixture","group":"a-heldout","attribution":"","split":"test"}
`,
		"stats.json": `{
  "input_records": 9,
  "quality_rejected": 2,
  "duplicates_removed": 1,
  "near_duplicate_links": 1,
  "split_bucket_records": {
    "test/bangla": 1,
    "test/english": 3,
    "train/english": 1,
    "validation/english": 1
  },
  "split_bucket_characters": {
    "test/bangla": 20,
    "test/english": 136,
    "train/english": 20,
    "validation/english": 30
  }
}`,
	}
	for name, expected := range want {
		got, err := os.ReadFile(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != expected {
			t.Errorf("%s bytes differ:\n%s", name, got)
		}
	}
	before[0].Text = "Café has good coffee"
	if !reflect.DeepEqual(records, before) {
		t.Errorf("Prepare must mutate only normalized input text: %+v", records)
	}
	expectedStats := Stats{Input: 9, Rejected: 2, Duplicates: 1, NearLinks: 1,
		Counts:     map[string]int{"test/bangla": 1, "test/english": 3, "train/english": 1, "validation/english": 1},
		Characters: map[string]int{"test/bangla": 20, "test/english": 136, "train/english": 20, "validation/english": 30}}
	if !reflect.DeepEqual(st, expectedStats) {
		t.Fatalf("stats differ: %+v", st)
	}
}

func TestPrivateText(t *testing.T) {
	for _, s := range []string{
		"01712345678",
		"Call 01712345678 now",
		"Call 01712-345678 now",
		"Call 01712 345678 now",
		"Call 017-1234-5678 now",
		"Call 0171 234 5678 now",
		"Call 01712\u2013345678 now",
		"8801712345678",
		"+8801712345678",
		"+880 1712 345678",
		"+880-1712-345678",
		"+88 01712-345678",
		"+880 01712345678",
		"a5+8801712345678",
		"ফোন ০১৭১২৩৪৫৬৭৮ নম্বরে",
		"ফোন ০১৭১২-৩৪৫৬৭৮।",
		"ফোন:০১৯১২ ৩৪৫৬৭৮",
		"+৮৮০১৭১২৩৪৫৬৭৮",
		"+৮৮০ ১৭১২ ৩৪৫৬৭৮",
		"৮৮০১৩১২৩৪৫৬৭৮এ",
		"mail me at person@example.com",
		"password = notasecret",
	} {
		if !privateText.MatchString(s) {
			t.Errorf("not detected: %q", s)
		}
	}
	for _, s := range []string{
		"01212345678 has no mobile operator code",
		"০১২১২৩৪৫৬৭৮",
		"0171234567 is one digit short",
		"017123456789 is one digit long",
		"০১৭১২৩৪৫৬৭৮৯",
		"101712345678",
		"১০১৭১২৩৪৫৬৭৮",
		"98801712345678",
		"৯৮৮০১৭১২৩৪৫৬৭৮",
		"01712--345678",
		"scores: 0 15 20 25 30 35",
		"between 2017 and 2018, 1,700,000 people",
		"১৯৭১ সালের ২৬ মার্চ",
	} {
		if privateText.MatchString(s) {
			t.Errorf("false positive: %q", s)
		}
	}
}

// a~b and b~c are within 3 SimHash bits of each other; a and c are not.
func TestPrepareNearDuplicatesDoNotChain(t *testing.T) {
	const (
		a = "river morning garden letter window market school family teacher village station journey weather holiday kitchen picture"
		b = "river morning garden letter window market school family w2530 village station journey weather holiday kitchen picture"
		c = "river morning w152 letter window market school family w2530 village station journey weather holiday kitchen picture"
	)
	distance := func(x, y string) int {
		hx, _ := simhash(x)
		hy, _ := simhash(y)
		return bits.OnesCount64(hx ^ hy)
	}
	if distance(a, b) > 3 || distance(b, c) > 3 || distance(a, c) <= 3 {
		t.Fatalf("fixture is not a chain: %d %d %d", distance(a, b), distance(b, c), distance(a, c))
	}
	for _, order := range [][]string{{a, b, c}, {a, c, b}, {b, a, c}, {b, c, a}, {c, a, b}, {c, b, a}} {
		var records []Record
		for _, text := range order {
			records = append(records, Record{Text: text, Bucket: "english", Source: "fixture", Group: text})
		}
		var st Stats
		got, err := prepareRecords(records, &st)
		if err != nil {
			t.Fatal(err)
		}
		groups := map[string]string{}
		for _, r := range got.records {
			groups[r.Text] = r.Group
		}
		// With b first it is the seed of both; otherwise b joins only one side.
		if order[0] == b {
			if st.NearLinks != 2 || groups[a] != groups[c] {
				t.Errorf("seed b must hold both neighbors: links=%d groups=%v", st.NearLinks, groups)
			}
		} else if st.NearLinks != 1 || groups[a] == groups[c] {
			t.Errorf("order %.20q: chain merged a and c: links=%d", order, st.NearLinks)
		}
	}
}

// An explicit group or an exact duplicate still links its records transitively.
func TestPrepareKeepsExplicitTransitivity(t *testing.T) {
	var st Stats
	got, err := prepareRecords([]Record{
		{Text: "first sentence of the pair", Bucket: "english", Source: "fixture", Group: "c", Split: "test"},
		{Text: "shared sentence text", Bucket: "english", Source: "fixture", Group: "c"},
		{Text: "SHARED SENTENCE TEXT!", Bucket: "english", Source: "fixture", Group: "b"},
		{Text: "last sentence of the pair", Bucket: "english", Source: "fixture", Group: "b"},
	}, &st)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range got.records {
		if r.Group != "b" || r.Split != "test" {
			t.Errorf("not linked: %+v", r)
		}
	}
}

// Replacing a file, unlike truncating it, leaves its other hard links intact.
func TestPrepareReplacesOutputsAtomically(t *testing.T) {
	out, old := t.TempDir(), t.TempDir()
	names := []string{"train.jsonl", "validation.jsonl", "test.jsonl", "stats.json"}
	for _, name := range names {
		if err := os.WriteFile(filepath.Join(out, name), []byte("old"), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.Link(filepath.Join(out, name), filepath.Join(old, name)); err != nil {
			t.Skip("hard links unsupported:", err)
		}
	}
	if _, err := Prepare(preparationFixture(), out); err != nil {
		t.Fatal(err)
	}
	for _, name := range names {
		if b, err := os.ReadFile(filepath.Join(old, name)); err != nil || string(b) != "old" {
			t.Errorf("%s was written in place: %q, %v", name, b, err)
		}
	}
	entries, err := os.ReadDir(out)
	if err != nil || len(entries) != len(names) {
		t.Errorf("temporary files left behind: %v, %v", entries, err)
	}
}
