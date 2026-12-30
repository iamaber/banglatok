package corpus

import (
	"archive/zip"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/parquet-go/parquet-go"
)

func TestLoadSourcesFixtures(t *testing.T) {
	raw := t.TempDir()
	for _, dir := range []string{"banglatlit", "tatoeba", "wikipedia"} {
		if err := os.MkdirAll(filepath.Join(raw, dir), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	header := "id,text_transliterated,text_bengali\n"
	files := map[string]string{
		"train.csv":      header + "1,ami bhalo achi,আমি ভালো আছি\n2,hello বাংলা সবাই,শুধু বাংলা লেখা\n",
		"validation.csv": header,
		"test.csv":       header,
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(raw, "banglatlit", name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeZip(t, filepath.Join(raw, "tatoeba", "ben-eng.zip"), "ben.txt",
		"Hello\tহ্যালো\tattr one\nThank you\tধন্যবাদ\tattr two\n")
	writeZip(t, filepath.Join(raw, "tatoeba", "fra-eng.zip"), "fra.txt",
		"Hello\tBonjour\tattr one\n")

	id := sampledID(t)
	for shard := 0; shard < 2; shard++ {
		text := "a reference list of titles written only in Latin script\n" +
			"১ ২ ৩ ৪ ৫ ৬ ৭ ৮ ।\n" +
			"একটি বাংলা অনুচ্ছেদ যেখানে আটটির বেশি শব্দ রয়েছে"
		writeParquet(t, filepath.Join(raw, "wikipedia", fmt.Sprintf("bn-%d.parquet", shard)), []wikiRow{
			{ID: id, URL: "https://example.org/wiki/" + strconv.Itoa(shard), Text: text},
		})
	}

	records, err := LoadSources(raw)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []Record{
		{Text: "ami bhalo achi", Bucket: "banglish", Source: "banglatlit"},
		{Text: "আমি ভালো আছি", Bucket: "bangla", Source: "banglatlit"},
		{Text: "hello বাংলা সবাই", Bucket: "code-mixed", Source: "banglatlit"},
		{Text: "শুধু বাংলা লেখা", Bucket: "bangla", Source: "banglatlit"},
		{Text: "Hello", Bucket: "english", Source: "tatoeba-ben"},
		{Text: "হ্যালো", Bucket: "bangla", Source: "tatoeba-ben"},
		{Text: "Hello", Bucket: "english", Source: "tatoeba-fra"},
		{Bucket: "bangla", Source: "wikipedia-bn-20231101"},
	} {
		if !hasRecord(records, want) {
			t.Errorf("missing record %+v", want)
		}
	}
	if hasRecord(records, Record{Text: "Bonjour"}) {
		t.Error("French column was ingested")
	}
	if got := len(records); got != 11 {
		t.Fatalf("got %d records, want 11", got)
	}
}

func TestLoadSourcesAndAuditOfficialIgnorePartFiles(t *testing.T) {
	raw := t.TempDir()
	for _, dir := range []string{"banglatlit", "tatoeba", "wikipedia"} {
		if err := os.MkdirAll(filepath.Join(raw, dir), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	header := "id,text_transliterated,text_bengali\n"
	for _, name := range []string{"train.csv", "validation.csv", "test.csv"} {
		body := header
		if name == "train.csv" {
			body += "1,ami bhalo achi,আমি ভালো আছি\n"
		} else {
			body += "2,ekta alada bakko ache,একটা আলাদা বাক্য আছে\n"
		}
		p := filepath.Join(raw, "banglatlit", name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p+".part", []byte("corrupt partial data"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for _, lang := range []string{"ben", "fra"} {
		p := filepath.Join(raw, "tatoeba", lang+"-eng.zip")
		writeZip(t, p, lang+".txt", "Hello\tহ্যালো\tattr\n")
		if err := os.WriteFile(p+".part", []byte("not a zip"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	id := sampledID(t)
	for shard := 0; shard < 2; shard++ {
		p := filepath.Join(raw, "wikipedia", fmt.Sprintf("bn-%d.parquet", shard))
		writeParquet(t, p, []wikiRow{{
			ID:   id,
			URL:  "https://example.org/wiki/" + strconv.Itoa(shard),
			Text: "একটি বাংলা অনুচ্ছেদ যেখানে আটটির বেশি শব্দ রয়েছে",
		}})
		if err := os.WriteFile(p+".part", []byte("not a parquet"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(raw, "extra.part"), []byte("stray partial"), 0o600); err != nil {
		t.Fatal(err)
	}
	records, err := LoadSources(raw)
	if err != nil {
		t.Fatalf("LoadSources failed with .part files present: %v", err)
	}
	if got := len(records); got != 11 {
		t.Fatalf("got %d records with .part files present, want 11", got)
	}
	prepared := t.TempDir()
	writeAuditRecords(t, filepath.Join(prepared, "train.jsonl"), Record{Text: "An unrelated training sentence", Group: "safe", Split: "train"})
	count, overlap, err := AuditOfficial(prepared, raw)
	if err != nil || count != 2 || overlap != 0 {
		t.Fatalf("AuditOfficial with .part files present: count=%d overlap=%d err=%v", count, overlap, err)
	}
}

func TestMixedNeedsLettersOfBothScripts(t *testing.T) {
	for s, want := range map[string]bool{
		"hello বাংলা": true,
		"ড় ok":       true,
		"taka ৫০০":    false,
		"price ৳ now": false,
		"end। ok":     false,
		"বাংলা 2024":  false,
		"বাংলা Ⅳ":     false,
		"":            false,
	} {
		if got := mixed(s); got != want {
			t.Errorf("mixed(%q) = %v, want %v", s, got, want)
		}
	}
}

func hasRecord(records []Record, want Record) bool {
	for _, r := range records {
		if (want.Text == "" || r.Text == want.Text) &&
			(want.Bucket == "" || r.Bucket == want.Bucket) &&
			(want.Source == "" || r.Source == want.Source) {
			return true
		}
	}
	return false
}

func writeZip(t *testing.T, path, name, body string) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	w := zip.NewWriter(f)
	entry, err := w.Create(name)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := entry.Write([]byte(body)); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func writeParquet(t *testing.T, path string, rows []wikiRow) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	w := parquet.NewGenericWriter[wikiRow](f)
	if _, err := w.Write(rows); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func sampledID(t *testing.T) string {
	t.Helper()
	for i := 0; ; i++ {
		id := strconv.Itoa(i)
		h := sha256.Sum256([]byte(id))
		if h[0]%5 == 0 {
			return id
		}
	}
}
