package tokenizer

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"strings"
	"testing"
)

// The bundled models' token IDs over the validation corpus are a contract.
// Each record hashes as a little-endian uint32 ID count followed by its IDs.
var validationGoldenHashes = map[string]string{
	"bn-bpe-58k": "916db3c335c04177710d22b8f1040df966beb319480f4f17d61bbbf638c2e391",
	"bn-bpe-28k": "dff64f50e88e5dc9f5b315c003cbc5ba655460c1091f7072ddcc9d274036a895",
}

func TestValidationGoldenHashes(t *testing.T) {
	corpus := os.Getenv("BNTOK_CORPUS")
	if corpus == "" {
		t.Skip("set BNTOK_CORPUS to the validation corpus")
	}
	texts := readValidationTexts(t, corpus)
	for name, want := range validationGoldenHashes {
		base := "../src/banglatok/pretrained/" + name
		compiled, err := Load(base + ".bntok")
		if err != nil {
			t.Fatal(err)
		}
		source, err := os.ReadFile(base + ".json")
		if err != nil {
			t.Fatal(err)
		}
		plain := mustLoadJSON(t, source)
		for label, tok := range map[string]*Tokenizer{"bntok": compiled, "json": plain} {
			h := sha256.New()
			var ids []int
			var b []byte
			for _, text := range texts {
				ids = tok.AppendEncode(ids[:0], text)
				b = binary.LittleEndian.AppendUint32(b[:0], uint32(len(ids)))
				for _, id := range ids {
					b = binary.LittleEndian.AppendUint32(b, uint32(id))
				}
				h.Write(b)
			}
			if got := hex.EncodeToString(h.Sum(nil)); got != want {
				t.Errorf("%s (%s): validation hash %s, want %s", name, label, got, want)
			}
		}
	}
}

func readValidationTexts(t *testing.T, path string) []string {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var texts []string
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 65536), 16<<20)
	for scanner.Scan() {
		var record struct {
			Text string `json:"text"`
		}
		if err := json.NewDecoder(strings.NewReader(scanner.Text())).Decode(&record); err != nil {
			t.Fatal(err)
		}
		texts = append(texts, record.Text)
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	return texts
}
