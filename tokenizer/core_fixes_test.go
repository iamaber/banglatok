package tokenizer

import (
	"container/heap"
	"errors"
	"math/rand/v2"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

func loadBundled58k(t *testing.T) *Tokenizer {
	t.Helper()
	tok, err := Load(filepath.Join("..", "src", "banglatok", "pretrained", "bn-bpe-58k.bntok"))
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// texts with a non-normalized fragment after, inside or before normalized runs,
// so the fast path stops at different points.
func restartTexts() []string {
	frags := []string{
		"আমি বাংলায় গান গাই।", "ami bangla boli", "meetingটা কখন?", "e\u0301", "cafe\u0301",
		"বাংলা\u00a0ভাষা", "a\xffb", "\t", "  ", "\n", "ক\u09c7\u09be", "x" + strings.Repeat("\u0300", 31),
		"\U00020041\u0301", "don't", "১২৩৪", "🙂", "hello\u0301", " ", "ভাল" + strings.Repeat("\u09be", 31),
	}
	var texts []string
	for _, a := range frags {
		for _, b := range frags {
			texts = append(texts, a+" "+b, a+b, a+" "+b+" আমি বাংলায় গান গাই "+a)
		}
	}
	return texts
}

// Resuming after a late non-normalized token must give the same IDs as
// normalizing the whole text, for every limit and with a non-empty dst.
func TestPartialRestartMatchesFullNormalize(t *testing.T) {
	leadspace, err := TrainBPEv3(map[string]float64{" আমি": 9, " বাংলায়": 7, " গান": 5, "ami": 4, " bangla": 3, " boli": 3}, PreTokenizerLeadSpace, PieceOffset+36, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	leadspace.CacheWords = []string{" আমি", " গান"}
	fused := smallBPE(t)
	fused.Version, fused.SpaceFusion = 2, []int{PieceOffset, ByteOffset + 0xf0}
	models := map[string]*Tokenizer{"58k": loadBundled58k(t)}
	for name, m := range map[string]Model{"leadspace": leadspace, "v1": smallBPE(t), "v2": fused} {
		path := writeCompiledModel(t, m)
		tok, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}
		models[name] = tok
	}
	prefix := []int{7, 8, 9}
	resumed := 0
	for name, tok := range models {
		reference := func(text string, limit int) []int {
			dst := slices.Clone(prefix)
			if tok.model.Version == 3 {
				return tok.appendV3(dst, Normalize(text), limit)
			}
			return tok.appendNormalized(dst, len(dst), Normalize(text), new([]viterbiState), limit)
		}
		for _, text := range restartTexts() {
			if tok.model.Version == 3 {
				if _, _, resume, done := tok.appendV3IfNormalized(nil, text, 0); !done && resume > 0 {
					resumed++
				}
			}
			want := reference(text, 0)
			for limit := 0; limit <= len(want)-len(prefix)+1; limit++ {
				got := tok.AppendEncodeLimit(slices.Clone(prefix), text, limit)
				if expected := reference(text, limit); !slices.Equal(got, expected) {
					t.Fatalf("%s limit=%d %+q:\n got %v\nwant %v", name, limit, text, got, expected)
				}
			}
		}
	}
	if resumed == 0 {
		t.Fatal("no text resumed past its first token")
	}
}

func TestDecodeErrorsWrapSentinels(t *testing.T) {
	tok := loadBundled58k(t)
	for _, ids := range [][]int{{1}, {-5}, {tok.VocabSize()}, {PieceOffset, 3}} {
		_, err := tok.Decode(ids)
		if !errors.Is(err, ErrInvalidTokenID) {
			t.Fatalf("Decode(%v) = %v, want ErrInvalidTokenID", ids, err)
		}
		if bad := ids[len(ids)-1]; err.Error() != ErrInvalidTokenID.Error()+" "+itoa(bad) {
			t.Fatalf("Decode(%v) message %q", ids, err)
		}
		if _, err := tok.Expand(ids); !errors.Is(err, ErrInvalidTokenID) {
			t.Fatalf("Expand(%v) = %v, want ErrInvalidTokenID", ids, err)
		}
	}
	if _, err := tok.Decode([]int{ByteOffset + 0xe0}); !errors.Is(err, ErrInvalidUTF8) {
		t.Fatalf("Decode(lone lead byte) = %v, want ErrInvalidUTF8", err)
	}
	// DecodedLen agrees with AppendDecodeLimit on random sequences.
	rng := rand.New(rand.NewPCG(3, 4))
	for range 2000 {
		ids := make([]uint32, rng.IntN(12))
		for i := range ids {
			ids[i] = uint32(rng.IntN(tok.VocabSize() + 4))
		}
		skip := rng.IntN(2) == 0
		n, errLen := tok.DecodedLen(ids, skip, 1<<20)
		b, errDec := tok.AppendDecodeLimit(nil, ids, skip, 1<<20)
		if errLen == nil && errDec == nil && n != len(b) {
			t.Fatalf("%v: DecodedLen %d, decoded %d bytes", ids, n, len(b))
		}
		if errors.Is(errLen, ErrInvalidTokenID) != errors.Is(errDec, ErrInvalidTokenID) {
			t.Fatalf("%v: DecodedLen error %v, AppendDecodeLimit error %v", ids, errLen, errDec)
		}
		ints := make([]int, len(ids))
		for i, id := range ids {
			ints[i] = int(id)
		}
		if s, err := tok.Decode(ints); !skip && err == nil && errDec == nil && string(b) != s {
			t.Fatalf("%v: Decode %q, AppendDecode %q", ids, s, b)
		}
	}
}

func itoa(v int) string {
	if v < 0 {
		return "-" + itoa(-v)
	}
	if v < 10 {
		return string(rune('0' + v))
	}
	return itoa(v/10) + string(rune('0'+v%10))
}

// Slots copy their single ID's Stage-2 flags; the runtime keeps neither
// cache words nor BPE pieces or merges as Model values.
func TestCompactRuntimeState(t *testing.T) {
	tok := loadBundled58k(t)
	if tok.model.Pieces != nil || tok.model.Merges != nil || tok.model.CacheWords != nil {
		t.Fatal("runtime model retains pieces, merges or cache words")
	}
	checked := 0
	for _, s := range tok.cache.slots {
		if s.length == 0 || s.count&slotCountMask != 1 {
			continue
		}
		if got, want := uint8(s.count>>slotStage2Shift)&3, tok.stage2Flags[s.ids]; got != want {
			t.Fatalf("slot for ID %d has Stage-2 flags %d, want %d", s.ids, got, want)
		}
		if s.count&^(slotCountMask|3<<slotStage2Shift|slotBoundaryBefore) != 0 {
			t.Fatalf("slot for ID %d sets unused count bits: %#x", s.ids, s.count)
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("no single-ID slots")
	}
	pieces, _ := tok.Vocabulary()
	for i, p := range pieces {
		if p != tok.piece(i) || p == "" {
			t.Fatalf("piece %d = %q", i, p)
		}
	}
}

func TestTrainSuperBPEStage2RejectsBadInput(t *testing.T) {
	counts := map[string]float64{" আমি": 9, " বাংলায়": 7, " গান": 5}
	stage1, err := TrainBPEv3(counts, PreTokenizerUnicodeV1, PieceOffset+20, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	seqs := []WeightedTokens{{IDs: []int{0, 1, 2}, Weight: 1}}
	vocab := PieceOffset + len(stage1.Pieces) + 5
	noMerges := stage1
	noMerges.Merges = nil
	twoStage := stage1
	twoStage.Stage1Merges = len(stage1.Merges)
	for name, run := range map[string]func() (Model, error){
		"no merges":    func() (Model, error) { return TrainSuperBPEStage2(noMerges, seqs, vocab, 8, false, nil) },
		"already two":  func() (Model, error) { return TrainSuperBPEStage2(twoStage, seqs, vocab, 8, false, nil) },
		"unknown mode": func() (Model, error) { return TrainSuperBPEStage2Mode(stage1, seqs, vocab, 8, Stage2Mode(99), nil) },
		"negative ID": func() (Model, error) {
			return TrainSuperBPEStage2(stage1, []WeightedTokens{{IDs: []int{0, -1}, Weight: 1}}, vocab, 8, true, nil)
		},
		"ID past pieces": func() (Model, error) {
			return TrainSuperBPEStage2(stage1, []WeightedTokens{{IDs: []int{0, len(stage1.Pieces)}, Weight: 1}}, vocab, 8, false, nil)
		},
	} {
		if _, err := run(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// MinCharCount leaves rare characters out of the alphabet; they encode as
// bytes, never merge, and decode losslessly.
func TestTrainBPEv3MinCharCount(t *testing.T) {
	counts := map[string]float64{
		" আমি": 40, " বাংলায়": 30, " গান": 20, " ami": 20, " bangla": 10, "।": 10,
		" ঋ": 1, " Q": 1, " ж": 1, " 日本": 2, " café": 1, " \u200dক": 1,
	}
	plain, err := TrainBPEv3(counts, PreTokenizerUnicodeV1, PieceOffset+36, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	same, err := TrainBPEv3Config(counts, BPEConfig{PreTokenizer: PreTokenizerUnicodeV1, VocabSize: PieceOffset + 36, MaxPieceRunes: 8})
	if err != nil || !reflect.DeepEqual(same, plain) {
		t.Fatalf("MinCharCount 0 changed training: %v", err)
	}
	m, err := TrainBPEv3Config(counts, BPEConfig{PreTokenizer: PreTokenizerUnicodeV1, VocabSize: PieceOffset + 36, MaxPieceRunes: 8, MinCharCount: 3})
	if err != nil {
		t.Fatal(err)
	}
	has := map[string]bool{}
	for _, p := range m.Pieces {
		has[p.Text] = true
		for _, r := range p.Text {
			if r == 'ж' || r == '日' || r == '本' || r == 'é' {
				t.Fatalf("piece %q contains a left-out character", p.Text)
			}
		}
	}
	for _, kept := range []string{"ঋ", "Q", "\u200d", "।"} {
		if !has[kept] {
			t.Fatalf("whitelisted character %q was left out", kept)
		}
	}
	tok, err := New(m)
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"আমি ж বাংলায় 日本 café", "жж日本ж", "ঋQ\u200dক ami", "e\u0301 ж"} {
		ids := tok.Encode(text)
		got, err := tok.Decode(ids)
		if err != nil || got != Normalize(text) {
			t.Fatalf("%q: round trip %q, %v", text, got, err)
		}
	}
	// "ж" (two UTF-8 bytes) after the space piece encodes as raw bytes.
	if ids := tok.Encode("ж"); len(ids) != 3 || ids[1] >= PieceOffset || ids[2] >= PieceOffset {
		t.Fatalf("left-out ж encoded as %v", ids)
	}
	if _, err := TrainBPEv3Config(counts, BPEConfig{PreTokenizer: PreTokenizerUnicodeV1, VocabSize: PieceOffset + 36, MaxPieceRunes: 8, MinCharCount: -1}); err == nil {
		t.Fatal("accepted negative MinCharCount")
	}
}

// boxedPairHeap is the container/heap form pairHeap replaced.
type boxedPairHeap []pairItem

func (h boxedPairHeap) Len() int           { return len(h) }
func (h boxedPairHeap) Less(i, j int) bool { return pairHeap(h).less(i, j) }
func (h boxedPairHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *boxedPairHeap) Push(v any)        { *h = append(*h, v.(pairItem)) }
func (h *boxedPairHeap) Pop() any          { a := *h; v := a[len(a)-1]; *h = a[:len(a)-1]; return v }

func TestPairHeapMatchesContainerHeap(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	var typed pairHeap
	boxed := &boxedPairHeap{}
	for step := range 20000 {
		if rng.IntN(3) > 0 || len(typed) == 0 {
			// Few distinct counts and pairs force ties, including equal keys
			// with different revisions.
			item := pairItem{[2]int{rng.IntN(4), rng.IntN(4)}, float64(rng.IntN(5)), step}
			typed.push(item)
			heap.Push(boxed, item)
			continue
		}
		if got, want := typed.pop(), heap.Pop(boxed).(pairItem); got != want {
			t.Fatalf("step %d: pop %v, want %v", step, got, want)
		}
	}
}

func TestNormalizeChunkFastPathsAgree(t *testing.T) {
	for _, s := range []string{"ভাল" + strings.Repeat("\u09be", 40), "ক" + strings.Repeat("\u09cd", 30) + "\u09bc", "\U00020041\u0301", "a\u0b57\u0308"} {
		for _, chunk := range []string{s, " " + s} {
			if alreadyNormalized(chunk) && Normalize(chunk) != chunk {
				t.Fatalf("alreadyNormalized(%+q) disagrees with Normalize", chunk)
			}
		}
		if utf8.ValidString(s) && alreadyNormalizedNoSpace(s) && Normalize(s) != s {
			t.Fatalf("alreadyNormalizedNoSpace(%+q) disagrees with Normalize", s)
		}
	}
}
