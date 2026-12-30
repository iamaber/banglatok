package native

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"
	"weak"

	"github.com/iamaber/banglatok/tokenizer"
)

var settledTime = time.Now().Add(-time.Hour)

// writeModel overwrites path in place with a model whose only piece is piece.
func writeModel(t *testing.T, path, piece string, modified time.Time) {
	t.Helper()
	m := tokenizer.Model{Version: 1, Algorithm: "unigram", Normalization: tokenizer.Normalization,
		Pieces: []tokenizer.Piece{{Text: piece, Score: -1}}}
	saved := filepath.Join(t.TempDir(), "saved.json")
	if err := m.Save(saved); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(saved)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	touch(t, path, modified)
}

func touch(t *testing.T, path string, modified time.Time) {
	t.Helper()
	if err := os.Chtimes(path, modified, modified); err != nil {
		t.Fatal(err)
	}
}

func open(t *testing.T, r *Registry, path string) uint64 {
	t.Helper()
	loaded, err := r.call(request{Operation: "load", Path: path})
	if err != nil {
		t.Fatal(err)
	}
	return loaded.Handle
}

func act(t *testing.T, r *Registry, operation string, handle uint64) {
	t.Helper()
	if _, err := r.call(request{Operation: operation, Handle: handle}); err != nil {
		t.Fatal(err)
	}
}

func knows(t *testing.T, r *Registry, handle uint64, piece string) bool {
	t.Helper()
	batch, err := encodeTexts(r, handle, []string{piece}, 1)
	if err != nil {
		t.Fatal(err)
	}
	return slices.Equal(batch[0], []int{tokenizer.PieceOffset})
}

// inUse counts the models that a later load could still share.
func inUse(r *Registry) int {
	runtime.GC()
	r.cache.mu.Lock()
	defer r.cache.mu.Unlock()
	n := 0
	for _, p := range r.cache.models {
		if p.Value() != nil {
			n++
		}
	}
	return n
}

func TestLoadsShareOneModel(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.json")
	writeModel(t, path, "aa", settledTime)
	var r Registry
	handles := make([]uint64, 8)
	var workers sync.WaitGroup
	for i := range handles {
		workers.Go(func() {
			loaded, err := r.call(request{Operation: "load", Path: path})
			if err != nil {
				t.Error(err)
			}
			handles[i] = loaded.Handle
		})
	}
	workers.Wait()
	for _, handle := range handles[1:] {
		if handle == handles[0] || r.models[handle] != r.models[handles[0]] {
			t.Fatal("concurrent loads must return distinct handles to one model")
		}
	}
	last := handles[len(handles)-1]
	for _, handle := range handles[:len(handles)-1] {
		act(t, &r, "close", handle)
	}
	if _, err := r.model(handles[0]); err == nil {
		t.Fatal("closed handle still works")
	}
	if !knows(t, &r, last, "aa") {
		t.Fatal("closing one handle changed another")
	}
	act(t, &r, "close", last)
	if n := inUse(&r); n != 0 {
		t.Fatalf("%d models retained after the last close", n)
	}
}

func TestLoadIdentifiesFilesNotPaths(t *testing.T) {
	first, second := t.TempDir(), t.TempDir()
	writeModel(t, filepath.Join(first, "model.json"), "aa", settledTime)
	writeModel(t, filepath.Join(second, "model.json"), "bb", settledTime)
	var r Registry
	t.Chdir(first)
	relative := open(t, &r, "model.json")
	if absolute := open(t, &r, filepath.Join(first, "model.json")); r.models[absolute] != r.models[relative] {
		t.Fatal("relative and absolute paths to one file must share")
	}
	t.Chdir(second)
	if moved := open(t, &r, "model.json"); !knows(t, &r, moved, "bb") || !knows(t, &r, relative, "aa") {
		t.Fatal("a changed working directory loaded the wrong model")
	}
}

func TestReplacedModelIsLoadedAgain(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.json")
	writeModel(t, path, "aa", settledTime)
	var r Registry
	old := open(t, &r, path)
	act(t, &r, "keep", old)

	writeModel(t, path, "bb", settledTime.Add(time.Second))
	if replaced := open(t, &r, path); !knows(t, &r, replaced, "bb") || !knows(t, &r, old, "aa") {
		t.Fatal("same-size overwrite served stale, or changed an open handle")
	}

	// Two writes in one tick of a coarse file clock leave the size and time equal.
	now := time.Now()
	writeModel(t, path, "cc", now)
	open(t, &r, path)
	writeModel(t, path, "dd", now)
	if replaced := open(t, &r, path); !knows(t, &r, replaced, "dd") {
		t.Fatal("overwrite within one clock tick served stale")
	}

	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if _, err := r.call(request{Operation: "load", Path: path}); !os.IsNotExist(err) {
		t.Fatalf("load of a deleted model: %v", err)
	}
}

func TestChangedSidecarIsLoadedAgain(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.json")
	writeModel(t, path, "aa", settledTime)
	var r Registry
	plain := open(t, &r, path)
	if err := tokenizer.WriteCompiled(path); err != nil {
		t.Fatal(err)
	}
	touch(t, tokenizer.CompiledPath(path), settledTime)
	compiled := open(t, &r, path)
	if r.models[compiled] == r.models[plain] {
		t.Fatal("a new compiled file must be noticed")
	}
	touch(t, tokenizer.CompiledPath(path), settledTime.Add(time.Second))
	if again := open(t, &r, path); r.models[again] == r.models[compiled] {
		t.Fatal("a changed compiled file must be noticed")
	}
}

func TestFailedLoadIsNotCached(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.json")
	if err := os.WriteFile(path, []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	touch(t, path, settledTime)
	var r Registry
	var workers sync.WaitGroup
	for range 8 {
		workers.Go(func() {
			if _, err := r.call(request{Operation: "load", Path: path}); err == nil {
				t.Error("loaded a broken model")
			}
		})
	}
	workers.Wait()
	if len(r.cache.models) != 0 || len(r.models) != 0 {
		t.Fatal("failed load retained")
	}
}

func TestKeptModelsAreBounded(t *testing.T) {
	directory := t.TempDir()
	var r Registry
	use := func(name string) weak.Pointer[sharedModel] {
		handle := open(t, &r, filepath.Join(directory, name))
		act(t, &r, "keep", handle)
		shared := weak.Make(r.models[handle])
		act(t, &r, "close", handle)
		return shared
	}
	for _, name := range []string{"aa", "bb", "cc"} {
		writeModel(t, filepath.Join(directory, name), name, settledTime)
	}
	first, second := use("aa"), use("bb")
	if n := inUse(&r); n != 2 {
		t.Fatalf("%d models kept, want 2", n)
	}
	if use("aa") != first || use("bb") != second || use("aa") != first {
		t.Fatal("alternating between two kept models must not load again")
	}
	use("cc")
	if n := inUse(&r); n != 2 || first.Value() == nil || second.Value() != nil {
		t.Fatalf("%d models kept; the least recently used must go first", n)
	}
}
