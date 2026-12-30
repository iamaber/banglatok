package native

import (
	"os"
	"slices"
	"sync"
	"time"
	"weak"

	"github.com/iamaber/banglatok/tokenizer"
)

// sharedModel is one immutable model, used by every handle loaded from the same unchanged files.
type sharedModel struct {
	files       modelFiles // zero if the model is private to one handle
	loadOnce    sync.Once
	model       *tokenizer.Tokenizer
	offsetsOnce sync.Once
	offsets     *offsetTable
}

func (m *sharedModel) offsetTable() *offsetTable {
	m.offsetsOnce.Do(func() { m.offsets = newOffsetTable(m.model) })
	return m.offsets
}

// modelFiles identifies what a path loads: the model, then its compiled file. Comparing the files
// rather than the path keeps symlinks, relative paths and a changed working directory correct.
type modelFiles [2]os.FileInfo

func statModel(path string) (files modelFiles) {
	files[0], _ = os.Stat(path)
	if compiled := tokenizer.CompiledPath(path); compiled != path {
		files[1], _ = os.Stat(compiled)
	}
	return files
}

func (f modelFiles) same(g modelFiles) bool {
	for i, a := range f {
		b := g[i]
		if a == nil || b == nil {
			if a != b {
				return false
			}
		} else if a.Size() != b.Size() || !a.ModTime().Equal(b.ModTime()) || !os.SameFile(a, b) {
			return false
		}
	}
	return true
}

// coarsestFileClock is FAT's. A second write within one tick would leave the time unchanged.
const coarsestFileClock = 2 * time.Second

// settled reports whether any later write must change a modification time.
func (f modelFiles) settled() bool {
	if f[0] == nil || !f[0].Mode().IsRegular() {
		return false
	}
	for _, info := range f {
		if info != nil && time.Since(info.ModTime()) <= coarsestFileClock {
			return false
		}
	}
	return true
}

// modelCache finds models that are still in use. Its lock is never held while loading or encoding.
type modelCache struct {
	mu     sync.Mutex
	models []weak.Pointer[sharedModel]
	kept   [2]*sharedModel // most recently used first
}

func (c *modelCache) load(path string) (*sharedModel, error) {
	files := statModel(path)
	if !files.settled() {
		return loadPrivate(path)
	}
	shared := c.entry(files)
	var model *tokenizer.Tokenizer
	var err error
	shared.loadOnce.Do(func() {
		model, err = tokenizer.Load(path)
		if err == nil && files.same(statModel(path)) {
			shared.model = model
		}
	})
	if shared.model != nil {
		return shared, nil
	}
	c.forget(shared)
	if model == nil && err == nil { // this call only waited for one that failed
		return loadPrivate(path)
	}
	return &sharedModel{model: model}, err
}

func loadPrivate(path string) (*sharedModel, error) {
	model, err := tokenizer.Load(path)
	return &sharedModel{model: model}, err
}

func (c *modelCache) entry(files modelFiles) *sharedModel {
	c.mu.Lock()
	defer c.mu.Unlock()
	var found *sharedModel
	c.models = slices.DeleteFunc(c.models, func(p weak.Pointer[sharedModel]) bool {
		m := p.Value()
		if m != nil && m.files.same(files) {
			found = m
		}
		return m == nil
	})
	if found == nil {
		found = &sharedModel{files: files}
		c.models = append(c.models, weak.Make(found))
	}
	return found
}

func (c *modelCache) forget(shared *sharedModel) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.models = slices.DeleteFunc(c.models, func(p weak.Pointer[sharedModel]) bool {
		return p.Value() == shared
	})
}

// keep holds on to a model after its last handle closes, until two others have been kept.
func (c *modelCache) keep(shared *sharedModel) {
	if shared.files[0] == nil {
		return // no later load can find it
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.kept[0] != shared {
		c.kept[0], c.kept[1] = shared, c.kept[0]
	}
}
