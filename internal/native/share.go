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
	files       fileIDs
	loading     sync.Mutex
	model       *tokenizer.Tokenizer
	offsetsOnce sync.Once
	offsets     *offsetTable
}

func (m *sharedModel) offsetTable() *offsetTable {
	m.offsetsOnce.Do(func() { m.offsets = newOffsetTable(m.model) })
	return m.offsets
}

// fileIDs identifies the opened model and its compiled file, nil if there is none.
type fileIDs [2]os.FileInfo

func identify(files *tokenizer.Files) (ids fileIDs) {
	ids[0], _ = files.Model.Stat()
	if files.Compiled != nil {
		ids[1], _ = files.Compiled.Stat()
	}
	return ids
}

func (f fileIDs) same(g fileIDs) bool {
	for i, a := range f {
		b := g[i]
		if a == nil || b == nil {
			if a != b {
				return false
			}
		} else if a.Size() != b.Size() || !a.ModTime().Equal(b.ModTime()) ||
			changeTime(a) != changeTime(b) || !os.SameFile(a, b) {
			return false
		}
	}
	return true
}

// coarsestFileClock is FAT's. A second write within one tick would leave the time unchanged.
const coarsestFileClock = 2 * time.Second

// settled reports whether any later write must change a modification time.
func (f fileIDs) settled() bool {
	if f[0] == nil {
		return false
	}
	for _, info := range f {
		if info != nil && (!info.Mode().IsRegular() || time.Since(info.ModTime()) <= coarsestFileClock) {
			return false
		}
	}
	return true
}

// modelCache finds loaded models. It does not keep them: once the last handle closes, the next
// garbage collection frees the model. Its lock is never held while loading or encoding.
type modelCache struct {
	mu     sync.Mutex
	models []weak.Pointer[sharedModel]
}

func (c *modelCache) load(files *tokenizer.Files) (*sharedModel, error) {
	shared := &sharedModel{}
	if ids := identify(files); ids.settled() {
		shared = c.entry(ids)
	}
	shared.loading.Lock()
	defer shared.loading.Unlock()
	if shared.model == nil {
		model, err := files.Load()
		if err != nil {
			return nil, err
		}
		shared.model = model
	}
	return shared, nil
}

func (c *modelCache) entry(files fileIDs) *sharedModel {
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
