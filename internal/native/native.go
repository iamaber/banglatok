package native

import (
	"encoding/json"
	"fmt"
	"sync"

	"github.com/iamaber/banglatok/tokenizer"
)

type request struct {
	Operation string `json:"op"`
	Handle    uint64 `json:"handle"`
	Path      string `json:"path"`
	IDs       []int  `json:"ids"`
}

type response struct {
	Handle       uint64            `json:"handle,omitempty"`
	Vocabulary   int               `json:"vocabulary,omitempty"`
	Algorithm    string            `json:"algorithm,omitempty"`
	Version      int               `json:"version,omitempty"`
	PreTokenizer string            `json:"pre_tokenizer,omitempty"`
	Stage1Merges int               `json:"stage1_merges,omitempty"`
	Pieces       []string          `json:"pieces,omitempty"`
	SpaceFusion  []int             `json:"space_fusion,omitempty"`
	Merges       []tokenizer.Merge `json:"merges,omitempty"`
	Text         string            `json:"text"`
	Error        string            `json:"error,omitempty"`
}

// Registry owns models until Python closes or finalizes their handles.
type Registry struct {
	mu     sync.RWMutex
	next   uint64
	models map[uint64]*sharedModel
	cache  modelCache
}

func (r *Registry) Call(data []byte) []byte {
	var req request
	var result response
	if err := json.Unmarshal(data, &req); err != nil {
		result.Error = err.Error()
	} else {
		var err error
		result, err = r.call(req)
		if err != nil {
			result.Error = err.Error()
		}
	}
	encoded, _ := json.Marshal(result)
	return encoded
}

func (r *Registry) call(req request) (response, error) {
	if req.Operation == "load" {
		files, err := tokenizer.Open(req.Path)
		if err != nil {
			return response{}, err
		}
		defer files.Close()
		shared, err := r.cache.load(files)
		if err != nil {
			return response{}, err
		}
		r.mu.Lock()
		defer r.mu.Unlock()
		if r.models == nil {
			r.models = map[uint64]*sharedModel{}
		}
		r.next++
		r.models[r.next] = shared
		model := shared.model
		return response{
			Handle:       r.next,
			Vocabulary:   model.VocabSize(),
			Algorithm:    model.Algorithm(),
			Version:      model.Version(),
			PreTokenizer: model.PreTokenizer(),
			Stage1Merges: model.Stage1Merges(),
		}, nil
	}
	if req.Operation == "close" {
		r.mu.Lock()
		delete(r.models, req.Handle)
		r.mu.Unlock()
		return response{}, nil
	}
	model, err := r.model(req.Handle)
	if err != nil {
		return response{}, err
	}
	switch req.Operation {
	case "decode":
		text, err := model.Decode(req.IDs)
		return response{Text: text}, err
	case "pieces":
		pieces, fusion := model.Vocabulary()
		return response{Pieces: pieces, SpaceFusion: fusion}, nil
	case "merges":
		return response{Merges: model.Merges()}, nil
	default:
		return response{}, fmt.Errorf("unknown operation %q", req.Operation)
	}
}

func (r *Registry) shared(handle uint64) (*sharedModel, error) {
	r.mu.RLock()
	shared, ok := r.models[handle]
	r.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("unknown or closed tokenizer handle")
	}
	return shared, nil
}

func (r *Registry) model(handle uint64) (*tokenizer.Tokenizer, error) {
	shared, err := r.shared(handle)
	if err != nil {
		return nil, err
	}
	return shared.model, nil
}
