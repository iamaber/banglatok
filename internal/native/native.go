// Package native owns the JSON control and binary encoding interfaces used by Python.
// No Go pointers cross the C boundary; callers receive numeric model handles.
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
	Text      string `json:"text"`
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
	mu      sync.RWMutex
	next    uint64
	models  map[uint64]*tokenizer.Tokenizer
	offsets map[uint64]*offsetTable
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
	// response contains only JSON-safe primitive values.
	encoded, _ := json.Marshal(result)
	return encoded
}

func (r *Registry) call(req request) (response, error) {
	if req.Operation == "load" {
		model, err := tokenizer.Load(req.Path)
		if err != nil {
			return response{}, err
		}
		r.mu.Lock()
		defer r.mu.Unlock()
		if r.models == nil {
			r.models = map[uint64]*tokenizer.Tokenizer{}
		}
		r.next++
		r.models[r.next] = model
		return response{
			Handle:       r.next,
			Vocabulary:   model.VocabSize(),
			Algorithm:    model.Algorithm(),
			Version:      model.Version(),
			PreTokenizer: model.PreTokenizer(),
			Stage1Merges: model.Stage1Merges(),
		}, nil
	}
	if req.Operation == "normalize" {
		return response{Text: tokenizer.Normalize(req.Text)}, nil
	}
	if req.Operation == "close" {
		r.mu.Lock()
		delete(r.models, req.Handle)
		delete(r.offsets, req.Handle)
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

func (r *Registry) model(handle uint64) (*tokenizer.Tokenizer, error) {
	r.mu.RLock()
	model, ok := r.models[handle]
	r.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("unknown or closed tokenizer handle")
	}
	return model, nil
}

func (r *Registry) offsetTable(handle uint64) (*offsetTable, error) {
	r.mu.RLock()
	tbl := r.offsets[handle]
	model, ok := r.models[handle]
	r.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("unknown or closed tokenizer handle")
	}
	if tbl != nil {
		return tbl, nil
	}
	built := newOffsetTable(model)
	r.mu.Lock()
	if _, stillOpen := r.models[handle]; !stillOpen {
		r.mu.Unlock()
		return nil, fmt.Errorf("unknown or closed tokenizer handle")
	}
	if existing := r.offsets[handle]; existing != nil {
		r.mu.Unlock()
		return existing, nil
	}
	if r.offsets == nil {
		r.offsets = map[uint64]*offsetTable{}
	}
	r.offsets[handle] = built
	r.mu.Unlock()
	return built, nil
}
