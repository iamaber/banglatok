// Command pgo_profile writes the CPU profile used for profile-guided
// optimization of the shared library. It loads each model through the native
// registry. It encodes single texts and profiles batch encoding, counting, and
// decoding on a JSONL corpus. For example:
//
//	go run -trimpath ./tools/pgo_profile -corpus data/processed/train.jsonl \
//	  -out cmd/bntok-shared/default.pgo src/banglatok/pretrained/*.json
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"runtime/pprof"

	"github.com/iamaber/banglatok/internal/native"
)

func main() {
	corpus := flag.String("corpus", "", "JSONL file with a text field")
	every := flag.Int("every", 1, "use every n-th record")
	output := flag.String("out", "default.pgo", "profile path")
	flag.Parse()
	if *corpus == "" || flag.NArg() == 0 || *every < 1 {
		flag.Usage()
		os.Exit(2)
	}
	texts, err := read(*corpus, *every)
	check(err)
	f, err := os.Create(*output)
	check(err)
	check(pprof.StartCPUProfile(f))
	var registry native.Registry
	for _, path := range flag.Args() {
		check(profileModel(&registry, path, texts))
	}
	pprof.StopCPUProfile()
	check(f.Close())
}

func profileModel(registry *native.Registry, path string, texts []string) (err error) {
	loaded, err := callRegistry(registry, map[string]any{"op": "load", "path": path})
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	defer func() {
		if _, cerr := callRegistry(registry, map[string]any{"op": "close", "handle": loaded.Handle}); cerr != nil && err == nil {
			err = fmt.Errorf("%s: close: %w", path, cerr)
		}
	}()
	out := make([]uint32, 1<<16)
	for _, text := range texts {
		n, err := registry.EncodeInto(loaded.Handle, text, out)
		if err != nil {
			return err
		}
		if n > len(out) {
			out = make([]uint32, n)
			n2, err := registry.EncodeInto(loaded.Handle, text, out)
			if err != nil {
				return err
			}
			if n2 > len(out) {
				return fmt.Errorf("%s: encoded length grew from %d to %d", path, n, n2)
			}
		}
	}
	for i := 0; i < len(texts); i += 64 {
		var batch []byte
		var lengths []uint32
		for _, text := range texts[i:min(i+64, len(texts))] {
			if len(text) > math.MaxInt32 {
				return fmt.Errorf("%s: text length %d exceeds MaxInt32", path, len(text))
			}
			batch = append(batch, text...)
			lengths = append(lengths, uint32(len(text)))
		}
		batchText := string(batch)
		encoded, err := registry.EncodeBatch(loaded.Handle, batchText, lengths, 0, native.Layout{})
		if err != nil {
			return err
		}
		ids := make([]uint32, encoded.Size())
		counts := make([]uint32, len(lengths))
		encoded.Write(ids, counts)

		decoded, err := registry.DecodeBatch(loaded.Handle, ids, counts, true, 0)
		if err != nil {
			return err
		}
		decoded.Write(make([]byte, decoded.Size()), make([]uint32, len(counts)))

		if err := registry.CountBatch(loaded.Handle, batchText, lengths, 0); err != nil {
			return err
		}
	}
	return nil
}

type registryResponse struct {
	Handle uint64 `json:"handle"`
	Error  string `json:"error"`
}

func callRegistry(registry *native.Registry, req map[string]any) (registryResponse, error) {
	var resp registryResponse
	payload, err := json.Marshal(req)
	if err != nil {
		return resp, err
	}
	if err := json.Unmarshal(registry.Call(payload), &resp); err != nil {
		return resp, err
	}
	if resp.Error != "" {
		return resp, fmt.Errorf("%s", resp.Error)
	}
	return resp, nil
}

func read(path string, every int) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var texts []string
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1<<16), 64<<20)
	for n := 0; scanner.Scan(); n++ {
		if n%every != 0 {
			continue
		}
		var record struct {
			Text string `json:"text"`
		}
		if err := json.Unmarshal(scanner.Bytes(), &record); err != nil {
			return nil, err
		}
		if len(record.Text) > math.MaxInt32 {
			return nil, fmt.Errorf("%s:%d: text length %d exceeds MaxInt32", path, n+1, len(record.Text))
		}
		texts = append(texts, record.Text)
	}
	return texts, scanner.Err()
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
