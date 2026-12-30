package corpus

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type Download struct {
	Path   string `json:"path"`
	URL    string `json:"url"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

// maxRetries bounds the reconnects per file. A later fetch continues from there.
const maxRetries = 10

var (
	// stallTimeout bounds the wait for headers and for each read of the body.
	stallTimeout = time.Minute
	retryPause   = time.Second

	errStalled  = errors.New("no data received before the stall timeout")
	errUnusable = errors.New("unusable download")
)

func VerifyManifest(manifest, root string) error {
	entries, err := readManifest(manifest)
	if err != nil {
		return err
	}
	for _, e := range entries {
		if !filepath.IsLocal(e.Path) {
			return fmt.Errorf("invalid manifest path")
		}
		if err := verify(filepath.Join(root, e.Path), e); err != nil {
			return err
		}
	}
	return nil
}

func Fetch(manifest, root string) error {
	entries, err := readManifest(manifest)
	if err != nil {
		return err
	}
	client := http.Client{}
	for _, entry := range entries {
		if !filepath.IsLocal(entry.Path) || !strings.HasPrefix(entry.URL, "https://") || entry.Bytes <= 0 {
			return fmt.Errorf("invalid manifest entry %q", entry.Path)
		}
		want, err := hex.DecodeString(entry.SHA256)
		if err != nil || len(want) != 32 {
			return fmt.Errorf("invalid SHA256")
		}
		path := filepath.Join(root, entry.Path)
		if err := verify(path, entry); err == nil {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			return err
		}
		fmt.Fprintln(os.Stderr, "fetch", entry.Path)
		if err := download(&client, path, entry); err != nil {
			return err
		}
	}
	return nil
}

func readManifest(path string) ([]Download, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var entries []Download
	if err := json.Unmarshal(b, &entries); err != nil {
		return nil, err
	}
	if len(entries) == 0 {
		return nil, fmt.Errorf("empty source manifest")
	}
	return entries, nil
}

func verify(path string, e Download) error {
	hash, n, err := fileDigest(path)
	if err != nil {
		return err
	}
	if n != e.Bytes || hash != e.SHA256 {
		return fmt.Errorf("checksum mismatch: %s", path)
	}
	return nil
}

// download keeps unfinished bytes in path+".part", so a dropped connection or a
// killed process continues where it stopped.
func download(client *http.Client, path string, e Download) error {
	f, err := openPartial(path + ".part")
	if err != nil {
		return err
	}
	defer f.Close()
	if verify(path, e) == nil { // another fetch finished it while we waited
		return os.Remove(f.Name())
	}
	for range 2 {
		var resumed bool
		resumed, err = receive(client, f, e)
		if !errors.Is(err, errUnusable) {
			break
		}
		if err := f.Truncate(0); err != nil {
			return err
		}
		if !resumed {
			break
		}
	}
	if err == nil {
		if err := os.Rename(f.Name(), path); err != nil {
			return err
		}
		return f.Close()
	}
	if info, statErr := f.Stat(); statErr == nil && info.Size() > 0 {
		return fmt.Errorf("download %s: %w (kept %d of %d bytes, run fetch again to continue)", e.Path, err, info.Size(), e.Bytes)
	}
	os.Remove(f.Name())
	return fmt.Errorf("download %s: %w", e.Path, err)
}

// receive continues f up to e.Bytes and checks its content. It reconnects only
// after a request that got further than all earlier ones. resumed reports whether
// f could mix bytes from several responses.
func receive(client *http.Client, f *os.File, e Download) (resumed bool, err error) {
	have, err := f.Seek(0, io.SeekEnd)
	if err != nil {
		return false, err
	}
	resumed = have > 0
	best := have
	for try := 0; have < e.Bytes; try++ {
		if try > 0 {
			resumed = true
			fmt.Fprintf(os.Stderr, "retry %s at %d of %d bytes: %v\n", e.Path, have, e.Bytes, err)
			if try > 1 {
				time.Sleep(retryPause)
			}
			client.CloseIdleConnections()
		}
		have, err = request(client, f, have, e)
		var disk *fs.PathError
		if err != nil && (have <= best || try == maxRetries || errors.As(err, &disk)) {
			return resumed, err
		}
		best = have
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return resumed, err
	}
	hash, n, err := digest(f)
	if err != nil {
		return resumed, err
	}
	if n != e.Bytes || hash != e.SHA256 {
		return resumed, fmt.Errorf("%w: checksum mismatch", errUnusable)
	}
	return resumed, nil
}

// request appends the bytes of e after the first have to f and returns the new size.
func request(client *http.Client, f *os.File, have int64, e Download) (int64, error) {
	ctx, cancel := context.WithCancelCause(context.Background())
	defer cancel(nil)
	stall := time.AfterFunc(stallTimeout, func() { cancel(errStalled) })
	defer stall.Stop()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, e.URL, nil)
	if err != nil {
		return have, err
	}
	if have > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
		req.Header.Set("Accept-Encoding", "identity")
	}
	resp, err := client.Do(req)
	if err != nil {
		if cause := context.Cause(ctx); cause != nil {
			err = cause
		}
		return have, err
	}
	defer resp.Body.Close()
	switch {
	case resp.StatusCode == http.StatusOK:
		if resp.ContentLength > 0 && resp.ContentLength != e.Bytes {
			return have, fmt.Errorf("%w: server has %d bytes, want %d", errUnusable, resp.ContentLength, e.Bytes)
		}
		if have > 0 { // the server ignored Range
			if err := f.Truncate(0); err != nil {
				return have, err
			}
			if _, err := f.Seek(0, io.SeekStart); err != nil {
				return have, err
			}
			have = 0
		}
	case have > 0 && resp.StatusCode == http.StatusPartialContent:
		if got := resp.Header.Get("Content-Range"); !continues(got, have, e.Bytes) {
			return have, fmt.Errorf("%w: Content-Range %q", errUnusable, got)
		}
	case have > 0 && resp.StatusCode == http.StatusRequestedRangeNotSatisfiable:
		return have, fmt.Errorf("%w: HTTP 416", errUnusable)
	default:
		return have, fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	n, err := io.Copy(f, io.LimitReader(stallReader{resp.Body, stall}, e.Bytes-have+1))
	have += n
	if cause := context.Cause(ctx); err != nil && cause != nil {
		err = cause
	}
	if err == nil && have < e.Bytes {
		err = io.ErrUnexpectedEOF
	}
	return have, err
}

// continues reports whether a Content-Range starts at from in a file of size bytes.
func continues(contentRange string, from, size int64) bool {
	rest, ok := strings.CutPrefix(contentRange, fmt.Sprintf("bytes %d-", from))
	_, total, found := strings.Cut(rest, "/")
	return ok && found && (total == "*" || total == fmt.Sprint(size))
}

// stallReader runs its timer only while a read waits for the network.
type stallReader struct {
	r     io.Reader
	timer *time.Timer
}

func (s stallReader) Read(p []byte) (int, error) {
	s.timer.Reset(stallTimeout)
	defer s.timer.Stop()
	return s.r.Read(p)
}
