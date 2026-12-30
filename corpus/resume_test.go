package corpus

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const remoteSize = 1 << 20

type remote struct {
	data     []byte
	requests atomic.Int32
	sent     atomic.Int64
	manifest string
	dir      string
	path     string
}

// newRemote serves one manifest entry over TLS. handle answers request n, from 1.
func newRemote(t *testing.T, http2 bool, handle func(r *remote, w http.ResponseWriter, req *http.Request, n int32)) *remote {
	t.Helper()
	r := &remote{data: make([]byte, remoteSize), dir: t.TempDir()}
	rng := rand.NewChaCha8([32]byte{1})
	rng.Read(r.data)
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		handle(r, w, req, r.requests.Add(1))
	}))
	server.EnableHTTP2 = http2
	server.StartTLS()
	transport, stall, pause := http.DefaultTransport, stallTimeout, retryPause
	http.DefaultTransport, retryPause = server.Client().Transport, time.Millisecond
	t.Cleanup(func() {
		http.DefaultTransport, stallTimeout, retryPause = transport, stall, pause
		server.Close()
	})
	sum := sha256.Sum256(r.data)
	entry := Download{Path: "a/f.bin", URL: server.URL + "/f.bin", SHA256: hex.EncodeToString(sum[:]), Bytes: remoteSize}
	r.manifest = writeDownloadManifest(t, r.dir, entry)
	r.path = filepath.Join(r.dir, "a", "f.bin")
	return r
}

// serve honours Range and drops the connection after limit body bytes.
func (r *remote) serve(w http.ResponseWriter, req *http.Request, limit int) {
	http.ServeContent(&droppingWriter{w, r, limit}, req, "f.bin", time.Time{}, bytes.NewReader(r.data))
}

type droppingWriter struct {
	http.ResponseWriter
	remote *remote
	left   int
}

func (w *droppingWriter) Write(p []byte) (int, error) {
	n, err := w.ResponseWriter.Write(p[:min(len(p), w.left)])
	w.remote.sent.Add(int64(n))
	w.left -= n
	if err == nil && n < len(p) {
		w.ResponseWriter.(http.Flusher).Flush()
		panic(http.ErrAbortHandler)
	}
	return n, err
}

func (r *remote) writePartial(t *testing.T, data []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(r.path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(r.path+".part", data, 0o600); err != nil {
		t.Fatal(err)
	}
}

func (r *remote) checkPublished(t *testing.T) {
	t.Helper()
	if err := VerifyManifest(r.manifest, r.dir); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(r.path)
	if err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS != "windows" && info.Mode().Perm() != 0o600 {
		t.Fatalf("mode = %v, want 0600", info.Mode())
	}
	r.checkNoPartial(t)
}

func (r *remote) checkNoPartial(t *testing.T) {
	t.Helper()
	if _, err := os.Lstat(r.path + ".part"); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("partial file left behind: %v", err)
	}
}

func TestFetchReconnectsAfterDrops(t *testing.T) {
	for _, http2 := range []bool{false, true} {
		for _, tc := range []struct {
			name  string
			limit int
			drops int32
		}{
			{"at 10%", remoteSize / 10, 1},
			{"at 50%", remoteSize / 2, 1},
			{"at 90%", remoteSize * 9 / 10, 1},
			{"every 30%", remoteSize * 3 / 10, maxRetries},
		} {
			t.Run(fmt.Sprintf("http2=%v/%s", http2, tc.name), func(t *testing.T) {
				r := newRemote(t, http2, func(r *remote, w http.ResponseWriter, req *http.Request, n int32) {
					if n > tc.drops {
						r.serve(w, req, remoteSize)
					} else {
						r.serve(w, req, tc.limit)
					}
				})
				if err := Fetch(r.manifest, r.dir); err != nil {
					t.Fatal(err)
				}
				r.checkPublished(t)
				if sent := r.sent.Load(); sent > remoteSize*11/10 {
					t.Fatalf("server sent %d bytes for a %d byte file", sent, remoteSize)
				}
			})
		}
	}
}

func TestFetchContinuesOnNextRun(t *testing.T) {
	r := newRemote(t, false, func(r *remote, w http.ResponseWriter, req *http.Request, n int32) {
		switch n {
		case 1:
			r.serve(w, req, remoteSize*9/10)
		case 2:
			r.serve(w, req, 0)
		default:
			r.serve(w, req, remoteSize)
		}
	})
	if err := Fetch(r.manifest, r.dir); err == nil {
		t.Fatal("fetch succeeded on a dead connection")
	}
	if err := VerifyManifest(r.manifest, r.dir); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("partial download passed as corpus input: %v", err)
	}
	before := r.sent.Load()
	if err := Fetch(r.manifest, r.dir); err != nil {
		t.Fatal(err)
	}
	r.checkPublished(t)
	if again := r.sent.Load() - before; again > remoteSize/5 {
		t.Fatalf("second run downloaded %d of %d bytes", again, remoteSize)
	}
}

func TestFetchRetriesFirstDropImmediately(t *testing.T) {
	var times [3]time.Time
	r := newRemote(t, false, func(r *remote, w http.ResponseWriter, req *http.Request, n int32) {
		if int(n) <= len(times) {
			times[n-1] = time.Now()
		}
		if n < 3 {
			r.serve(w, req, remoteSize/3)
			return
		}
		r.serve(w, req, remoteSize)
	})
	retryPause = 400 * time.Millisecond
	if err := Fetch(r.manifest, r.dir); err != nil {
		t.Fatal(err)
	}
	r.checkPublished(t)
	if n := r.requests.Load(); n != 3 {
		t.Fatalf("%d requests, want 3", n)
	}
	if first := times[1].Sub(times[0]); first >= 250*time.Millisecond {
		t.Fatalf("first retry waited %v, want immediate retry", first)
	}
	if second := times[2].Sub(times[1]); second < 350*time.Millisecond {
		t.Fatalf("second retry waited %v, want at least ~%v", second, retryPause)
	}
}

func TestFetchBoundsReconnects(t *testing.T) {
	r := newRemote(t, false, func(r *remote, w http.ResponseWriter, req *http.Request, _ int32) {
		r.serve(w, req, 100)
	})
	if err := Fetch(r.manifest, r.dir); err == nil {
		t.Fatal("fetch succeeded")
	}
	if n := r.requests.Load(); n != maxRetries+1 {
		t.Fatalf("%d requests, want %d", n, maxRetries+1)
	}
}

func TestFetchRecoversFromUnusableResume(t *testing.T) {
	const half = remoteSize / 2
	honest := func(r *remote, w http.ResponseWriter, req *http.Request) { r.serve(w, req, remoteSize) }
	badRange := func(contentRange string) func(*remote, http.ResponseWriter, *http.Request) {
		return func(r *remote, w http.ResponseWriter, _ *http.Request) {
			if contentRange != "" {
				w.Header().Set("Content-Range", contentRange)
			}
			w.WriteHeader(http.StatusPartialContent)
			w.Write(r.data[half:])
		}
	}
	good := func(data []byte) []byte { return data[:half] }
	corrupt := func(data []byte) []byte { return make([]byte, half) }
	for _, tc := range []struct {
		name     string
		partial  func([]byte) []byte
		resume   func(*remote, http.ResponseWriter, *http.Request)
		requests int32
	}{
		{"range ignored", good, func(r *remote, w http.ResponseWriter, req *http.Request) {
			req.Header.Del("Range")
			r.serve(w, req, remoteSize)
		}, 1},
		{"no Content-Range", good, badRange(""), 2},
		{"wrong start", good, badRange(fmt.Sprintf("bytes 0-%d/%d", half-1, remoteSize)), 2},
		{"wrong total", good, badRange(fmt.Sprintf("bytes %d-%d/%d", half, remoteSize, remoteSize+1)), 2},
		{"416", good, func(_ *remote, w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
		}, 2},
		{"corrupt partial", corrupt, honest, 2},
		{"corrupt partial of full size", func(data []byte) []byte { return make([]byte, len(data)) }, honest, 1},
		{"oversized partial", func(data []byte) []byte { return append(bytes.Clone(data), 1) }, honest, 1},
		{"complete partial", func(data []byte) []byte { return data }, honest, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newRemote(t, false, func(r *remote, w http.ResponseWriter, req *http.Request, _ int32) {
				if req.Header.Get("Range") != "" {
					tc.resume(r, w, req)
				} else {
					r.serve(w, req, remoteSize)
				}
			})
			r.writePartial(t, tc.partial(r.data))
			if err := Fetch(r.manifest, r.dir); err != nil {
				t.Fatal(err)
			}
			r.checkPublished(t)
			if n := r.requests.Load(); n != tc.requests {
				t.Fatalf("%d requests, want %d", n, tc.requests)
			}
		})
	}
}

func TestFetchRejectsChangedRemote(t *testing.T) {
	for _, tc := range []struct {
		name     string
		partial  bool
		change   func([]byte) []byte
		want     string
		requests int32
	}{
		{"content", false, func(d []byte) []byte { d[len(d)-1]++; return d }, "checksum mismatch", 1},
		{"content after partial", true, func(d []byte) []byte { d[len(d)-1]++; return d }, "checksum mismatch", 2},
		{"longer", false, func(d []byte) []byte { return append(d, 1) }, "server has", 1},
		{"shorter than partial", true, func(d []byte) []byte { return d[:10] }, "server has", 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newRemote(t, false, func(r *remote, w http.ResponseWriter, req *http.Request, _ int32) {
				r.serve(w, req, 2*remoteSize)
			})
			if tc.partial {
				r.writePartial(t, r.data[:remoteSize/2])
			}
			r.data = tc.change(r.data)
			if err := Fetch(r.manifest, r.dir); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want %q", err, tc.want)
			}
			if n := r.requests.Load(); n != tc.requests {
				t.Fatalf("%d requests, want %d", n, tc.requests)
			}
			if _, err := os.Stat(r.path); !errors.Is(err, fs.ErrNotExist) {
				t.Fatalf("published a changed file: %v", err)
			}
			r.checkNoPartial(t)
		})
	}
}

func TestFetchFailsAtOnceOnHTTPError(t *testing.T) {
	r := newRemote(t, false, func(_ *remote, w http.ResponseWriter, _ *http.Request, _ int32) {
		w.WriteHeader(http.StatusNotFound)
	})
	if err := Fetch(r.manifest, r.dir); err == nil || err.Error() != "download a/f.bin: HTTP 404" {
		t.Fatalf("err = %v", err)
	}
	r.checkNoPartial(t)
	r.writePartial(t, r.data[:10])
	if err := Fetch(r.manifest, r.dir); err == nil || !strings.Contains(err.Error(), "HTTP 404") {
		t.Fatalf("err = %v", err)
	}
	if n := r.requests.Load(); n != 2 {
		t.Fatalf("%d requests, want one per fetch", n)
	}
	if got, err := os.ReadFile(r.path + ".part"); err != nil || !bytes.Equal(got, r.data[:10]) {
		t.Fatalf("partial file lost: %d bytes, %v", len(got), err)
	}
}

func TestFetchStopsOnlyStalledDownloads(t *testing.T) {
	for _, headers := range []bool{false, true} {
		r := newRemote(t, false, func(r *remote, w http.ResponseWriter, req *http.Request, _ int32) {
			if headers {
				w.WriteHeader(http.StatusOK)
				w.(http.Flusher).Flush()
			}
			<-req.Context().Done()
		})
		stallTimeout = 50 * time.Millisecond
		if err := Fetch(r.manifest, r.dir); !errors.Is(err, errStalled) {
			t.Fatalf("headers sent = %v: err = %v, want a stall", headers, err)
		}
	}
	r := newRemote(t, false, func(r *remote, w http.ResponseWriter, _ *http.Request, _ int32) {
		for chunk := range slices.Chunk(r.data, remoteSize/20) {
			w.Write(chunk)
			w.(http.Flusher).Flush()
			time.Sleep(20 * time.Millisecond)
		}
	})
	stallTimeout = 200 * time.Millisecond
	if err := Fetch(r.manifest, r.dir); err != nil {
		t.Fatalf("slow but steady download failed: %v", err)
	}
	r.checkPublished(t)
	if n := r.requests.Load(); n != 1 {
		t.Fatalf("%d requests, want 1", n)
	}
}

func TestFetchReconnectsAfterStall(t *testing.T) {
	for _, http2 := range []bool{false, true} {
		r := newRemote(t, http2, func(r *remote, w http.ResponseWriter, req *http.Request, n int32) {
			if n > 1 {
				r.serve(w, req, remoteSize)
				return
			}
			w.Write(r.data[:remoteSize/2])
			w.(http.Flusher).Flush()
			<-req.Context().Done()
		})
		stallTimeout = 100 * time.Millisecond
		if err := Fetch(r.manifest, r.dir); err != nil {
			t.Fatal(err)
		}
		r.checkPublished(t)
		if sent := r.sent.Load(); sent != remoteSize/2 {
			t.Fatalf("reconnect sent %d bytes, want %d", sent, remoteSize/2)
		}
	}
}

func TestConcurrentFetchesShareOneDownload(t *testing.T) {
	started, release := make(chan struct{}), make(chan struct{})
	r := newRemote(t, false, func(r *remote, w http.ResponseWriter, req *http.Request, n int32) {
		if n == 1 {
			close(started)
			<-release
		}
		r.serve(w, req, remoteSize)
	})
	var group sync.WaitGroup
	errs := make([]error, 3)
	for i := range errs {
		group.Go(func() { errs[i] = Fetch(r.manifest, r.dir) })
		if i == 0 {
			<-started
		}
	}
	time.Sleep(50 * time.Millisecond)
	close(release)
	group.Wait()
	if err := errors.Join(errs...); err != nil {
		t.Fatal(err)
	}
	r.checkPublished(t)
	if n := r.requests.Load(); n != 1 {
		t.Fatalf("%d requests, want 1", n)
	}
}

func TestFetchDoesNotFollowPartialSymlink(t *testing.T) {
	r := newRemote(t, false, func(r *remote, w http.ResponseWriter, req *http.Request, _ int32) {
		r.serve(w, req, remoteSize)
	})
	if err := os.Mkdir(filepath.Dir(r.path), 0o755); err != nil {
		t.Fatal(err)
	}
	victim := filepath.Join(r.dir, "victim")
	if err := os.WriteFile(victim, []byte("keep"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(victim, r.path+".part"); err != nil {
		t.Skip(err)
	}
	if err := Fetch(r.manifest, r.dir); err == nil {
		t.Fatal("fetch accepted a symlink as its partial file")
	}
	if got, err := os.ReadFile(victim); err != nil || string(got) != "keep" {
		t.Fatalf("symlink target changed: %q, %v", got, err)
	}
}
