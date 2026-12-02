// Package atomicfile replaces files so readers never observe a partial write.
package atomicfile

import (
	"errors"
	"io/fs"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"syscall"
)

// Write replaces path with data through a temporary file in the same
// directory. If path is a symlink, its target is replaced so the link remains
// intact. An existing file keeps its permissions and security descriptor; a new
// one gets perm filtered by the umask, as os.WriteFile would.
func Write(path string, data []byte, perm fs.FileMode) error {
	target, err := resolveTarget(path)
	if err != nil {
		return err
	}
	existing, statErr := os.Stat(target)
	f, err := createForTarget(target, perm)
	if err != nil {
		return err
	}
	tmp := f.Name()
	ok := false
	defer func() {
		if !ok {
			os.Remove(tmp)
		}
	}()
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if statErr == nil {
		if err := f.Chmod(existing.Mode().Perm()); err != nil {
			f.Close()
			return err
		}
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, target); err != nil {
		return err
	}
	ok = true
	return nil
}

func resolveTarget(path string) (string, error) {
	cur := path
	for range 40 {
		info, err := os.Lstat(cur)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				return cur, nil
			}
			return "", err
		}
		if info.Mode()&fs.ModeSymlink == 0 {
			return cur, nil
		}
		next, err := os.Readlink(cur)
		if err != nil {
			return "", err
		}
		if !filepath.IsAbs(next) {
			next = filepath.Join(filepath.Dir(cur), next)
		}
		cur = next
	}
	return "", &os.PathError{Op: "lstat", Path: path, Err: syscall.ELOOP}
}

// create opens a new temporary file with perm; unlike os.CreateTemp, whose
// mode is always 0600, the umask decides the final permissions.
func create(dir string, perm fs.FileMode) (*os.File, error) {
	for {
		name := filepath.Join(dir, ".bntok-tmp-"+strconv.FormatUint(rand.Uint64(), 36))
		f, err := os.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, perm)
		if !errors.Is(err, fs.ErrExist) {
			return f, err
		}
	}
}
