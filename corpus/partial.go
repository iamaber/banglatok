package corpus

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"time"
)

var errLocked = errors.New("locked by another process")

// openPartial opens name, or creates it with mode 0600, and locks it until the
// file is closed. It waits while another fetch holds the lock.
func openPartial(name string) (*os.File, error) {
	for waiting := false; ; {
		flag := os.O_RDWR
		info, err := os.Lstat(name)
		if errors.Is(err, fs.ErrNotExist) {
			flag |= os.O_CREATE | os.O_EXCL
		} else if err != nil {
			return nil, err
		} else if !info.Mode().IsRegular() {
			return nil, fmt.Errorf("%s is not a regular file", name)
		}
		f, err := openLocked(name, flag)
		if errors.Is(err, errLocked) {
			if !waiting {
				waiting = true
				fmt.Fprintln(os.Stderr, "wait for another fetch of", name)
			}
			time.Sleep(200 * time.Millisecond)
			continue
		}
		if err != nil {
			created := flag&os.O_CREATE != 0
			if created && errors.Is(err, fs.ErrExist) || !created && errors.Is(err, fs.ErrNotExist) {
				continue
			}
			return nil, err
		}
		// The previous holder may have published or removed the file before we
		// got the lock, and a symlink may have replaced it.
		opened, err := f.Stat()
		if err != nil {
			f.Close()
			return nil, err
		}
		if current, err := os.Lstat(name); err != nil || !os.SameFile(opened, current) {
			f.Close()
			continue
		}
		// Best effort: some filesystems have no modes to set.
		_ = f.Chmod(0o600)
		return f, nil
	}
}
