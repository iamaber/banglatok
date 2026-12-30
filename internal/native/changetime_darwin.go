package native

import (
	"os"
	"syscall"
)

// changeTime catches a rewrite that restored the size and modification time.
func changeTime(info os.FileInfo) syscall.Timespec { return info.Sys().(*syscall.Stat_t).Ctimespec }
