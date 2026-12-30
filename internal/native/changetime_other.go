//go:build !linux && !darwin

package native

import "os"

func changeTime(os.FileInfo) int64 { return 0 }
