package corpus

import (
	"fmt"
	"path/filepath"
)

// AuditOfficial independently checks both forms of official BanglaTLit holdouts
// against the saved training corpus, including copies imported through PT rows.
// It returns the number of distinct holdout keys and the number of training
// records that matched one; a nonzero overlap is also an error.
func AuditOfficial(prepared, raw string) (int, int, error) {
	heldout := map[string]bool{}
	acceptHeader := func([]string) error { return nil }
	for _, split := range []string{"validation", "test"} {
		err := readBanglaTLit(raw, split, acceptHeader, func(row []string) error {
			if len(row) != 3 {
				return fmt.Errorf("unexpected holdout schema")
			}
			for _, s := range row[1:] {
				if k := Key(s); k != "" {
					heldout[k] = true
				}
			}
			return nil
		})
		if err != nil {
			return 0, 0, err
		}
	}
	overlap := 0
	err := Read(filepath.Join(prepared, "train.jsonl"), func(r Record) error {
		if heldout[Key(r.Text)] {
			overlap++
		}
		return nil
	})
	if err != nil {
		return 0, 0, err
	}
	if overlap > 0 {
		return len(heldout), overlap, fmt.Errorf("official holdout leaked into training: %d records", overlap)
	}
	return len(heldout), 0, nil
}
