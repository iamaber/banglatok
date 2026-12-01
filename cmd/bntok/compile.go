package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/iamaber/banglatok/tokenizer"
)

func compileModels(f *flag.FlagSet, args []string) error {
	if err := f.Parse(args); err != nil {
		return err
	}
	if f.NArg() == 0 {
		return fmt.Errorf("usage: bntok compile MODEL.json...")
	}
	for _, path := range f.Args() {
		if err := tokenizer.WriteCompiled(path); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		fmt.Fprintln(os.Stdout, tokenizer.CompiledPath(path))
	}
	return nil
}
