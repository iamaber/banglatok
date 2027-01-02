// Command bntok trains, compiles, and evaluates Bangla, Banglish, and English tokenizer models.
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/iamaber/banglatok/corpus"
)

var commands = []string{"audit", "fetch", "prepare", "train", "fuse", "compile", "evaluate"}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: bntok %s [flags]", strings.Join(commands, "|"))
	}
	f := flag.NewFlagSet(args[0], flag.ContinueOnError)
	switch args[0] {
	case "audit":
		dir := f.String("input", "data/processed", "prepared directory")
		raw := f.String("raw", "data/raw", "raw official held-out sources")
		if err := f.Parse(args[1:]); err != nil {
			return err
		}
		report, err := corpus.Audit(*dir)
		if err != nil {
			return err
		}
		n, overlap, err := corpus.AuditOfficial(*dir, *raw)
		if err != nil {
			return err
		}
		report["official_heldout_keys_checked"] = n
		report["official_heldout_train_overlap"] = overlap
		return writeJSON(os.Stdout, report)
	case "fetch":
		manifest := f.String("manifest", "data/sources.lock.json", "frozen download manifest")
		root := f.String("raw", "data/raw", "download directory")
		if err := f.Parse(args[1:]); err != nil {
			return err
		}
		return corpus.Fetch(*manifest, *root)
	case "prepare":
		manifest := f.String("manifest", "data/sources.lock.json", "frozen download manifest")
		raw := f.String("raw", "data/raw", "download directory")
		out := f.String("out", "data/processed", "split directory")
		if err := f.Parse(args[1:]); err != nil {
			return err
		}
		if err := corpus.VerifyManifest(*manifest, *raw); err != nil {
			return err
		}
		r, err := corpus.LoadSources(*raw)
		if err != nil {
			return err
		}
		s, err := corpus.Prepare(r, *out)
		if err != nil {
			return err
		}
		return writeJSON(os.Stdout, s)
	case "train":
		return train(f, args[1:])
	case "fuse":
		return fuse(f, args[1:])
	case "compile":
		return compileModels(f, args[1:])
	case "evaluate":
		return evaluate(f, args[1:])
	default:
		return fmt.Errorf("unknown command %q", args[0])
	}
}
