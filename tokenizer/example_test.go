package tokenizer_test

import (
	"fmt"
	"path/filepath"

	"github.com/iamaber/banglatok/tokenizer"
)

func ExampleNormalize() {
	fmt.Println(tokenizer.Normalize("  আমি\tবাংলা \n বলি  "))
	// Output:
	// আমি বাংলা বলি
}

func Example() {
	path := filepath.Join("..", "src", "banglatok", "data", "demo-unigram.json")
	tok, err := tokenizer.Load(path)
	if err != nil {
		panic(err)
	}
	ids := tok.Encode("আমি বাংলা ভালো আছি")
	text, err := tok.Decode(ids)
	if err != nil {
		panic(err)
	}
	fmt.Println(len(ids) > 0, text)
	// Output:
	// true আমি বাংলা ভালো আছি
}
