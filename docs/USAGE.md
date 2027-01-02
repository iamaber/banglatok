# How to tokenize Bangla and Banglish in Python: banglatok user guide

banglatok is a lossless subword tokenizer for Bangla, English and Banglish, the romanized form of Bengali.

- [Install](#install)
- [Quick start](#quick-start)
- [Choosing a model](#choosing-a-model)
- [Encoding and decoding](#encoding-and-decoding)
- [Tokens and the vocabulary](#tokens-and-the-vocabulary)
- [Inputs for a model](#inputs-for-a-model)
- [Hugging Face](#hugging-face)
- [Command line](#command-line)
- [Threads and processes](#threads-and-processes)
- [Your own models](#your-own-models)
- [Guides](#guides)
  - [Count tokens and stay within a budget](#count-tokens-and-stay-within-a-budget)
  - [Tokenize a dataset with Hugging Face Datasets](#tokenize-a-dataset-with-hugging-face-datasets)
  - [Feed a PyTorch DataLoader](#feed-a-pytorch-dataloader)
  - [Train a small language model from scratch](#train-a-small-language-model-from-scratch)
- [Troubleshooting](#troubleshooting)
- [API reference](#api-reference)

## Install

Use [uv](https://docs.astral.sh/uv/) or pip to install banglatok. `uv add` records the dependency in `pyproject.toml` and the resolved versions in `uv.lock`. `uv pip install` installs the package into an environment without changing either file.

```sh
uv add banglatok                     # add to a uv project (pyproject.toml + uv.lock)
uv pip install banglatok             # install into the active virtual environment
uvx banglatok "আমি বাংলা বলি"          # run the command once without installing
```

To install with pip:

```sh
pip install banglatok
```

banglatok has no Python runtime dependencies. Prebuilt wheels support CPython 3.10 through 3.15 on these platforms:

| Platform | Requirement |
|---|---|
| Linux x86_64 and aarch64 | glibc 2.28 or newer |
| macOS x86_64 and arm64 | macOS 12 or newer |
| Windows x86_64 | Windows 10 or newer |

On platforms without wheels, such as Alpine Linux and Windows on ARM, the installer builds from source. These builds are not tested. You need Go 1.25 or newer and a C compiler. On Windows, use MinGW-w64 GCC. To install the development version from GitHub:

```sh
uv pip install git+https://github.com/iamaber/banglatok
```

Check the installation:

```sh
banglatok --version
```

## Quick start

```python
from banglatok import Tokenizer

tok = Tokenizer.from_pretrained()
ids = tok.encode("আমি বাংলায় গান গাই।")       # [4587, 13835, 6546, 15019, 1102]
tok.decode(ids)                              # 'আমি বাংলায় গান গাই।'
tok.tokenize("আমি বাংলায় গান গাই।")           # [' আমি', ' বাংলায়', ' গান', ' গাই', '।']
```

Load a tokenizer once and reuse it. For bundled models, banglatok reads the precompiled `.bntok` file without parsing JSON. Use `with Tokenizer.from_pretrained() as tok:` to release the native model when the block ends. Otherwise, banglatok releases it when Python collects the tokenizer.

## Choosing a model

The package includes two models that load offline. The package, import and command are all named `banglatok`. The `bn-bpe-*` names select models, not packages. Both models are also available on Hugging Face.

| Name | Vocabulary | Use it when |
|---|---:|---|
| `bn-bpe-58k` (default) | 57,925 | You want the shortest sequences |
| `bn-bpe-28k` | 27,760 | You want half the vocabulary, for smaller embedding tables |

```python
from banglatok import Tokenizer, available_models

available_models()  # ['bn-bpe-28k', 'bn-bpe-58k']
small = Tokenizer.from_pretrained("bn-bpe-28k")
```

Both models add dialect speech transcripts, a private internal dataset and synthetic
Banglish to their base corpus. `bn-bpe-28k` also adds Global Voices Bengali and
Storybooks Bangladesh text. Download its standard Hugging Face
tokenizer files from
[`iamaber/banglatok-bn-bpe-28k`](https://huggingface.co/iamaber/banglatok-bn-bpe-28k).
[MODELS.md](https://github.com/iamaber/banglatok/blob/main/docs/MODELS.md) has
the build steps, checksums, full measurements and limitations.

## Encoding and decoding

```python
tok.encode("ami bangla boli")                # one text -> list of IDs
tok.encode_batch(["আমি ভালো আছি", "kemon acho?"])   # many texts in one native call, same order
tok.decode([4536, 6705, 11077])              # 'ami bangla boli'
tok.decode_batch([[4536], [4587]])           # ['ami', 'আমি']
tok.count_tokens("ami bangla boli")          # 3, without building the list
```

### Normalization

Before tokenizing, banglatok applies NFC normalization, replaces each run of whitespace with one space and removes leading and trailing whitespace. It preserves case, Bengali marks, the zero-width joiner and non-joiner, digits, punctuation and emoji. `decode(encode(text))` returns `normalize(text)`:

```python
from banglatok import normalize

normalize("  আমি\tবাংলা \n বলি  ")             # 'আমি বাংলা বলি'
```

Line breaks and repeated spaces are therefore not recoverable.

### Unknown characters

A character that is not in the vocabulary is encoded as its UTF-8 bytes, so every input round-trips. Literal text such as `<unk>`, `<s>` or `▁` is ordinary text, never a control token.

### Control tokens

`encode` never adds control tokens. IDs 0 through 3 are `<pad>`, `<unk>`, `<s>` and `</s>`. The corresponding constants are `PAD_ID`, `UNK_ID`, `BOS_ID` and `EOS_ID`. `decode` raises `ValueError` for these IDs unless you pass `skip_special_tokens=True`:

```python
from banglatok import BOS_ID, EOS_ID

tok.decode([BOS_ID, 4536, EOS_ID], skip_special_tokens=True)   # 'ami'
```

### Decoding

`decode` and `decode_batch` pass token IDs to the native library without converting them to JSON. `decode_batch` takes `num_threads` and processes large batches in parallel. For one sequence, pass a list, an `array("I")`, a one-dimensional NumPy integer array (or a sequence of NumPy integer scalars), or a one-dimensional PyTorch integer tensor (including unsigned integer dtypes). For a batch, pass a sequence of those rows, a two-dimensional NumPy integer array, or a two-dimensional PyTorch integer tensor (including unsigned integer dtypes).

For token-by-token streaming generation, use `decode_stream` (or `DecodeStream(tok, skip_special_tokens=...)`) instead of calling `decode` on the growing prefix. It decodes in O(1) time per token, buffers incomplete multi-byte UTF-8 byte-fallback tokens, and matches `decode()` text output. Invalid-ID and invalid-UTF-8 errors are raised on the failing `step()` or `flush()` call rather than on a full sequence, and a stream created before `tok.close()` continues decoding from its cached vocabulary (whereas `decode()` raises `RuntimeError` after `close()`):

> **Note:** `decode_stream` / `DecodeStream` was added in `v0.8.0`.

```python
stream = tok.decode_stream(skip_special_tokens=True)
chunks = [stream.step(token_id) for token_id in ids]
stream.flush()   # raises ValueError if truncated UTF-8 bytes remain
stream.reset()   # reuse the cached vocabulary for another sequence
```

## Tokens and the vocabulary

```python
tok.tokenize("meetingটা ১০টায় 🙂")    # [' meeting', 'টা', ' ১০', 'টায়', ' 🙂']
tok.id_to_token(4536)                # ' ami'
tok.token_to_id(" বাংলা")             # 4694
tok.vocab_size                       # 57925
vocab = tok.get_vocab()              # {token: id} for every ID
```

How token strings look:

- A token that starts with a space, such as `" বাংলা"`, represents a word-initial piece. Version 3 models attach a leading space to each word, and `decode` removes the initial space from the result.
- `" "` alone is the space character.
- `"<0xF0>"` is a raw byte, used for characters outside the vocabulary.
- `"".join(tok.tokenize(text)).removeprefix(" ") == normalize(text)` whenever no byte tokens are involved.

## Inputs for a model

Calling the tokenizer returns `input_ids` and `attention_mask`. By default, the tokenizer adds `<s>` before and `</s>` after each sequence. For example:

```python
batch = tok(["আমি ভালো আছি", "hi"], max_length=128, padding=True)
batch["input_ids"]          # [[2, 4587, 4924, 10024, 3], [2, 4800, 3, 0, 0]]
batch["attention_mask"]     # [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
```

| Argument | Effect |
|---|---|
| `text_pair=None` | Optional second text or sequence of texts, formatted as `<s> A </s> </s> B </s>` |
| `add_special_tokens=True` | Wrap in `<s>` … `</s>` |
| `max_length=None` | Truncate to this many IDs, keeping all control tokens (longest-first for pairs) |
| `padding=False` | `True` or `"longest"` pads to the longest sequence; `"max_length"` pads to `max_length` |
| `padding_side="right"` | Pad on `"right"` (default) or `"left"` (for decoder-only batched generation) |
| `num_threads=None` | Native worker limit, as for `encode_batch` (see [Threads and processes](#threads-and-processes)) |
| `return_tensors=None` | `"np"` returns `int64` NumPy arrays and `"pt"` returns `int64` PyTorch tensors instead of lists |
| `return_offsets_mapping=False` | Include `"offset_mapping"` with `(start, end)` character spans in normalized text |

The tokenizer returns flat lists for one string and nested lists for a batch. For arrays, install NumPy and pass `return_tensors="np"`. For tensors, install PyTorch and pass `return_tensors="pt"`. Enable padding if sequences have different lengths. For example:

```python
batch = tok(texts, max_length=128, padding=True, return_tensors="pt")
batch["input_ids"].shape    # torch.Size([len(texts), longest sequence])
```

Offsets index the normalized text. For example, `"আমি   বাংলা"` becomes `"আমি বাংলা"`. The token `" বাংলা"` spans `(3, 9)` in the normalized text, while `বাংলা` starts at character 6 in the input. For tasks such as named entity recognition, label `normalize(text)` instead of the input string.

## Hugging Face

The bundled models work with `transformers` without installing banglatok. Install `transformers` with `uv pip install transformers` or `pip install transformers`. Then load a model from the Hugging Face Hub:

```python
from transformers import AutoTokenizer

hf = AutoTokenizer.from_pretrained("iamaber/banglatok-bn-bpe-58k")   # or iamaber/banglatok-bn-bpe-28k
hf("আমি বাংলা বলি")["input_ids"]                                      # same IDs as tok("আমি বাংলা বলি")
```

To export any BPE model yourself:

```python
tok.save_huggingface("bn-bpe-58k-hf")        # writes tokenizer.json and tokenizer_config.json
hf = AutoTokenizer.from_pretrained("bn-bpe-58k-hf")
```

The export produces the same IDs and decoded text as banglatok. If you build banglatok from source with Go 1.27 or newer, it normalizes with Unicode 17 instead of the Unicode 15 used in the published wheels, so IDs can differ for combining marks added since Unicode 15. Use the native package for offline preprocessing without extra dependencies, and the Hugging Face tokenizer where another library expects one. With the `tokenizers` library alone, set `hf.encode_special_tokens = True` so literal `<s>` in text stays text; `transformers` does this from the saved configuration.

Pretrained encoders such as BanglaBERT and XLM-R use different token IDs. To replace their tokenizer with banglatok, reinitialize and retrain the embeddings.

## Command line

```sh
$ banglatok "আমি বাংলা বলি"
 আমি |  বাংলা |  বলি
$ echo "ami bangla boli" | banglatok --ids
4536 6705 11077
$ banglatok --json "ami valo"
{"ids": [4536, 4613], "tokens": [" ami", " valo"]}
$ banglatok --count --model bn-bpe-28k < lines.txt    # one count per input line
$ echo "4536 6705 11077" | banglatok --decode
ami bangla boli
$ banglatok --list-models
bn-bpe-28k
bn-bpe-58k
```

Without text arguments the command reads standard input line by line. `--model` takes a bundled name or a path to a JSON or `.bntok` model. `python -m banglatok` is the same command. Input and output are always UTF-8, including on Windows.

### Compare tokenizers

```sh
banglatok compare "আমি বাংলা বলি"
banglatok compare --no-tiktoken "ami bangla boli"
banglatok compare --hf-model iamaber/banglatok-bn-bpe-58k "আমি বাংলা বলি"
```

The comparison prints one row per tokenizer, with its name, token count and JSON
array of token pieces in tab-separated columns. It always includes both bundled
models (58k and 28k), with no new required dependencies. If installed, tiktoken
adds its `o200k_base` and `cl100k_base` encodings unless `--no-tiktoken` is given.
Install transformers separately and pass `--hf-model MODEL_ID` for each model to
compare. Optional tokenizer resources may download when first used; unavailable
ones are skipped with a diagnostic on stderr when loading fails. Use
`--no-tiktoken` without `--hf-model` to keep the comparison entirely offline.

Pieces reflect each tokenizer's own vocabulary and normalization; invalid
standalone UTF-8 bytes in tiktoken pieces appear as escaped byte sequences.
Counts include no added special tokens. To tokenize the literal word
`compare` instead of invoking the subcommand, run `banglatok -- compare`.

## Threads and processes

**Threads.** Threads can share one tokenizer. Large native calls release Python's global interpreter lock (GIL) so threads can encode in parallel. Calls with up to 2 KB of text, or 512 token IDs to decode, keep it, because getting it back from a busy Python thread can take 5 ms or more. A batch counts 4 more bytes (or one more ID) per row, and also releases the GIL if padding brings it to more than about 8,192 IDs in total (an estimate before encoding; up to 95,280 IDs for worst-case 3x NFC-expanding input, while follow-up widening and offset calls release it). A small batch releases it too while another thread is in a large native call. On free-threaded Python with the GIL disabled, every call runs directly through `ctypes.CDLL` without tracking active calls.

**Batch workers.** `encode_batch` and `tok(...)` use native worker threads for batches with about 8 KB of text or more. The worker limit comes from `num_threads`, then `BANGLATOK_NUM_THREADS`, then the number of available CPUs. It does not change the token IDs or their order. Pass `num_threads=1` for single-threaded timings or when you already distribute work across threads or processes:

```python
tok.encode_batch(texts, num_threads=4)
```

When parallel batches saturate `GOMAXPROCS`, cooperative yielding cuts concurrent short-call p99 tail latency from milliseconds to ~100 µs while raising contended median (p50) latency; uncontended single-call latency is unchanged.

**Processes.** If a parent process creates a tokenizer or calls `normalize` before `fork()`, the child cannot reuse the Go runtime. Calls to banglatok in that child raise `RuntimeError`. Use `spawn` or `forkserver` and create a tokenizer in each worker:

```python
import multiprocessing as mp

from banglatok import Tokenizer

def init():
    global tok
    tok = Tokenizer.from_pretrained()

def encode(text):
    return tok.encode(text)

if __name__ == "__main__":
    with mp.get_context("spawn").Pool(4, initializer=init) as pool:
        ids = pool.map(encode, ["আমি বাংলা বলি", "ami bangla boli"])
```

`spawn` is the default on macOS and Windows, and `forkserver` on Linux from Python 3.14. On Linux with Python 3.13 or older the default is `fork`, so pass a context explicitly. Tokenizers can be pickled for `spawn` and `forkserver` workers (reloading from the model name or path in the child); creating one per worker via an initializer avoids reloading on every call.

## Your own models

`Tokenizer(path)` loads models in banglatok's JSON format. To train one with the Go `bntok` command, run the following from a [clone of the repository](https://github.com/iamaber/banglatok):

```sh
go run ./cmd/bntok train -algorithm bpe -vocab 384 \
  -input examples/training-records.jsonl -out models/toy-bpe.json
```

```python
tok = Tokenizer("models/toy-bpe.json")
```

**Trusted inputs.** `Tokenizer(path)` parses JSON into a bounded Go structure. It does not execute the file's contents. Python loads the `_go` shared library with `ctypes.CDLL` from the installed package. Install banglatok from PyPI or build the wheel yourself. Do not substitute an untrusted `_go` library.

[TRAINING_AND_RESEARCH.md](https://github.com/iamaber/banglatok/blob/main/docs/TRAINING_AND_RESEARCH.md) describes the corpus format, training options and the model contract.

## Guides

### Count tokens and stay within a budget

`count_tokens` counts IDs for the selected banglatok vocabulary. It does not measure usage for GPT, Claude, BanglaBERT or any other model with a different tokenizer. This recipe counts documents separately. If you concatenate them, count the final text too. Separators can change tokenization.

```python
from banglatok import Tokenizer

tok = Tokenizer.from_pretrained()
documents = ["আমি বাংলায় গান গাই।", "meetingটা ১০টায়, don't be late 🙂"]

sizes = [tok.count_tokens(text) for text in documents]
total = sum(sizes)

# Keep whole documents while they fit in 4,096 tokens.
budget, kept = 4096, []
for text, size in zip(documents, sizes):
    if size > budget:
        break
    kept.append(text)
    budget -= size
```

To limit a text to `n` tokens, use `tok(text, max_length=n, add_special_tokens=False)["input_ids"]`. Decoding can raise `ValueError` if the limit splits a character encoded as UTF-8 bytes. Drop the incomplete character's byte tokens or choose a different limit.

### Tokenize a dataset with Hugging Face Datasets

`Dataset.map` accepts the dictionary of lists that the tokenizer returns. Install `datasets` with `uv pip install datasets` or `pip install datasets`. For example:

```python
from datasets import Dataset

from banglatok import Tokenizer

tok = Tokenizer.from_pretrained()
dataset = Dataset.from_dict({"text": ["আমি বাংলায় গান গাই।", "ami banglay gaan gai", "I sing in Bangla"]})

def tokenize(batch):
    return tok(batch["text"], max_length=512)

tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
tokenized[0]["input_ids"]     # [2, 4587, 13835, 6546, 15019, 1102, 3]
```

For parallel mapping, `Tokenizer` can be pickled for `spawn` or `forkserver` workers, though creating one per worker via an initializer avoids reloading the model on every call (see [Threads and processes](#threads-and-processes)).

The corpus used to train the tokenizer is also available on Hugging Face:

```python
from datasets import load_dataset

corpus = load_dataset("iamaber/banglatok-training-corpus", split="train", streaming=True)
record = next(iter(corpus))
print(record["source"], record["bucket"])
```

Its dataset card includes the original sources, split counts, attribution and
source-specific licenses. These terms differ from the package's software license.

### Feed a PyTorch DataLoader

Tokenize in the collate function to pad each batch to its longest sequence. Install PyTorch with `uv pip install torch` or `pip install torch`. For CUDA, select a build with the [PyTorch installer](https://pytorch.org/get-started/locally/). For example:

```python
import torch
from torch.utils.data import DataLoader

from banglatok import Tokenizer

tok = Tokenizer.from_pretrained()
texts = ["আমি বাংলায় গান গাই।", "ami banglay gaan gai", "I sing in Bangla", "meetingটা কখন?"]

def collate(batch):
    encoded = tok(batch, max_length=256, padding=True)
    return {name: torch.tensor(values) for name, values in encoded.items()}

loader = DataLoader(texts, batch_size=2, collate_fn=collate)
next(iter(loader))["input_ids"].shape     # torch.Size([2, 7])
```

With `num_workers > 0`, also pass `multiprocessing_context="spawn"` and create the tokenizer inside the workers, or tokenize the whole dataset up front as in the previous guide.

### Train a small language model from scratch

Set the model's vocabulary size and control token IDs to match the tokenizer. Install the training dependencies with `uv pip install torch transformers` or `pip install torch transformers`. This example runs one training step on a small GPT-2 model:

```python
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from banglatok import BOS_ID, EOS_ID, PAD_ID, Tokenizer

tok = Tokenizer.from_pretrained()
config = GPT2Config(
    vocab_size=tok.vocab_size,
    n_positions=512, n_embd=256, n_layer=4, n_head=4,
    bos_token_id=BOS_ID, eos_token_id=EOS_ID, pad_token_id=PAD_ID,
)
model = GPT2LMHeadModel(config)

batch = tok(["আমি বাংলায় গান গাই।", "ami banglay gaan gai"], max_length=512, padding=True)
input_ids = torch.tensor(batch["input_ids"])
attention_mask = torch.tensor(batch["attention_mask"])
labels = input_ids.masked_fill(attention_mask == 0, -100)   # no loss on padding

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
loss.backward()
optimizer.step()
```

For a full training run, tokenize the corpus once with `Dataset.map` and use `transformers.Trainer` or your own loop. Save the tokenizer next to the model with `tok.save_huggingface(output_dir)` so users can load it with `AutoTokenizer.from_pretrained(output_dir)`.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| The install tries to build from source and fails | No wheel for your platform or Python version. Use CPython 3.10+ on a platform from [Install](#install), or install Go 1.25+ and a C compiler. |
| `RuntimeError: banglatok cannot run in a child process forked after the parent loaded it` | Use the `spawn` or `forkserver` start method. See [Threads and processes](#threads-and-processes). |
| `RuntimeError: tokenizer is closed` | The tokenizer was used after `close()` or after its `with` block ended. |
| `ValueError: invalid or reserved token ID` from `decode` | The IDs contain control tokens; pass `skip_special_tokens=True`. |
| `ValueError: token sequence is not valid UTF-8` from `decode` | The IDs end in the middle of a character stored as raw bytes, usually after truncation. |
| Garbled Bangla in a Windows terminal | Use Windows Terminal or another UTF-8 terminal; banglatok writes UTF-8. |

Report other problems at <https://github.com/iamaber/banglatok/issues>.

## API reference

Everything is importable from `banglatok`.

| Member | Description |
|---|---|
| `Tokenizer.from_pretrained(name="bn-bpe-58k")` | Load a bundled model, offline |
| `Tokenizer(path)` | Load a JSON or compiled `.bntok` model file |
| `encode(text)` / `encode_batch(texts, num_threads=None)` | Token IDs, without control tokens |
| `decode(ids, skip_special_tokens=False)` / `decode_batch(batch, skip_special_tokens=False, num_threads=None)` | Normalized text (native binary path) |
| `decode_stream(skip_special_tokens=False)` / `DecodeStream(tok, skip_special_tokens=False)` | Incremental O(1)-per-token decoder with `step(token_id)`, `flush()` and `reset()` |
| `count_tokens(text)` / `count_tokens_batch(texts, num_threads=None)` | `len(encode(text))`, without building ID lists |
| `tokenize(text)` | Token strings |
| `tok(texts, text_pair=None, add_special_tokens=True, max_length=None, padding=False, padding_side="right", num_threads=None, return_tensors=None, return_offsets_mapping=False)` | `input_ids` and `attention_mask`, plus `offset_mapping` if requested. Values are lists, NumPy arrays, or PyTorch tensors. |
| `id_to_token(id)`, `token_to_id(token)`, `get_vocab()` | Vocabulary lookups |
| `vocab_size`, `algorithm`, `closed` | Properties |
| `save_huggingface(directory)` | Write a Hugging Face tokenizer with identical IDs (BPE models) |
| `close()`, `with ... as tok:` | Release the native model |
| `normalize(text)` | NFC plus whitespace collapse and trim |
| `available_models()`, `DEFAULT_MODEL` | Bundled model names |
| `PAD_ID`, `UNK_ID`, `BOS_ID`, `EOS_ID`, `SPECIAL_TOKENS` | Control-token IDs `0` to `3` and their strings |
| `__version__` | Installed version |
