"""Hugging Face ``tokenizers`` export for BPE models, built without extra dependencies.

The exported pipeline reproduces native IDs exactly:

- normalizer: NFC, then every Unicode whitespace run becomes one space, then strip;
- pre-tokenizer: split on spaces, each space kept at the start of the next word;
- model: the learned BPE merges in rank order with UTF-8 byte fallback, followed by
  one lowest-priority merge per fused ID, joining the leading space with the
  word's first token after BPE;
- post-processor: ``<s> $A </s>`` when special tokens are requested.
"""

import json
import unicodedata

# The first IDs of every model are <pad>, <unk>, <s> and </s>.
_SPECIAL_COUNT = 4
_PIECE_OFFSET = 260

# Unicode White_Space, the set Go's unicode.IsSpace uses.
_WHITESPACE = (
    r"[\t\n\x{0B}\f\r \x{85}\x{A0}\x{1680}\x{2000}-\x{200A}"
    r"\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}]+"
)

_LATIN = r"[A-Za-z\x{00AA}\x{00B5}\x{00BA}\x{00C0}-\x{00D6}\x{00D8}-\x{00F6}\x{00F8}-\x{024F}]"
_BENGALI_START = r"[\x{0980}-\x{09E5}\x{09F0}-\x{09FF}]"
_BENGALI_CONT = r"[\x{0980}-\x{09E5}\x{09F0}-\x{09FF}\x{200C}\x{200D}]"
_OTHER_LETTER = r"(?:(?![\x{0980}-\x{09FF}]|" + _LATIN + r")\p{L})"
_WORD_ATOM = (
    r"(?:" + _BENGALI_START + _BENGALI_CONT + r"*|" + _LATIN + r"+|" + _OTHER_LETTER + r"+)"
)
# Native contractions have ASCII suffixes and stop before any non-Latin rune.
_CONTRACTION = r"(?<! )'(?:[rR][eE]|[vV][eE]|[lL][lL]|[sStTmMdD])(?!" + _LATIN + r")"
# Sentence/clause punctuation supported as a single bare trailing mark in
# portable unicode-v1 Stage-2 SuperBPE merges (matches tokenizer.IsStage2TrailingPunct).
_STAGE2_TRAILING_PUNCT = frozenset("।.,?!")


def _is_bengali_word_char(ch: str) -> bool:
    code = ord(ch)
    return 0x0980 <= code <= 0x09E5 or 0x09F0 <= code <= 0x09FF


def _is_strict_word_only(text: str, *, after: str = "") -> bool:
    if text.startswith(" "):
        text = text[1:]
        after = ""
    if not text or text.endswith(" "):
        return False
    # The validated left operand can supply the Bengali run for a right-hand joiner.
    in_bengali = bool(after) and (_is_bengali_word_char(after[-1]) or after[-1] in "\u200c\u200d")
    token_len = 0
    for ch in text:
        if ch == " ":
            if token_len == 0:
                return False
            in_bengali = False
            token_len = 0
            continue
        code = ord(ch)
        if _is_bengali_word_char(ch):
            in_bengali = True
        elif code in (0x200C, 0x200D):
            if not in_bengali:
                return False
        elif unicodedata.category(ch).startswith("L"):
            in_bengali = False
        else:
            return False
        token_len += 1
    return token_len > 0


def _stage2_trailing_punct(
    pieces: list[str], merges: list[tuple[int, int]], stage1_merges: int
) -> str:
    """Validate unicode-v1 Stage-2 merges and return any trailing punctuation class."""
    trailing: set[str] = set()
    for left, right in merges[stage1_merges:]:
        lt, rt = pieces[left], pieces[right]
        if not _is_strict_word_only(lt):
            raise ValueError(
                "unicode-v1 Stage-2 merges with non-word left pieces have no exact "
                "Hugging Face equivalent"
            )
        if rt and rt[-1] in _STAGE2_TRAILING_PUNCT:
            if len(rt) == 1 or _is_strict_word_only(rt[:-1], after=lt):
                trailing.add(rt[-1])
                continue
        elif _is_strict_word_only(rt, after=lt):
            continue
        raise ValueError(
            "unicode-v1 Stage-2 merges outside word/trailing-punctuation boundaries "
            "have no exact Hugging Face equivalent"
        )
    if trailing:
        for left, right in merges[:stage1_merges]:
            combined = pieces[left] + pieces[right]
            if any(ch in trailing for ch in combined):
                if len(combined) != 2 or combined[0] != " " or combined[1] not in trailing:
                    raise ValueError(
                        "Stage-1 merge involves trailing Stage-2 punctuation; "
                        "cannot guarantee Hugging Face equivalence"
                    )
    return "".join(sorted(trailing))


def _regex_char_class(chars: str) -> str:
    parts = []
    for ch in chars:
        code = ord(ch)
        if code > 0x7F:
            parts.append(f"\\x{{{code:04X}}}")
        elif ch in r"\[]^-":
            parts.append("\\" + ch)
        else:
            parts.append(ch)
    return "[" + "".join(parts) + "]"


def _v3_pre_tokenizer(
    pre_tokenizer: str, stage1_merges: int, trailing_punct: str = ""
) -> dict[str, object] | None:
    if pre_tokenizer == "leadspace":
        if stage1_merges > 0:
            return None
        return {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithNext",
            "invert": False,
        }
    if pre_tokenizer == "unicode-v1":
        word = r" ?" + _WORD_ATOM
        word_branch = r"(?:" + _CONTRACTION + "|" + word + ")"
        if stage1_merges > 0:
            # A contraction starts its own Stage-1 chunk. Its last unmerged
            # letters can still merge with following words or punctuation in Stage 2.
            word_branch += r"(?:" + word + r")*"
            if trailing_punct:
                word_branch += _regex_char_class(trailing_punct) + "?"
        regex = (
            word_branch + r"| ?[0-9]{1,3}"
            r"| ?[\x{09E6}-\x{09EF}]{1,3}"
            r"| ?[\s\S]"
        )
        return {
            "type": "Split",
            "pattern": {"Regex": regex},
            "behavior": "Isolated",
            "invert": False,
        }
    raise ValueError(f"unsupported v3 pre-tokenizer {pre_tokenizer!r}")


def tokenizer_json(
    tokens: list[str],
    merges: list[tuple[int, int]],
    fusion: list[int],
    *,
    version: int = 2,
    pre_tokenizer: str = "",
    stage1_merges: int = 0,
) -> str:
    """Serialize a BPE model; ``tokens`` is the full ID-ordered token list."""
    if len(set(tokens)) != len(tokens):
        raise ValueError("token strings are not unique; the model cannot be exported")
    if any(base < _PIECE_OFFSET for base in fusion):
        raise ValueError("space fusion of byte IDs has no Hugging Face equivalent")
    pieces = tokens[_PIECE_OFFSET : len(tokens) - len(fusion)]
    rules = [[pieces[left], pieces[right]] for left, right in merges]
    rules += [[" ", tokens[base]] for base in fusion]
    special = [
        {
            "id": i,
            "content": text,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, text in enumerate(tokens[:_SPECIAL_COUNT])
    ]
    normalizers: list[dict[str, object]] = [
        {"type": "NFC"},
        {"type": "Replace", "pattern": {"Regex": _WHITESPACE}, "content": " "},
        {"type": "Strip", "strip_left": True, "strip_right": True},
    ]
    decoders: list[dict[str, object]] = [{"type": "ByteFallback"}, {"type": "Fuse"}]
    pre_tok: dict[str, object] | None
    if version == 3:
        normalizers.append({"type": "Prepend", "prepend": " "})
        decoders.append({"type": "Strip", "content": " ", "start": 1, "stop": 0})
        trailing_punct = ""
        if pre_tokenizer == "unicode-v1" and stage1_merges > 0:
            trailing_punct = _stage2_trailing_punct(pieces, merges, stage1_merges)
        pre_tok = _v3_pre_tokenizer(pre_tokenizer, stage1_merges, trailing_punct)
    else:
        pre_tok = {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithNext",
            "invert": False,
        }
    document = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": special,
        "normalizer": {
            "type": "Sequence",
            "normalizers": normalizers,
        },
        "pre_tokenizer": pre_tok,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [2], "tokens": ["<s>"]},
                "</s>": {"id": "</s>", "ids": [3], "tokens": ["</s>"]},
            },
        },
        "decoder": {
            "type": "Sequence",
            "decoders": decoders,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": {text: i for i, text in enumerate(tokens)},
            "merges": rules,
        },
    }
    return json.dumps(document, ensure_ascii=False, indent=1)


def tokenizer_config() -> str:
    """``transformers`` settings: literal special-token text stays ordinary text."""
    return json.dumps(
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "pad_token": "<pad>",
            "unk_token": "<unk>",
            "bos_token": "<s>",
            "eos_token": "</s>",
            "split_special_tokens": True,
            "clean_up_tokenization_spaces": False,
        },
        indent=1,
    )
