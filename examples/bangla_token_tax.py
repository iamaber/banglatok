"""Measure the "Bangla Token Tax" for any Bangla, Banglish, or mixed-script text.

Prints a copy-pasteable Markdown table comparing banglatok (`bn-bpe-58k`,
`bn-bpe-28k`) against optional installed tokenizers (`tiktoken` and Hugging
Face `transformers`).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

from banglatok import Tokenizer

DEFAULT_TEXT = "আমি বাংলায় গান গাই। ami banglay gaan gai"


@dataclass(frozen=True)
class Row:
    name: str
    tokens: int
    words: int
    round_trip: bool

    @property
    def tokens_per_word(self) -> float:
        return self.tokens / self.words if self.words else 0.0


def _count_words(text: str) -> int:
    return len(text.split())


def _measure_banglatok(text: str, model_name: str, words: int) -> Row:
    with Tokenizer.from_pretrained(model_name) as tok:
        ids = tok.encode(text)
        ok = tok.decode(ids) == text
    return Row(
        name=f"banglatok `{model_name}`",
        tokens=len(ids),
        words=words,
        round_trip=ok,
    )


def _measure_tiktoken(text: str, words: int) -> list[Row]:
    try:
        import tiktoken  # type: ignore[import-not-found]
    except ImportError:
        return []

    rows: list[Row] = []
    for encoding_name in ("o200k_base", "cl100k_base"):
        try:
            enc = tiktoken.get_encoding(encoding_name)
            ids = enc.encode(text)
            ok = enc.decode(ids) == text
        except Exception as exc:  # pragma: no cover - optional dependency/network
            print(f"<!-- skipped tiktoken {encoding_name}: {exc} -->")
            continue
        rows.append(
            Row(
                name=f"tiktoken `{encoding_name}`",
                tokens=len(ids),
                words=words,
                round_trip=ok,
            )
        )
    return rows


def _measure_transformers(text: str, model_ids: Sequence[str], words: int) -> list[Row]:
    if not model_ids:
        return []
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError:
        print("<!-- transformers not installed; skipping --hf-model entries -->")
        return []

    rows: list[Row] = []
    for model_id in model_ids:
        try:
            hf = AutoTokenizer.from_pretrained(model_id)
            ids = hf.encode(text, add_special_tokens=False)
            ok = hf.decode(ids) == text
        except Exception as exc:  # pragma: no cover - optional dependency/network
            print(f"<!-- skipped transformers {model_id}: {exc} -->")
            continue
        rows.append(Row(name=f"`{model_id}`", tokens=len(ids), words=words, round_trip=ok))
    return rows


def render_markdown(text: str, rows: Sequence[Row]) -> str:
    baseline = rows[0].tokens if rows else 0
    lines = [
        f"Input ({_count_words(text)} words, {len(text.encode('utf-8'))} UTF-8 bytes):",
        f"> {text}",
        "",
        "| Tokenizer | Tokens | Tokens/word | vs `bn-bpe-58k` | Exact original RT |",
        "|---|---:|---:|---:|:---:|",
    ]
    for row in rows:
        ratio = f"{row.tokens / baseline:.2f}x" if baseline else "n/a"
        rt = "yes" if row.round_trip else "no"
        lines.append(f"| {row.name} | {row.tokens} | {row.tokens_per_word:.2f} | {ratio} | {rt} |")
    lines.append(
        "\n*Note: `Exact original RT` compares `decode(encode(text)) == text` directly. "
        "banglatok applies NFC and whitespace normalization (collapsing repeated spaces "
        "and newlines into single spaces), so inputs with newlines or unnormalized Unicode "
        "will show `no` here even though normalized round-trip is 100%.*"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare Bangla/Banglish token counts across banglatok and other tokenizers."
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=DEFAULT_TEXT,
        help="Text to tokenize (defaults to a Bangla + Banglish sample).",
    )
    parser.add_argument(
        "--hf-model",
        action="append",
        default=[],
        metavar="MODEL_ID",
        help="Optional Hugging Face tokenizer ID to compare (repeatable, requires transformers).",
    )
    args = parser.parse_args(argv)

    words = _count_words(args.text)
    rows = [
        _measure_banglatok(args.text, "bn-bpe-58k", words),
        _measure_banglatok(args.text, "bn-bpe-28k", words),
    ]
    rows.extend(_measure_tiktoken(args.text, words))
    rows.extend(_measure_transformers(args.text, args.hf_model, words))

    print(render_markdown(args.text, rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
