"""Token-accurate Bangla and Banglish chunking with banglatok.

Demonstrates both:
1. A zero-dependency chunker built on `Tokenizer.count_tokens`.
2. An optional LangChain `RecursiveCharacterTextSplitter` integration.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from banglatok import Tokenizer

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", "। ", ". ", "? ", "! ", " ", "")

SAMPLE_DOC = (
    "বাংলা ভাষা বিশ্বের অন্যতম সমৃদ্ধ ভাষা। প্রতিদিন কোটি কোটি মানুষ বাংলায় কথা বলেন ও লেখেন।\n\n"
    "On social media, people also switch naturally to Banglish: ami ajke office e jabo na, "
    "meetingটা ১০টায় online e hobe। তাই একটি ভালো tokenizer-এর উভয় স্ক্রিপ্টেই কম টোকেনে "
    "সঠিকভাবে টেক্সট ভাগ করা দরকার।"
)


def _split_oversized(text: str, tok: Tokenizer, max_tokens: int) -> list[str]:
    """Slice a single span into valid UTF-8 chunks that re-encode within `max_tokens`."""
    ids = tok.encode(text)
    chunks: list[str] = []
    start = 0
    while start < len(ids):
        end = min(start + max_tokens, len(ids))
        while end > start:
            try:
                piece = tok.decode(ids[start:end])
            except ValueError:
                end -= 1
                continue
            if tok.count_tokens(piece) <= max_tokens:
                chunks.append(piece)
                break
            end -= 1
        else:  # pragma: no cover - defensive guard for tiny max_tokens (<4 bytes)
            raise ValueError(f"max_tokens={max_tokens} is too small for a single UTF-8 character")
        start = end
    return chunks


def chunk_by_tokens(
    text: str,
    tok: Tokenizer,
    chunk_size: int = 32,
    chunk_overlap: int = 4,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Split text into chunks of at most `chunk_size` banglatok tokens.

    `chunk_overlap` specifies the maximum number of trailing whitespace words carried
    into the next chunk (trimmed automatically so the combined chunk stays within
    `chunk_size` tokens).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    segments: list[str] = [text]
    for sep in separators:
        if not sep:
            break
        next_segments: list[str] = []
        for seg in segments:
            if tok.count_tokens(seg) <= chunk_size:
                next_segments.append(seg)
            else:
                parts = seg.split(sep)
                rebuilt = [part + sep for part in parts[:-1]] + [parts[-1]]
                next_segments.extend(p for p in rebuilt if p)
        segments = next_segments

    chunks: list[str] = []
    current = ""
    for seg in segments:
        if tok.count_tokens(seg) > chunk_size:
            if current.strip():
                chunks.append(current.strip())
                current = ""
            chunks.extend(_split_oversized(seg, tok, chunk_size))
            continue

        candidate = current + seg
        if current and tok.count_tokens(candidate) > chunk_size:
            emitted = current.strip()
            chunks.append(emitted)
            overlap_words = emitted.split()[-chunk_overlap:] if chunk_overlap else []
            overlap = " ".join(overlap_words)
            while overlap and tok.count_tokens(overlap + " " + seg) > chunk_size:
                overlap_words = overlap_words[1:]
                overlap = " ".join(overlap_words)
            current = f"{overlap} {seg}" if overlap else seg
        else:
            current = candidate

    if current.strip():
        chunks.append(current.strip())
    return chunks


def make_langchain_splitter(
    tok: Tokenizer,
    chunk_size: int = 256,
    chunk_overlap: int = 32,
) -> Any:
    """Create a LangChain RecursiveCharacterTextSplitter sized in banglatok tokens."""
    from langchain_text_splitters import (  # type: ignore[import-not-found]
        RecursiveCharacterTextSplitter,
    )

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=tok.count_tokens,
        separators=list(DEFAULT_SEPARATORS),
    )


def main() -> None:
    with Tokenizer.from_pretrained("bn-bpe-58k") as tok:
        print("Standalone zero-dependency chunker (chunk_size=24, overlap=4):")
        for idx, chunk in enumerate(
            chunk_by_tokens(SAMPLE_DOC, tok, chunk_size=24, chunk_overlap=4), start=1
        ):
            print(f"  [{idx}] ({tok.count_tokens(chunk):2d} tokens) {chunk}")

        try:
            splitter = make_langchain_splitter(tok, chunk_size=24, chunk_overlap=4)
        except ImportError:
            print(
                "\nOptional: install `langchain-text-splitters` to use "
                "`make_langchain_splitter(tok)`."
            )
            return

        print("\nLangChain RecursiveCharacterTextSplitter:")
        for idx, chunk in enumerate(splitter.split_text(SAMPLE_DOC), start=1):
            print(f"  [{idx}] ({tok.count_tokens(chunk):2d} tokens) {chunk}")


if __name__ == "__main__":
    main()
