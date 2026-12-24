"""Measure the CPU operations in operations-comparison.json for both bundled models.

Replaces one host's entry in the output file and leaves the other hosts unchanged:

    python benchmarks/measure_operations.py --host apple_m5_arm64 --cpu-model "Apple M5"

It does not measure the GPU rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from compare_popular import load_reviews

from banglatok import Tokenizer, __version__

MODELS = ("bn-bpe-58k", "bn-bpe-28k")
RECORDS = 10_000
LONG_DOC_TEXTS = 100
WARMUP = 3
REPEATS = 10


def median_seconds(run: Callable[[], object]) -> float:
    for _ in range(WARMUP):
        run()
    samples = []
    for _ in range(REPEATS):
        start = perf_counter()
        run()
        samples.append(perf_counter() - start)
    return statistics.median(samples)


def measure(model: str, texts: list[str], long_docs: list[str]) -> dict[str, object]:
    tok = Tokenizer.from_pretrained(model)
    ids = [tok.encode(text) for text in texts]
    tokens = sum(map(len, ids))
    long_tokens = sum(map(len, tok.encode_batch(long_docs)))
    np_tokens = sum(map(len, tok(texts, max_length=512)["input_ids"]))
    bounded_tokens = sum(map(len, tok(long_docs, max_length=64)["input_ids"]))
    text_bytes = sum(len(text.encode()) for text in texts)
    long_bytes = sum(len(doc.encode()) for doc in long_docs)

    def batches(rows: list, size: int) -> list[list]:
        return [rows[i : i + size] for i in range(0, len(rows), size)]

    texts_64, texts_1024 = batches(texts, 64), batches(texts, 1024)
    ids_64, ids_1024 = batches(ids, 64), batches(ids, 1024)

    def numpy_call(rows: list[str], threads: int | None) -> object:
        return tok(rows, max_length=512, padding=True, return_tensors="np", num_threads=threads)

    operations: list[tuple[str, int, int, Callable[[], object]]] = [
        ("encode_single_1t", text_bytes, tokens, lambda: [tok.encode(t) for t in texts]),
        (
            "encode_batch_64_1t",
            text_bytes,
            tokens,
            lambda: [tok.encode_batch(b, num_threads=1) for b in texts_64],
        ),
        (
            "encode_batch_1024_all",
            text_bytes,
            tokens,
            lambda: [tok.encode_batch(b) for b in texts_1024],
        ),
        ("decode_single_1t", text_bytes, tokens, lambda: [tok.decode(row) for row in ids]),
        (
            "decode_batch_64_1t",
            text_bytes,
            tokens,
            lambda: [tok.decode_batch(b, num_threads=1) for b in ids_64],
        ),
        (
            "decode_batch_1024_all",
            text_bytes,
            tokens,
            lambda: [tok.decode_batch(b) for b in ids_1024],
        ),
        (
            "count_tokens_single_1t",
            text_bytes,
            tokens,
            lambda: [tok.count_tokens(t) for t in texts],
        ),
        (
            "count_tokens_batch_1024_all",
            text_bytes,
            tokens,
            lambda: [tok.count_tokens_batch(b) for b in texts_1024],
        ),
        (
            "long_docs_full_encode_1t",
            long_bytes,
            long_tokens,
            lambda: tok.encode_batch(long_docs, num_threads=1),
        ),
        (
            "long_docs_max_length_64_1t",
            long_bytes,
            bounded_tokens,
            lambda: tok(long_docs, max_length=64, padding=True, num_threads=1),
        ),
        (
            "call_np_batch_64_1t",
            text_bytes,
            np_tokens,
            lambda: [numpy_call(b, 1) for b in texts_64],
        ),
        (
            "call_np_batch_1024_all",
            text_bytes,
            np_tokens,
            lambda: [numpy_call(b, None) for b in texts_1024],
        ),
    ]
    result: dict[str, object] = {"vocab_size": tok.vocab_size, "total_tokens": tokens}
    for name, size, count, run in operations:
        seconds = median_seconds(run)
        result[name] = {
            "seconds": round(seconds, 6),
            "MB_per_s": round(size / seconds / 1e6, 2),
            "tokens_per_s": round(count / seconds, 1),
        }
    tok.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="key of the host entry to replace")
    parser.add_argument("--cpu-model", default=platform.processor())
    parser.add_argument(
        "--reviews", type=Path, default=Path("data/raw/banglishrev/reviews-v1-head64m.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/operations-comparison.json")
    )
    args = parser.parse_args()

    data = json.loads(args.output.read_text(encoding="utf-8"))
    texts = [text for _, text in load_reviews(args.reviews, RECORDS)]
    long_docs = [
        " ".join(texts[i : i + LONG_DOC_TEXTS]) for i in range(0, len(texts), LONG_DOC_TEXTS)
    ]
    digest = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    if digest != data["ordered_text_sha256"]:
        parser.error(f"review digest {digest} does not match {args.output}")

    data["hosts"][args.host] = {
        "environment": {
            "system": platform.system(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "banglatok": __version__,
            "measured_date": datetime.now(timezone.utc).date().isoformat(),
            "cpu_model": args.cpu_model,
            "cpu_count": os.cpu_count(),
            "texts": len(texts),
            "utf8_bytes": sum(len(text.encode()) for text in texts),
            "long_docs": len(long_docs),
            "long_docs_utf8_bytes": sum(len(doc.encode()) for doc in long_docs),
            "ordered_text_sha256": digest,
        },
        "models": {model: measure(model, texts, long_docs) for model in MODELS},
    }
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
