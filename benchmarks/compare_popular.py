"""Compare banglatok with other tokenizers that support Bangla.

The benchmark uses a frozen validation split and a sample of BanglishRev
reviews from outside the training data. The reviews include Bengali script,
Latin script and mixed scripts. Every tokenizer receives the same input with
NFC and whitespace normalization. Single-thread timings include preprocessing
and conversion to Python lists of IDs. The script times banglatok batches
across all CPU cores and reports those results separately.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from banglatok import DEFAULT_MODEL, UNK_ID, Tokenizer, available_models, normalize

SEED = 20261110

# Hugging Face models popular for Bangla; mE5 and BGE-M3 share XLM-R's tokenizer.
HF_MODELS = [
    ("BanglaBERT (csebuetnlp)", "csebuetnlp/banglabert"),
    ("Bangla-BERT (sagorsarker)", "sagorsarker/bangla-bert-base"),
    ("MuRIL (Google)", "google/muril-base-cased"),
    ("mBERT cased", "google-bert/bert-base-multilingual-cased"),
    ("XLM-R / mE5 / BGE-M3", "FacebookAI/xlm-roberta-base"),
    ("Qwen3", "Qwen/Qwen3-0.6B"),
]

STRESS_TEXTS = [
    "আমি বাংলায় গান গাই।",
    "ami banglay gaan gai!",
    "meetingটা ১০টায়, don't be late 🙂",
    "cafe\u0301 ＡＢＣ ①",
    "বাংলা\u200dভাষা বাংলা\u200cভাষা",
    "👩🏽‍💻 🫠 🚀",
    "<unk> <s> </s> <pad> ▁ <0x20>",
    "a\x00b",
    "  বাংলা\tEnglish\nBanglish  ",
    "",
    "中文 العربية हिन्दी",
    "https://example.com/a?x=1&y=2",
    "১২৩৪৫ 12345 3.14159",
    "কি? কী! বইগুলোতে",
    "Hello WORLD",
    "বাংলা" * 200,
]


@dataclass
class Candidate:
    name: str
    source: str
    vocab_size: int
    encode: Callable[[str], list[int]]
    batch: Callable[[list[str]], list[list[int]]]
    decode: Callable[[list[int]], str]
    unknown_id: int | None
    note: str
    byte_fallback_ids: range | None = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def installed_versions(names: list[str]) -> dict[str, str]:
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def build_banglatok_candidate(name: str, source: str, tok: Tokenizer, note: str) -> Candidate:
    return Candidate(
        name,
        source,
        tok.vocab_size,
        tok.encode,
        lambda texts, tok=tok: tok.encode_batch(texts, num_threads=1),
        tok.decode,
        UNK_ID,
        note,
        byte_fallback_ids=range(4, 260),
    )


def sentencepiece_label(path: Path, *, include_training_note: bool = True) -> str:
    if path.name == "bnlp.model":
        return "BNLP bn_spm (SentencePiece)"
    if match := re.fullmatch(r"sentencepiece-(unigram|bpe)-(\d+)\.model", path.name):
        kind = "Unigram" if match[1] == "unigram" else "BPE"
        suffix = ", original training data" if include_training_note else ""
        return f"SentencePiece {kind} {int(match[2]):,}{suffix}"
    return f"SentencePiece {path.stem}"


def build_sentencepiece_candidate(
    path: Path, spm_module: object, *, include_training_note: bool = True
) -> Candidate:
    sp = spm_module.SentencePieceProcessor(model_file=str(path))  # type: ignore[attr-defined]
    byte_ids = [i for i in range(sp.vocab_size()) if sp.is_byte(i)]
    byte_range = range(min(byte_ids), max(byte_ids) + 1) if byte_ids else None
    sp_ver = installed_versions(["sentencepiece"]).get("sentencepiece", "")
    return Candidate(
        sentencepiece_label(path, include_training_note=include_training_note),
        f"{path.name} sha256 {sha256(path)}",
        sp.vocab_size(),
        lambda text, sp=sp: sp.encode(text, out_type=int),
        lambda texts, sp=sp: sp.encode(texts, out_type=int, num_threads=1),
        sp.decode,
        sp.unk_id(),
        f"sentencepiece {sp_ver}".strip(),
        byte_fallback_ids=byte_range,
    )


def build_tiktoken_candidate(
    name: str, tiktoken_module: object, *, ordinary: bool = True
) -> Candidate:
    enc = tiktoken_module.get_encoding(name)  # type: ignore[attr-defined]
    tk_ver = installed_versions(["tiktoken"]).get("tiktoken", "")
    if ordinary:
        encode = enc.encode_ordinary
        batch = lambda texts, enc=enc: enc.encode_ordinary_batch(texts, num_threads=1)  # noqa: E731
    else:
        encode = lambda text, enc=enc: enc.encode(text, disallowed_special=())  # noqa: E731
        batch = lambda texts, enc=enc: enc.encode_batch(  # noqa: E731
            texts, disallowed_special=(), num_threads=1
        )
    return Candidate(
        f"tiktoken {name}",
        name,
        enc.n_vocab,
        encode,
        batch,
        lambda ids, enc=enc: enc.decode(ids),
        None,
        f"tiktoken {tk_ver}".strip(),
    )


def build_hf_candidate(
    label: str,
    repository: str,
    cache_dir: Path,
    auto_tokenizer_cls: object,
    *,
    local_files_only: bool = False,
) -> tuple[Candidate, object]:
    kwargs: dict[str, object] = {"cache_dir": str(cache_dir)}
    if local_files_only:
        kwargs["use_fast"] = True
        kwargs["local_files_only"] = True
    hf = auto_tokenizer_cls.from_pretrained(repository, **kwargs)  # type: ignore[attr-defined]
    assert hf is not None
    backend = hf.backend_tokenizer
    tok_ver = installed_versions(["tokenizers"]).get("tokenizers", "")
    candidate = Candidate(
        label,
        repository,
        backend.get_vocab_size(),
        lambda text, b=backend: b.encode(text, add_special_tokens=False).ids,
        lambda texts, b=backend: [e.ids for e in b.encode_batch(texts, add_special_tokens=False)],
        lambda ids, b=backend: b.decode(ids, skip_special_tokens=False),
        hf.unk_token_id,
        f"tokenizers {tok_ver}".strip(),
    )
    return candidate, backend


def candidates(
    cache_dir: Path,
    sentencepiece_models: list[Path],
    model_paths: list[Path],
    native_only: bool,
) -> list[Candidate]:
    result = []
    for name in sorted(available_models(), key=lambda n: n != DEFAULT_MODEL):
        ours = Tokenizer.from_pretrained(name)
        result.append(
            build_banglatok_candidate(
                f"banglatok {name}", "bundled", ours, "banglatok bundled model"
            )
        )
    for path in model_paths:
        native = Tokenizer(path)
        result.append(
            build_banglatok_candidate(
                f"banglatok {path.stem}",
                f"{path.name} sha256 {sha256(path)}",
                native,
                "candidate JSON model",
            )
        )
    if native_only:
        return result
    import sentencepiece as spm

    for path in sentencepiece_models:
        result.append(build_sentencepiece_candidate(path, spm))
    import tiktoken

    for name in ["o200k_base", "cl100k_base"]:
        result.append(build_tiktoken_candidate(name, tiktoken))
    from transformers import AutoTokenizer

    for label, repository in HF_MODELS:
        candidate, _ = build_hf_candidate(label, repository, cache_dir, AutoTokenizer)
        result.append(candidate)
    return result


def _quality_metrics(
    texts: list[str],
    encoded: list[list[int]],
    exact_flags: list[bool],
    unknown: int | None,
    fallback: range | None,
) -> dict[str, int | float | None]:
    lengths = sorted(map(len, encoded))
    tokens = sum(lengths)
    words = sum(len(text.split()) for text in texts)
    characters = sum(len(text) for text in texts)
    exact = sum(exact_flags)
    fallback_tokens = (
        sum(token in fallback for ids in encoded for token in ids) if fallback is not None else None
    )
    return {
        "texts": len(texts),
        "tokens": tokens,
        "whitespace_words": words,
        "tokens_per_word": tokens / words if words else 0,
        "characters_per_token": characters / tokens if tokens else 0,
        "exact_round_trips": exact,
        "round_trip_percent": 100 * exact / len(texts) if texts else 0,
        "texts_with_unknowns": sum(unknown in ids for ids in encoded) if unknown is not None else 0,
        "byte_fallback_tokens": fallback_tokens,
        "byte_fallback_token_percent": (
            100 * fallback_tokens / tokens if fallback_tokens is not None and tokens else None
        ),
        "over_510_token_percent": 100 * sum(n > 510 for n in lengths) / len(texts),
        "sequence_p95": lengths[math.ceil(0.95 * len(lengths)) - 1] if lengths else 0,
    }


def quality(candidate: Candidate, texts: list[str]) -> dict[str, int | float | None]:
    encoded = candidate.batch(texts)
    exact = [candidate.decode(ids) == text for ids, text in zip(encoded, texts, strict=True)]
    return _quality_metrics(
        texts, encoded, exact, candidate.unknown_id, candidate.byte_fallback_ids
    )


def quality_by_bucket(
    candidate: Candidate, corpus: list[tuple[str, str]]
) -> dict[str, dict[str, int | float | None]]:
    texts = [text for _, text in corpus]
    encoded = candidate.batch(texts)
    exact = [candidate.decode(ids) == text for ids, text in zip(encoded, texts, strict=True)]
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, (bucket, _) in enumerate(corpus):
        grouped[bucket].append(idx)
    out = {
        "all": _quality_metrics(
            texts, encoded, exact, candidate.unknown_id, candidate.byte_fallback_ids
        )
    }
    for bucket, indices in sorted(grouped.items()):
        out[bucket] = _quality_metrics(
            [texts[i] for i in indices],
            [encoded[i] for i in indices],
            [exact[i] for i in indices],
            candidate.unknown_id,
            candidate.byte_fallback_ids,
        )
    return out


def benchmark_modes(
    names: list[str],
    runners: dict[str, Callable[[str], None]],
    modes: list[str],
    repeats: int,
    seed: int = SEED,
) -> dict[str, dict[str, list[float]]]:
    samples: dict[str, dict[str, list[float]]] = {
        name: {mode: [] for mode in modes} for name in names
    }
    operations = [(name, mode) for name in names for mode in modes]
    rng = random.Random(seed)
    for _ in range(repeats):
        rng.shuffle(operations)
        for name, mode in operations:
            started = time.perf_counter()
            runners[name](mode)
            samples[name][mode].append(time.perf_counter() - started)
    return samples


def timings(
    engines: list[Candidate], texts: list[str], repeats: int, batch_size: int
) -> dict[str, dict[str, object]]:
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    for engine in engines:
        engine.batch(texts[:batch_size])
        for text in texts[:batch_size]:
            engine.encode(text)

    def make_runner(engine: Candidate) -> Callable[[str], None]:
        def run(mode: str) -> None:
            if mode == "single":
                for text in texts:
                    engine.encode(text)
            else:
                for batch in batches:
                    engine.batch(batch)

        return run

    samples = benchmark_modes(
        [e.name for e in engines],
        {e.name: make_runner(e) for e in engines},
        ["single", "batch"],
        repeats,
    )
    size = sum(len(text.encode()) for text in texts)
    return {
        name: {
            f"{mode}_MB_per_second": size / 1e6 / statistics.median(values)
            for mode, values in modes.items()
        }
        | {f"{mode}_seconds": values for mode, values in modes.items()}
        for name, modes in samples.items()
    }


BENGALI = re.compile(r"[\u0980-\u09ff]")
LATIN = re.compile(r"[A-Za-z]")


def script(text: str) -> str:
    bengali, latin = bool(BENGALI.search(text)), bool(LATIN.search(text))
    return "mixed script" if bengali and latin else "bengali script" if bengali else "latin script"


def _decode_utf8_prefix(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        # Allow only an incomplete multibyte character at the very end of a truncated file.
        if error.end == len(data) and error.reason == "unexpected end of data":
            return data[: error.start].decode("utf-8")
        raise


def _extract_review_contents(item: object) -> list[str]:
    if not isinstance(item, dict):
        return []
    if isinstance(item.get("Review Content"), str):
        return [item["Review Content"]]
    nested = item.get("Reviews")
    if not isinstance(nested, list):
        return []
    return [
        review["Review Content"]
        for review in nested
        if isinstance(review, dict) and isinstance(review.get("Review Content"), str)
    ]


def load_reviews(path: Path, limit: int) -> list[tuple[str, str]]:
    raw = _decode_utf8_prefix(path.read_bytes())
    decoder = json.JSONDecoder()
    idx = 0
    length = len(raw)
    while idx < length and raw[idx].isspace():
        idx += 1
    if idx >= length or raw[idx] != "[":
        raise ValueError(f"{path}: expected a JSON array of BanglishRev records")
    idx += 1

    total_records = 0
    seen, reviews = set(), []
    while idx < length:
        while idx < length and (raw[idx].isspace() or raw[idx] == ","):
            idx += 1
        if idx >= length or raw[idx] == "]":
            break
        try:
            item, idx = decoder.raw_decode(raw, idx)
        except json.JSONDecodeError as error:
            # Tolerate truncation in head-slice JSON files once at least one record was parsed.
            if total_records > 0:
                break
            raise ValueError(f"{path}: malformed BanglishRev JSON") from error
        for value in _extract_review_contents(item):
            total_records += 1
            text = normalize(value)
            if (
                12 <= len(text) <= 2000
                and text not in seen
                and (BENGALI.search(text) or LATIN.search(text))
            ):
                seen.add(text)
                reviews.append(text)
    if not total_records:
        raise ValueError(
            f"{path}: no 'Review Content' records found; expected raw BanglishRev JSON"
        )
    if not reviews:
        raise ValueError(f"{path}: no usable reviews after filtering")
    random.Random(SEED).shuffle(reviews)
    kept = reviews[:limit]
    print(
        f"{path}: matched {total_records} review records, kept {len(kept)}",
        file=sys.stderr,
    )
    return [(script(text), text) for text in kept]


def load_validation(path: Path) -> list[tuple[str, str]]:
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    random.Random(SEED).shuffle(records)
    return [(record["bucket"], normalize(record["text"])) for record in records]


def all_core_timings(texts: list[str], repeats: int, batch_size: int) -> dict[str, dict]:
    threads = os.cpu_count() or 1
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    models = {
        f"banglatok {name}": Tokenizer.from_pretrained(name)
        for name in sorted(available_models(), key=lambda n: n != DEFAULT_MODEL)
    }
    for name, tok in models.items():
        parallel = [
            ids for batch in batches for ids in tok.encode_batch(batch, num_threads=threads)
        ]
        if parallel != tok.encode_batch(texts, num_threads=1):
            raise RuntimeError(f"{name}: multi-threaded batches changed the IDs")
    samples: dict[str, list[float]] = {name: [] for name in models}
    order = list(models)
    rng = random.Random(SEED)
    for _ in range(repeats):
        rng.shuffle(order)
        for name in order:
            started = time.perf_counter()
            for batch in batches:
                models[name].encode_batch(batch, num_threads=threads)
            samples[name].append(time.perf_counter() - started)
    size = sum(len(text.encode()) for text in texts)
    return {
        name: {
            "MB_per_second": size / 1e6 / statistics.median(values),
            "seconds": values,
            "batch_size": batch_size,
            "threads": threads,
        }
        for name, values in samples.items()
    }


def evaluate(
    engines: list[Candidate],
    corpus: list[tuple[str, str]],
    repeats: int,
    batch: int,
    parallel_batch: int,
    *,
    include_all_core: bool = True,
) -> dict:
    texts = [text for _, text in corpus]
    speed = timings(engines, texts, repeats, batch)
    return {
        "records": len(texts),
        "utf8_bytes": sum(len(t.encode()) for t in texts),
        "ordered_text_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
        "candidates": {
            engine.name: {
                "speed": speed[engine.name],
                "quality": quality_by_bucket(engine, corpus),
            }
            for engine in engines
        },
        "all_core_batch": (
            all_core_timings(texts, repeats, parallel_batch) if include_all_core else {}
        ),
    }


def markdown(result: dict) -> str:
    lines = []
    ours = next(iter(result["candidates"]))
    for corpus_name, corpus in result["corpora"].items():
        lines.append(f"\n### {corpus_name} ({corpus['records']:,} texts)\n")
        lines.append(
            "| Tokenizer | Vocab | Tokens/word | Lossless round trip | Texts with UNK"
            " | Single MB/s | Batch MB/s |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for name, row in corpus["candidates"].items():
            q, s = row["quality"]["all"], row["speed"]
            vocab = result["candidates"][name]["vocab_size"]
            lines.append(
                f"| {name} | {vocab:,} | {q['tokens_per_word']:.3f}"
                f" | {q['round_trip_percent']:.2f}% | {q['texts_with_unknowns']:,}"
                f" | {s['single_MB_per_second']:.1f}"
                f" | {s['batch_MB_per_second']:.1f} |"
            )
        buckets = [b for b in corpus["candidates"][ours]["quality"] if b != "all"]
        lines.append(f"\nTokens per word by bucket ({corpus_name}):\n")
        lines.append("| Tokenizer | " + " | ".join(buckets) + " |")
        lines.append("|---|" + "---:|" * len(buckets))
        for name, row in corpus["candidates"].items():
            cells = [f"{row['quality'][b]['tokens_per_word']:.3f}" for b in buckets]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        for name, row in corpus["all_core_batch"].items():
            lines.append(
                f"\n{name}, batches of {row['batch_size']:,} on {row['threads']} threads:"
                f" {row['MB_per_second']:.1f} MB/s"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=Path("data/processed/validation.jsonl"))
    parser.add_argument("--validation-label", default="In-domain validation")
    parser.add_argument("--heldout", type=Path, action="append", default=[])
    parser.add_argument(
        "--reviews", type=Path, default=Path("data/raw/banglishrev/reviews-v1-head64m.json")
    )
    parser.add_argument("--review-limit", type=int, default=10000)
    parser.add_argument("--review-offset", type=int, default=0)
    parser.add_argument("--sentencepiece", type=Path, action="append", default=[])
    parser.add_argument("--model", type=Path, action="append", default=[])
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--hf-cache", type=Path, default=Path("models/hf-cache"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--parallel-batch-size", type=int, default=1024)
    parser.add_argument("--cpu-model", default=platform.processor())
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/popular-comparison.json")
    )
    args = parser.parse_args()
    if (
        os.environ.get("TOKENIZERS_PARALLELISM") != "false"
        or os.environ.get("RAYON_NUM_THREADS") != "1"
    ):
        parser.error(
            "set TOKENIZERS_PARALLELISM=false and RAYON_NUM_THREADS=1 for single-thread timing"
        )
    engines = candidates(args.hf_cache, args.sentencepiece, args.model, args.native_only)
    corpora = {}
    if args.validation.exists():
        corpora[args.validation_label] = (args.validation, load_validation(args.validation))
    for path in args.heldout:
        corpora[f"Held-out {path}"] = (path, load_validation(path))
    if args.reviews.exists():
        reviews = load_reviews(args.reviews, args.review_offset + args.review_limit)
        corpora["Unseen-source BanglishRev reviews"] = (
            args.reviews,
            reviews[args.review_offset :],
        )
    if not corpora:
        parser.error("no corpus found")
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": args.cpu_model,
        "packages": installed_versions(
            ["banglatok", "sentencepiece", "tiktoken", "tokenizers", "transformers"]
        ),
        "repeats": args.repeats,
        "batch_size": args.batch_size,
        "parallel_batch_size": args.parallel_batch_size,
        "seed": SEED,
        "review_offset": args.review_offset,
        "harness_sha256": sha256(Path(__file__)),
        "candidates": {
            e.name: {
                "source": e.source,
                "vocab_size": e.vocab_size,
                "note": e.note,
                "stress_round_trips": sum(
                    e.decode(e.encode(normalize(t))) == normalize(t) for t in STRESS_TEXTS
                ),
                "stress_cases": len(STRESS_TEXTS),
            }
            for e in engines
        },
        "corpora": {
            name: {"source": str(path), "source_sha256": sha256(path)}
            | evaluate(
                engines,
                corpus,
                args.repeats,
                args.batch_size,
                args.parallel_batch_size,
                include_all_core=not (args.native_only and args.model),
            )
            for name, (path, corpus) in corpora.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(markdown(result))


if __name__ == "__main__":
    main()
