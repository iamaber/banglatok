"""Multi-axis tokenizer evaluation: speed, compression, memory, and subword retrieval.

Evaluates banglatok models (bundled and candidate JSON/bntok paths) alongside external
tokenizers across four separate axes without conflating them:

1. Speed: single-call 1T, batched 1T, and long-document (80 joined texts) single-call 1T.
2. Compression & fidelity: total tokens, tokens/word, lossless round-trip rate, and UNK
   counts broken down separately across fresh Bangla, Banglish, English, and mixed-script
   sources.
3. Memory: isolated-subprocess peak-RSS growth while loading the tokenizer, and further
   growth of that high-water mark while encoding a sample (in MiB).
4. Subword lexical retrieval (BM25 over token IDs): MRR@10 and Recall@1/10 on held-out
   passages per bucket (plus optional judged queries/documents/qrels), explicitly testing
   whether phrase or punctuation merges hurt exact subword matching.

The report also runs a Hugging Face export parity check on every banglatok model and
explicitly lists every axis and bucket where another tokenizer wins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from banglatok import DEFAULT_MODEL, Tokenizer, available_models, normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_popular import (  # noqa: E402
    HF_MODELS,
    STRESS_TEXTS,
    Candidate,
    benchmark_modes,
    build_banglatok_candidate,
    build_hf_candidate,
    build_sentencepiece_candidate,
    build_tiktoken_candidate,
    installed_versions,
    load_reviews,
    load_validation,
    quality_by_bucket,
    sha256,
)

SEED = 20261207
REPO_ROOT = Path(__file__).resolve().parents[1]
_PUNCT_STRIP = re.compile(r"[।.,?!;:\"'()\[\]{}]+")
LONG_DOC_TEXTS = 80
LONG_DOCS = 12


def _display_path(path: Path) -> str:
    path = path.resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.name


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


@dataclass(kw_only=True)
class EvaluationCandidate(Candidate):
    target: str
    memory_spec: dict[str, str]
    native: Tokenizer | None = None
    hf_json: Callable[[], str] | None = None


@dataclass(frozen=True)
class RetrievalCase:
    query: str
    target_idx: int


def _peak_rss_mib() -> float:
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS and KiB on Linux.
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def _eval_candidate(
    base: Candidate,
    *,
    target: str,
    memory_spec: dict[str, str],
    native: Tokenizer | None = None,
    hf_json: Callable[[], str] | None = None,
) -> EvaluationCandidate:
    base_fields = {f.name: getattr(base, f.name) for f in fields(Candidate)}
    return EvaluationCandidate(
        **base_fields,
        target=target,
        memory_spec=memory_spec,
        native=native,
        hf_json=hf_json,
    )


def _measure_memory_worker(spec: dict[str, Any], sample_texts: list[str]) -> dict[str, float]:
    # Pre-import the native library before sampling baseline ru_maxrss so module
    # import pages are not charged to model load_delta_mib. Because ru_maxrss is
    # a process-lifetime high-water mark, deltas capture only increases above the
    # prior peak, not transient allocations or memory freed after load.
    kind = spec["kind"]
    if kind == "sentencepiece":
        import sentencepiece as spm
    elif kind == "tiktoken":
        import tiktoken
    elif kind == "hf":
        from tokenizers import Tokenizer as HFTokenizer

    baseline = _peak_rss_mib()
    if kind == "banglatok_bundled":
        tok = Tokenizer.from_pretrained(spec["target"])
        encode_batch = lambda xs: tok.encode_batch(xs, num_threads=1)  # noqa: E731
    elif kind == "banglatok_path":
        tok = Tokenizer(spec["target"])
        encode_batch = lambda xs: tok.encode_batch(xs, num_threads=1)  # noqa: E731
    elif kind == "sentencepiece":
        sp = spm.SentencePieceProcessor(model_file=spec["target"])
        encode_batch = lambda xs: sp.encode(xs, out_type=int, num_threads=1)  # noqa: E731
    elif kind == "tiktoken":
        enc = tiktoken.get_encoding(spec["target"])
        encode_batch = lambda xs: enc.encode_batch(xs, disallowed_special=(), num_threads=1)  # noqa: E731
    elif kind == "hf":
        hf_tok = HFTokenizer.from_file(spec["tokenizer_json"])
        encode_batch = lambda xs: [r.ids for r in hf_tok.encode_batch(xs, add_special_tokens=False)]  # noqa: E731
    else:
        raise ValueError(f"unknown memory probe kind: {kind!r}")

    after_load = _peak_rss_mib()
    for i in range(0, len(sample_texts), 64):
        encode_batch(sample_texts[i : i + 64])
    after_encode = _peak_rss_mib()
    return {
        "baseline_rss_mib": round(baseline, 2),
        "after_load_rss_mib": round(after_load, 2),
        "peak_rss_mib": round(after_encode, 2),
        "load_delta_mib": round(max(0.0, after_load - baseline), 2),
        "peak_growth_during_encode_mib": round(max(0.0, after_encode - after_load), 2),
    }


def measure_memory(
    engines: list[EvaluationCandidate],
    sample_texts: list[str],
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    env = {**os.environ, "TOKENIZERS_PARALLELISM": "false", "RAYON_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory() as tmp:
        sample_path = Path(tmp) / "sample.json"
        sample_path.write_text(json.dumps(sample_texts, ensure_ascii=False), encoding="utf-8")
        for i, engine in enumerate(engines):
            spec = engine.memory_spec
            if engine.hf_json is not None:
                tokenizer_json = Path(tmp) / f"{i}-tokenizer.json"
                tokenizer_json.write_text(engine.hf_json(), encoding="utf-8")
                spec = {**spec, "tokenizer_json": str(tokenizer_json)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_mem-worker",
                    json.dumps(spec),
                    str(sample_path),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            results[engine.name] = json.loads(proc.stdout.strip().splitlines()[-1])
    return results


def measure_speed(
    engines: list[EvaluationCandidate],
    short_texts: list[str],
    long_docs: list[str],
    repeats: int,
    batch_size: int,
) -> dict[str, dict[str, float]]:
    batches = [short_texts[i : i + batch_size] for i in range(0, len(short_texts), batch_size)]
    short_bytes = sum(len(t.encode()) for t in short_texts)
    long_bytes = sum(len(t.encode()) for t in long_docs)
    for e in engines:
        e.batch(short_texts[:batch_size])
        for t in short_texts[: min(32, len(short_texts))]:
            e.encode(t)
        if long_docs:
            e.encode(long_docs[0])

    def make_runner(engine: EvaluationCandidate) -> Callable[[str], None]:
        def run(mode: str) -> None:
            if mode == "single":
                for t in short_texts:
                    engine.encode(t)
            elif mode == "batch":
                for b in batches:
                    engine.batch(b)
            else:
                for d in long_docs:
                    engine.encode(d)

        return run

    samples = benchmark_modes(
        [e.name for e in engines],
        {e.name: make_runner(e) for e in engines},
        ["single", "batch", "long_single"],
        repeats,
    )

    out: dict[str, dict[str, float]] = {}
    for e in engines:
        s_med = statistics.median(samples[e.name]["single"])
        b_med = statistics.median(samples[e.name]["batch"])
        l_med = statistics.median(samples[e.name]["long_single"])
        out[e.name] = {
            "short_single_MB_per_s": round(short_bytes / 1e6 / s_med, 2),
            f"short_batch{batch_size}_MB_per_s": round(short_bytes / 1e6 / b_med, 2),
            "long_single_MB_per_s": round(long_bytes / 1e6 / l_med, 2) if long_bytes else 0.0,
            "short_single_ms": round(s_med * 1000, 2),
            f"short_batch{batch_size}_ms": round(b_med * 1000, 2),
            "long_single_ms": round(l_med * 1000, 2),
        }
    return out


def _query_from_passage_end(words: list[str]) -> str:
    return " " + normalize(_PUNCT_STRIP.sub(" ", " ".join(words[-4:])))


def _build_passage_retrieval_cases(
    texts: list[str], *, max_docs: int = 500, max_queries: int = 120, seed: int = SEED
) -> tuple[list[str], list[RetrievalCase]]:
    eligible = [t for t in texts if len(t.split()) >= 10]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    docs = eligible[:max_docs]
    cases: list[RetrievalCase] = []
    for idx, doc in enumerate(docs):
        if len(cases) >= max_queries:
            break
        query = _query_from_passage_end(doc.split())
        if len(query.split()) >= 3:
            cases.append(RetrievalCase(query=query, target_idx=idx))
    return docs, cases


def _expected_rank_metrics(above: int, tied: int) -> tuple[float, float, float]:
    top10 = range(above + 1, min(above + tied + 1, 10) + 1)
    reciprocal_rank_at_10 = sum(1.0 / r for r in top10) / (tied + 1)
    recall_at_1 = (above == 0) / (tied + 1)
    recall_at_10 = len(top10) / (tied + 1)
    return reciprocal_rank_at_10, recall_at_1, recall_at_10


def _bm25_eval(
    engine: Candidate,
    docs: list[str],
    cases: list[RetrievalCase],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, float]:
    if not docs or not cases:
        return {"queries": 0, "mrr_at_10": 0.0, "recall_at_1": 0.0, "recall_at_10": 0.0}
    doc_tokens = engine.batch(docs)
    n_docs = len(doc_tokens)
    doc_lens = [len(t) for t in doc_tokens]
    avgdl = sum(doc_lens) / n_docs if n_docs else 1.0

    df: Counter[int] = Counter()
    postings: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for d_idx, toks in enumerate(doc_tokens):
        tf = Counter(toks)
        for tid, freq in tf.items():
            df[tid] += 1
            postings[tid].append((d_idx, freq))

    idf = {tid: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for tid, freq in df.items()}
    query_tokens = engine.batch([c.query for c in cases])

    mrr_sum = 0.0
    r1 = 0.0
    r10 = 0.0
    for case, q_toks in zip(cases, query_tokens, strict=True):
        scores: dict[int, float] = defaultdict(float)
        for tid in set(q_toks):
            if tid not in postings:
                continue
            w = idf[tid]
            for d_idx, tf in postings[tid]:
                dl = doc_lens[d_idx]
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[d_idx] += w * (tf * (k1 + 1.0)) / denom
        target = scores.get(case.target_idx, 0.0)
        above = sum(s > target for s in scores.values())
        tied = sum(s == target for s in scores.values()) - 1
        if target == 0.0:
            tied += n_docs - len(scores)
        reciprocal_rank_at_10, recall_at_1, recall_at_10 = _expected_rank_metrics(above, tied)
        mrr_sum += reciprocal_rank_at_10
        r1 += recall_at_1
        r10 += recall_at_10

    n_q = len(cases)
    return {
        "queries": n_q,
        "mrr_at_10": round(mrr_sum / n_q, 4),
        "recall_at_1": round(r1 / n_q, 4),
        "recall_at_10": round(r10 / n_q, 4),
    }


def check_hf_parity(
    model_specs: dict[str, Tokenizer], sample_texts: list[str]
) -> dict[str, dict[str, Any]]:
    try:
        from tokenizers import Tokenizer as HFTokenizer
    except ImportError as err:
        return {
            name: {
                "status": "not_checked",
                "exportable": None,
                "checked": 0,
                "mismatches": None,
                "error": f"tokenizers unavailable: {err}",
            }
            for name in model_specs
        }
    report: dict[str, dict[str, Any]] = {}
    for name, tok in model_specs.items():
        with tempfile.TemporaryDirectory() as tmp:
            exportable = False
            checked = mismatches = 0
            first_mismatch = None
            try:
                tok.save_huggingface(tmp)
                hf = HFTokenizer.from_file(str(Path(tmp) / "tokenizer.json"))
                exportable = True
                hf.encode_special_tokens = True
                for i, text in enumerate(sample_texts):
                    if tok.encode(text) != hf.encode(text, add_special_tokens=False).ids:
                        if first_mismatch is None:
                            first_mismatch = {"index": i, "text_preview": text[:160]}
                        mismatches += 1
                    checked += 1
            except Exception as err:
                # The tokenizers bindings can raise plain Exception on load or encode.
                status, error = "failed", f"{type(err).__name__}: {err}"
            else:
                status = "failed" if mismatches else "passed" if checked else "not_checked"
                error = None
            report[name] = {
                "status": status,
                "exportable": exportable,
                "checked": checked,
                "mismatches": mismatches if checked else None,
                "first_mismatch": first_mismatch,
                "error": error,
            }
    return report


def _speed_wins(
    result: dict[str, Any], baseline_name: str, external: set[str]
) -> list[dict[str, Any]]:
    wins: list[dict[str, Any]] = []
    speed = result["speed"]
    base_speed = speed[baseline_name]
    for metric in (key for key in base_speed if key.endswith("_MB_per_s")):
        best_ext = max(
            (n for n in speed if n in external),
            key=lambda n: speed[n][metric],
            default=None,
        )
        if best_ext and speed[best_ext][metric] > base_speed[metric]:
            wins.append(
                {
                    "axis": "speed",
                    "metric": metric,
                    "winner": best_ext,
                    "winner_value": speed[best_ext][metric],
                    "baseline_value": base_speed[metric],
                }
            )
    return wins


def _compression_wins(
    result: dict[str, Any], baseline_name: str, external: set[str]
) -> list[dict[str, Any]]:
    wins: list[dict[str, Any]] = []
    comp = result["compression"]
    base_comp = comp[baseline_name]
    for bucket, base_q in base_comp.items():
        ext_names = [n for n in comp if n in external and bucket in comp[n]]
        for scope, lossless_only in (("lossless", True), ("all (incl. lossy)", False)):
            eligible = [
                n
                for n in ext_names
                if not lossless_only or comp[n][bucket]["round_trip_percent"] >= 99.999
            ]
            if not eligible:
                continue
            best = min(eligible, key=lambda n: comp[n][bucket]["tokens_per_word"])
            if comp[best][bucket]["tokens_per_word"] < base_q["tokens_per_word"]:
                wins.append(
                    {
                        "axis": f"compression ({scope})",
                        "metric": f"{bucket} tokens/word",
                        "winner": best,
                        "winner_value": round(comp[best][bucket]["tokens_per_word"], 4),
                        "baseline_value": round(base_q["tokens_per_word"], 4),
                        "winner_round_trip_pct": round(comp[best][bucket]["round_trip_percent"], 2),
                    }
                )
    return wins


def _memory_wins(
    result: dict[str, Any], baseline_name: str, external: set[str]
) -> list[dict[str, Any]]:
    wins: list[dict[str, Any]] = []
    mem = result.get("memory", {})
    if baseline_name not in mem:
        return wins
    for metric in ("load_delta_mib", "peak_rss_mib"):
        ext_names = [n for n in mem if n in external]
        if not ext_names:
            continue
        best = min(ext_names, key=lambda n: mem[n][metric])
        if mem[best][metric] < mem[baseline_name][metric]:
            wins.append(
                {
                    "axis": "memory",
                    "metric": metric,
                    "winner": best,
                    "winner_value": mem[best][metric],
                    "baseline_value": mem[baseline_name][metric],
                }
            )
    return wins


def _retrieval_wins(
    result: dict[str, Any], baseline_name: str, external: set[str]
) -> list[dict[str, Any]]:
    wins: list[dict[str, Any]] = []
    ret = result.get("retrieval", {})
    if baseline_name not in ret:
        return wins
    for bucket, base_r in ret[baseline_name].items():
        ext_names = [n for n in ret if n in external and bucket in ret[n]]
        if not ext_names:
            continue
        best = max(ext_names, key=lambda n: ret[n][bucket]["mrr_at_10"])
        if ret[best][bucket]["mrr_at_10"] > base_r["mrr_at_10"]:
            wins.append(
                {
                    "axis": "retrieval (subword BM25)",
                    "metric": f"{bucket} MRR@10",
                    "winner": best,
                    "winner_value": ret[best][bucket]["mrr_at_10"],
                    "baseline_value": base_r["mrr_at_10"],
                    "winner_vocab": result["candidates"][best]["vocab_size"],
                }
            )
    return wins


def find_external_wins(result: dict[str, Any], baseline_name: str) -> list[dict[str, Any]]:
    external = set(result["external_contenders"])
    if not external:
        return []
    return [
        *_speed_wins(result, baseline_name, external),
        *_compression_wins(result, baseline_name, external),
        *_memory_wins(result, baseline_name, external),
        *_retrieval_wins(result, baseline_name, external),
    ]


def format_markdown(result: dict[str, Any], baseline_name: str) -> str:
    lines: list[str] = []
    lines.append(f"# Multi-axis tokenizer evaluation (baseline: `{baseline_name}`)\n")
    lines.append(
        f"Texts evaluated: {result['corpus_summary']['total_texts']:,} "
        f"({result['corpus_summary']['utf8_bytes']:,} UTF-8 bytes) across "
        + ", ".join(f"{k}={v:,}" for k, v in sorted(result["corpus_summary"]["buckets"].items()))
        + ".\n"
    )

    lines.append("## 1. Speed (single-thread MB/s, higher is better)\n")
    batch_size = result["batch_size"]
    lines.append(f"| Tokenizer | Short single | Short batch-{batch_size} | Long-doc single |")
    lines.append("|---|---:|---:|---:|")
    for name, s in result["speed"].items():
        lines.append(
            f"| {_cell(name)} | {s['short_single_MB_per_s']:.1f} | "
            f"{s[f'short_batch{batch_size}_MB_per_s']:.1f} | {s['long_single_MB_per_s']:.1f} |"
        )

    lines.append("\n## 2. Compression & fidelity by script/language (lower tok/word is better)\n")
    buckets = [b for b in result["compression"][baseline_name] if b != "all"]
    header = "| Tokenizer | Vocab | All tok/w | Round-trip | " + " | ".join(buckets) + " |"
    lines.append(header)
    lines.append("|---|---:|---:|---:|" + "---:|" * len(buckets))
    for name, comp in result["compression"].items():
        vocab = result["candidates"][name]["vocab_size"]
        row = (
            f"| {_cell(name)} | {vocab:,} | {comp['all']['tokens_per_word']:.3f} | "
            f"{comp['all']['round_trip_percent']:.2f}% | "
            + " | ".join(f"{comp[b]['tokens_per_word']:.3f}" for b in buckets)
            + " |"
        )
        lines.append(row)

    if result.get("memory"):
        lines.append("\n## 3. Memory (isolated subprocess peak RSS, lower MiB is better)\n")
        lines.append(
            "Note: native libraries are pre-imported before sampling baseline `ru_maxrss`; "
            "because `ru_maxrss` is a process-lifetime high-water mark, deltas show only "
            "increases above the prior peak.\n"
        )
        lines.append("| Tokenizer | Load delta (MiB) | Peak RSS (MiB) |")
        lines.append("|---|---:|---:|")
        for name, m in result["memory"].items():
            lines.append(f"| {_cell(name)} | {m['load_delta_mib']:.1f} | {m['peak_rss_mib']:.1f} |")

    if result.get("retrieval"):
        ret_buckets = list(result["retrieval"][baseline_name].keys())
        lines.append(
            "\n## 4. Subword BM25 lexical retrieval "
            "(unpunctuated queries, MRR@10, higher is better)\n"
        )
        lines.append("| Tokenizer | " + " | ".join(ret_buckets) + " |")
        lines.append("|---|" + "---:|" * len(ret_buckets))
        for name, r in result["retrieval"].items():
            lines.append(
                f"| {_cell(name)} | "
                + " | ".join(f"{r[b]['mrr_at_10']:.4f}" for b in ret_buckets)
                + " |"
            )

    gate = result["hf_parity_status"].replace("_", " ")
    lines.append(f"\n## Hugging Face export parity gate: {gate}\n")
    lines.append("| Model | Status | Exportable | Checked | Mismatches | Detail |")
    lines.append("|---|---|---|---:|---:|---|")
    for name, p in result["hf_parity"].items():
        mm = "n/a" if p["mismatches"] is None else str(p["mismatches"])
        detail = p.get("error") or ""
        if first := p.get("first_mismatch"):
            example = f"First mismatch at sample {first['index']}: {first['text_preview']!r}"
            detail = f"{detail}; {example}" if detail else example
        detail = _cell(detail)
        exportable = {True: "yes", False: "no", None: "unknown"}[p["exportable"]]
        status = p["status"].replace("_", " ")
        lines.append(
            f"| {_cell(name)} | {status} | {exportable} | {p['checked']:,} | {mm} | {detail} |"
        )

    lines.append(f"\n## Where another external tokenizer beats `{baseline_name}`\n")
    wins = result["external_wins"]
    if not result["external_contenders"]:
        lines.append("No external tokenizers were compared.")
    elif not wins:
        lines.append("No external tokenizer beat the baseline on any measured axis.")
    else:
        for w in wins:
            extra = (
                f" (round-trip {w['winner_round_trip_pct']}%)"
                if "winner_round_trip_pct" in w
                else ""
            )
            lines.append(
                f"- **{w['axis']} — {w['metric']}**: `{w['winner']}` "
                f"({w['winner_value']}) beats `{baseline_name}` ({w['baseline_value']}){extra}."
            )
    if result.get("skipped"):
        lines.append("\n## Skipped contenders\n")
        for item in result["skipped"]:
            lines.append(f"- `{_cell(item['name'])}`: {_cell(item['reason'])}")
    return "\n".join(lines) + "\n"


def _load_fresh_sources(
    test_path: Path | None,
    reviews_path: Path | None,
    review_offset: int,
    review_limit: int,
    per_bucket_cap: int,
) -> list[tuple[str, str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    if test_path and test_path.exists():
        for bucket, text in load_validation(test_path):
            grouped[bucket].append(text)
    if reviews_path and reviews_path.exists() and review_limit > 0:
        all_rev = load_reviews(reviews_path, review_offset + review_limit)
        fresh_rev = all_rev[review_offset:]
        for script_bucket, text in fresh_rev:
            if script_bucket == "mixed script":
                grouped["mixed-script"].append(text)
            elif script_bucket == "bengali script":
                grouped["bangla-reviews"].append(text)
            else:
                grouped["latin-reviews"].append(text)

    rng = random.Random(SEED)
    corpus: list[tuple[str, str]] = []
    for bucket in sorted(grouped):
        items = list(dict.fromkeys(grouped[bucket]))
        rng.shuffle(items)
        for text in items[:per_bucket_cap]:
            corpus.append((bucket, text))
    return corpus


def load_candidates_resilient(
    hf_cache: Path,
    sentencepiece_models: list[Path],
    model_paths: list[Path],
    native_only: bool,
    skipped: list[dict[str, str]] | None = None,
) -> list[EvaluationCandidate]:
    result: list[EvaluationCandidate] = []
    if skipped is None:
        skipped = []
    for name in sorted(available_models(), key=lambda n: n != DEFAULT_MODEL):
        ours = Tokenizer.from_pretrained(name)
        base = build_banglatok_candidate(
            f"banglatok {name}", "bundled", ours, "banglatok bundled model"
        )
        result.append(
            _eval_candidate(
                base,
                target=name,
                memory_spec={"kind": "banglatok_bundled", "target": name},
                native=ours,
            )
        )
    for path in model_paths:
        native = Tokenizer(path)
        base = build_banglatok_candidate(
            f"banglatok candidate: {path.name}",
            f"{path.name} sha256 {sha256(path)}",
            native,
            "banglatok candidate model",
        )
        result.append(
            _eval_candidate(
                base,
                target=_display_path(path),
                memory_spec={"kind": "banglatok_path", "target": str(path.resolve())},
                native=native,
            )
        )
    if native_only:
        return result

    if sentencepiece_models:
        try:
            import sentencepiece as spm
        except ImportError as err:
            for path in sentencepiece_models:
                skipped.append({"name": path.name, "reason": f"ImportError: {err}"})
        else:
            for path in sentencepiece_models:
                try:
                    base = build_sentencepiece_candidate(path, spm, include_training_note=False)
                except Exception as err:
                    skipped.append({"name": path.name, "reason": f"{type(err).__name__}: {err}"})
                    print(f"skipping SentencePiece {path.name}: {err}", file=sys.stderr)
                    continue
                result.append(
                    _eval_candidate(
                        base,
                        target=_display_path(path),
                        memory_spec={"kind": "sentencepiece", "target": str(path.resolve())},
                    )
                )

    try:
        import tiktoken
    except ImportError as err:
        for name in ("o200k_base", "cl100k_base"):
            skipped.append({"name": f"tiktoken {name}", "reason": f"ImportError: {err}"})
    else:
        for name in ("o200k_base", "cl100k_base"):
            try:
                base = build_tiktoken_candidate(name, tiktoken, ordinary=False)
            except Exception as err:
                skipped.append(
                    {"name": f"tiktoken {name}", "reason": f"{type(err).__name__}: {err}"}
                )
                print(f"skipping tiktoken {name}: {err}", file=sys.stderr)
                continue
            result.append(
                _eval_candidate(
                    base,
                    target=name,
                    memory_spec={"kind": "tiktoken", "target": name},
                )
            )

    try:
        from transformers import AutoTokenizer
    except ImportError as err:
        for label, repo in HF_MODELS:
            skipped.append({"name": label, "source": repo, "reason": f"ImportError: {err}"})
    else:
        for label, repo in HF_MODELS:
            try:
                base, backend = build_hf_candidate(
                    label, repo, hf_cache, AutoTokenizer, local_files_only=True
                )
            except Exception as err:
                skipped.append(
                    {"name": label, "source": repo, "reason": f"{type(err).__name__}: {err}"}
                )
                print(f"skipping HF {label} ({repo}): {err}", file=sys.stderr)
                continue
            result.append(
                _eval_candidate(
                    base,
                    target=repo,
                    memory_spec={"kind": "hf"},
                    hf_json=backend.to_str,  # type: ignore[attr-defined]
                )
            )

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument(
        "--reviews", type=Path, default=Path("data/raw/banglishrev/reviews-v1-head64m.json")
    )
    parser.add_argument("--review-offset", type=int, default=10000)
    parser.add_argument("--review-limit", type=int, default=5000)
    parser.add_argument("--per-bucket-cap", type=int, default=1500)
    parser.add_argument("--sentencepiece", type=Path, action="append", default=[])
    parser.add_argument("--model", type=Path, action="append", default=[])
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--hf-cache", type=Path, default=Path("models/hf-cache"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu-model", default=platform.processor() or "unknown CPU")
    parser.add_argument("--skip-memory", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--_mem-worker", nargs=2, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._mem_worker is not None:
        spec = json.loads(args._mem_worker[0])
        sample = json.loads(Path(args._mem_worker[1]).read_text(encoding="utf-8"))
        print(json.dumps(_measure_memory_worker(spec, sample)))
        return 0

    if (
        os.environ.get("TOKENIZERS_PARALLELISM") != "false"
        or os.environ.get("RAYON_NUM_THREADS") != "1"
    ):
        parser.error(
            "set TOKENIZERS_PARALLELISM=false and RAYON_NUM_THREADS=1 for single-thread timing"
        )

    corpus = _load_fresh_sources(
        args.test_jsonl, args.reviews, args.review_offset, args.review_limit, args.per_bucket_cap
    )
    if not corpus:
        parser.error("no fresh evaluation texts found")

    skipped: list[dict[str, str]] = []
    engines = load_candidates_resilient(
        args.hf_cache, args.sentencepiece, args.model, args.native_only, skipped=skipped
    )
    duplicates = [name for name, count in Counter(e.name for e in engines).items() if count > 1]
    if duplicates:
        parser.error(f"duplicate candidate result keys: {', '.join(duplicates)}")
    texts = [t for _, t in corpus]
    by_bucket: dict[str, list[str]] = defaultdict(list)
    for b, t in corpus:
        by_bucket[b].append(t)

    mixed = random.Random(SEED).sample(texts, len(texts))
    long_docs = [
        " ".join(mixed[i * LONG_DOC_TEXTS : (i + 1) * LONG_DOC_TEXTS])
        for i in range(min(LONG_DOCS, len(mixed) // LONG_DOC_TEXTS))
    ]

    speed = measure_speed(engines, texts, long_docs, args.repeats, args.batch_size)
    compression = {e.name: quality_by_bucket(e, corpus) for e in engines}

    memory: dict[str, dict[str, float]] = {}
    if not args.skip_memory:
        memory = measure_memory(engines, mixed[:1000])

    retrieval_tasks = {
        b: _build_passage_retrieval_cases(grp, seed=SEED + idx)
        for idx, (b, grp) in enumerate(sorted(by_bucket.items()))
    }
    retrieval = {
        e.name: {
            b: _bm25_eval(e, docs, cases) for b, (docs, cases) in retrieval_tasks.items() if cases
        }
        for e in engines
    }

    bt_models = {e.name: e.native for e in engines if e.native is not None}
    try:
        hf_parity = check_hf_parity(bt_models, texts + list(STRESS_TEXTS))
    finally:
        for tok in bt_models.values():
            tok.close()
    statuses = {p["status"] for p in hf_parity.values()}
    if "failed" in statuses:
        parity_status = "failed"
    elif statuses == {"passed"}:
        parity_status = "passed"
    else:
        parity_status = "not_checked"

    baseline_name = f"banglatok {DEFAULT_MODEL}"
    result: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": args.cpu_model,
        "packages": installed_versions(
            ["banglatok", "sentencepiece", "tiktoken", "tokenizers", "transformers"]
        ),
        "harness_sha256": sha256(Path(__file__)),
        "baseline": baseline_name,
        "seed": SEED,
        "repeats": args.repeats,
        "batch_size": args.batch_size,
        "review_offset": args.review_offset,
        "review_limit": args.review_limit,
        "per_bucket_cap": args.per_bucket_cap,
        "corpus_summary": {
            "total_texts": len(texts),
            "utf8_bytes": sum(len(t.encode()) for t in texts),
            "ordered_text_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
            "buckets": {b: len(g) for b, g in sorted(by_bucket.items())},
            "long_docs": len(long_docs),
            "long_docs_utf8_bytes": sum(len(d.encode()) for d in long_docs),
        },
        "candidates": {
            e.name: {
                "kind": e.memory_spec["kind"],
                "target": e.target,
                "source": e.source,
                "vocab_size": e.vocab_size,
                "note": e.note,
            }
            for e in engines
        },
        "speed": speed,
        "compression": compression,
        "memory": memory,
        "retrieval": retrieval,
        "hf_parity": hf_parity,
        "hf_parity_status": parity_status,
        "external_contenders": [e.name for e in engines if e.native is None],
        "skipped": skipped,
    }
    result["external_wins"] = find_external_wins(result, baseline_name)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    print(format_markdown(result, baseline_name))
    return 0 if parity_status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
