"""Benchmark the bundled tokenizers and optional competitors on a shared text sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import banglatok

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_popular as cp  # noqa: E402

PREFIX_SIZE = 64 * 1024 * 1024
PREFIX_SHA256 = "553b8e1eab436e71fb29d7159acf508f0ddc34778f6eab8a9d710ba655497f72"
SAMPLE_SHA256 = "f951d9ade8c55128c8d9436c78773a070e4416fe24fd80a0c17291f670ba5d2b"
SMOKE = ("আমি বাংলায় কথা বলি।", "ami banglay kotha boli", "meetingটা ১০টায় 🙂", "Hello world!")
BATCH = 64


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def command(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            args, cwd=HERE, stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_quota(cgroups: str, root: Path = Path("/sys/fs/cgroup")) -> float | None:
    """Return the tightest visible quota in CPUs, including inherited limits."""
    v1 = (root / "cpu", root / "cpu,cpuacct", root / "cpuacct,cpu")
    paths = {root, *v1}
    for line in cgroups.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3 or ".." in Path(parts[2]).parts:
            continue
        if parts[1] and "cpu" not in parts[1].split(","):
            continue
        for mount in v1 if parts[1] else (root,):
            path = mount / parts[2].lstrip("/")
            while path != mount:
                paths.add(path)
                path = path.parent

    limits = []
    for path in paths:
        if not path.is_dir():
            continue
        fields = read_text(path / "cpu.max").split()
        if not fields:
            fields = [read_text(path / f"cpu.cfs_{key}_us") for key in ("quota", "period")]
        if len(fields) == 2 and all(s.isdigit() and int(s) > 0 for s in fields):
            limits.append(int(fields[0]) / int(fields[1]))
    return min(limits, default=None)


def environment() -> dict:
    system = platform.system()
    model = physical = container = quota = None
    if system == "Linux":
        cores = set()
        for block in read_text(Path("/proc/cpuinfo")).split("\n\n"):
            fields = {}
            for line in block.splitlines():
                key, _, value = line.partition(":")
                fields[key.strip()] = value.strip()
            model = model or fields.get("model name")
            if "physical id" in fields and "core id" in fields:
                cores.add((fields["physical id"], fields["core id"]))
        physical = len(cores) or None
        cgroups = read_text(Path("/proc/self/cgroup"))
        container = bool(
            Path("/.dockerenv").exists()
            or Path("/run/.containerenv").exists()
            or os.environ.get("container")
            or re.search("docker|kubepods|containerd|libpod|lxc", cgroups)
        )
        quota = cpu_quota(cgroups)
    elif system == "Darwin":
        model = command("sysctl", "-n", "machdep.cpu.brand_string")
        physical = int(command("sysctl", "-n", "hw.physicalcpu") or 0) or None
    return {
        "system": system,
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu_model": model or platform.processor() or "unknown",
        "physical_cpus": physical,
        "logical_cpus": os.cpu_count(),
        "affinity_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "container_detected": container,
        "cgroup_quota_cpus": quota,
        "python": platform.python_version(),
        "banglatok": banglatok.__version__,
        "git_commit": command("git", "rev-parse", "HEAD"),
    }


def filename(env: dict) -> str:
    slug = re.sub("[^a-z0-9]+", "-", env["cpu_model"].lower()).strip("-") or "unknown"
    return f"{env['system'].lower()}-{env['machine'].lower()}-{slug}.json"


def sample(args: argparse.Namespace, limit: int) -> tuple[dict, list[tuple[str, str]]]:
    if args.smoke:
        source = "smoke"
        raw = "\n".join(SMOKE).encode()
        rows = [(cp.script(t), banglatok.normalize(t)) for t in SMOKE]
    elif args.sample_jsonl:
        source = "jsonl"
        raw = args.sample_jsonl.read_bytes()
        rows = []
        for i, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"JSONL line {i} needs a string 'text' field")
            text = banglatok.normalize(row["text"])
            if text:
                rows.append((cp.script(text), text))
            if len(rows) == limit:
                break
    else:
        source = "BanglishRev"
        with args.reviews.open("rb") as handle:
            raw = handle.read(PREFIX_SIZE)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != PREFIX_SHA256:
            raise ValueError(f"BanglishRev prefix SHA-256 {digest} differs from {PREFIX_SHA256}")
        # Feed exactly the hashed bytes to the shared loader, even for a multi-GB input.
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "reviews-v1-head64m.json"
            prefix.write_bytes(raw)
            rows = cp.load_reviews(prefix, limit)

    if not rows:
        raise ValueError("no non-empty sample texts")
    texts = [text for _, text in rows]
    ordered = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    if source == "BanglishRev" and limit == 10_000 and ordered != SAMPLE_SHA256:
        raise ValueError(f"ordered sample SHA-256 {ordered} differs from {SAMPLE_SHA256}")
    return {
        "source": source,
        "source_bytes": len(raw),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "records": len(rows),
        "utf8_bytes": sum(len(t.encode()) for t in texts),
        "ordered_text_sha256": ordered,
    }, rows


def contenders(args: argparse.Namespace, skipped: list[dict]) -> list[cp.Candidate]:
    engines = cp.candidates(args.hf_cache, [], [], native_only=True)
    if args.native_only:
        return engines

    def attempt(name, build, *params):
        try:
            candidate = build(*params)
            candidate.decode(candidate.encode(SMOKE[0]))
            candidate.batch(list(SMOKE))
        except Exception as err:
            skipped.append({"name": name, "reason": f"{type(err).__name__}: {err}"})
            return None
        engines.append(candidate)
        return candidate

    def tiktoken_engine(name):
        import tiktoken

        return cp.build_tiktoken_candidate(name, tiktoken, ordinary=False)

    def hf_engine(label, repo):
        from transformers import AutoTokenizer

        return cp.build_hf_candidate(label, repo, args.hf_cache, AutoTokenizer)[0]

    def sentencepiece_engine(path):
        import sentencepiece

        return cp.build_sentencepiece_candidate(path, sentencepiece, include_training_note=False)

    def bnlp_engine(sp):
        from bnlp import SentencepieceTokenizer

        if sp is None:
            raise ValueError("requires the BNLP SentencePiece model (--bnlp-model)")
        tok = SentencepieceTokenizer(model_path=str(args.bnlp_model))
        return replace(
            sp,
            name="bnlp_toolkit SentencepieceTokenizer",
            encode=tok.text2id,
            batch=lambda texts: [tok.text2id(t) for t in texts],
            decode=tok.id2text,
            note="BNLP wrapper, serial loop for batches",
        )

    for name in ("o200k_base", "cl100k_base"):
        attempt(f"tiktoken {name}", tiktoken_engine, name)
    for label, repo in cp.HF_MODELS:
        attempt(label, hf_engine, label, repo)
    sp = attempt("BNLP SentencePiece", sentencepiece_engine, args.bnlp_model)
    attempt("bnlp_toolkit", bnlp_engine, sp)
    for path in args.sentencepiece:
        attempt(path.name, sentencepiece_engine, path)
    if len({engine.name for engine in engines}) != len(engines):
        raise ValueError("duplicate candidate names, check --sentencepiece paths")
    return engines


def markdown(report: dict) -> str:
    env, corpus = report["environment"], report["corpus"]
    lines = [
        f"# {env['cpu_model']} · {env['system']} {env['kernel']} {env['machine']}",
        "",
        f"Python {env['python']} · banglatok {env['banglatok']} · "
        f"checkout `{env['git_commit'] or 'unknown'}`",
        "",
        f"Physical cores {env['physical_cpus'] or 'unknown'} · "
        f"logical CPUs {env['logical_cpus']} · affinity {env['affinity_cpus'] or 'unknown'} · "
        f"container detected {env['container_detected'] if env['system'] == 'Linux' else 'n/a'} · "
        f"cgroup CPU quota {env['cgroup_quota_cpus'] or 'none detected'}",
        "",
        f"{corpus['source']} · {corpus['records']:,} texts · {corpus['utf8_bytes']:,} UTF-8 bytes "
        + (
            "· offline test only"
            if report["mode"] == "smoke"
            else f"· {report['mode']} · median of {report['repeats']} passes"
        ),
        "",
        f"- Source SHA-256 `{corpus['source_sha256']}`",
        f"- Ordered text SHA-256 `{corpus['ordered_text_sha256']}`",
        "",
        f"| Tokenizer | Single MB/s (1T) | Batch {BATCH} MB/s (1T) | Tokens/word | Round trip |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in report["candidates"].items():
        speed, quality = result["speed"], result["quality"]["all"]
        name = name.replace("|", "\\|")
        lines.append(
            f"| {name} | {speed['single_MB_per_second']:.2f} | "
            f"{speed['batch_MB_per_second']:.2f} | {quality['tokens_per_word']:.3f} | "
            f"{quality['round_trip_percent']:.2f}% |"
        )
    for name, result in report["all_core_batch"].items():
        lines.append(
            f"\n{name} with {result['threads']} threads and batches of {result['batch_size']} "
            f"reached {result['MB_per_second']:.2f} MB/s."
        )
    if report["skipped"]:
        lines.append("\n## Skipped contenders\n")
        for item in report["skipped"]:
            lines.append(f"- {item['name']} — {' '.join(item['reason'].split())}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reviews", type=Path, help="reviews v1.json or its first 64 MiB")
    source.add_argument("--sample-jsonl", type=Path, help="one object with a text field per line")
    source.add_argument("--smoke", action="store_true", help="offline built-in native check")
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--native-only", action="store_true", help="skip external tokenizers")
    cache = Path.home() / ".cache" / "banglatok"
    parser.add_argument("--hf-cache", type=Path, default=cache / "hf")
    parser.add_argument("--bnlp-model", type=Path, default=cache / "bnlp.model")
    parser.add_argument("--sentencepiece", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, help="new .json file (also writes adjacent .md)")
    args = parser.parse_args()
    if args.smoke:
        args.native_only = True
        args.mode = "smoke"
    if not (args.smoke or args.sample_jsonl or args.reviews):
        args.reviews = HERE.parent / "data/raw/banglishrev/reviews-v1-head64m.json"

    os.environ.update(TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1")
    env = environment()
    output = args.output or HERE / "results" / filename(env)
    summary = output.with_suffix(".md")
    if output.suffix != ".json" or output.exists() or summary.exists():
        parser.error("choose a new --output ending in .json with no existing .json or .md")
    limit, repeats = {"smoke": (len(SMOKE), 1), "quick": (1000, 3), "full": (10_000, 5)}[args.mode]
    skipped: list[dict] = []
    try:
        corpus, rows = sample(args, limit)
        engines = contenders(args, skipped)
    except (OSError, ValueError) as err:
        parser.error(str(err))

    texts = [text for _, text in rows]
    speeds = cp.timings(engines, texts, repeats, BATCH)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": env,
        "packages": cp.installed_versions(
            ["banglatok", "tiktoken", "transformers", "tokenizers", "sentencepiece", "bnlp_toolkit"]
        ),
        "harness_sha256": {p.name: cp.sha256(p) for p in (Path(__file__), Path(cp.__file__))},
        "mode": args.mode,
        "native_only": args.native_only,
        "seed": cp.SEED,
        "repeats": repeats,
        "batch_size": BATCH,
        "corpus": corpus,
        "candidates": {
            engine.name: {
                "source": engine.source,
                "vocab_size": engine.vocab_size,
                "note": engine.note,
                "speed": speeds[engine.name],
                "quality": cp.quality_by_bucket(engine, rows),
            }
            for engine in engines
        },
        "all_core_batch": {} if args.smoke else cp.all_core_timings(texts, repeats, 1024),
        "skipped": skipped,
    }
    md = markdown(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with summary.open("x", encoding="utf-8") as handle:
        handle.write(md)
    print(md, end="")
    print(f"Wrote {output} and {summary}", file=sys.stderr)


if __name__ == "__main__":
    main()
