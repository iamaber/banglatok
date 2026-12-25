"""Draw the README benchmark chart from compare_popular.py or evaluate_axes.py JSON.

Writes a standalone SVG with no plotting dependency, in a light or dark theme:

    python benchmarks/plot_comparison.py \
        benchmarks/results/multi-axis-evaluation.json assets/benchmark.svg
    python benchmarks/plot_comparison.py --theme dark \
        benchmarks/results/multi-axis-evaluation.json assets/benchmark-dark.svg
"""

import argparse
import json
from html import escape
from pathlib import Path

CORPUS = "Unseen-source BanglishRev reviews"
ROWS = [
    ("banglatok bn-bpe-58k", "banglatok bn-bpe-58k"),
    ("banglatok bn-bpe-28k", "banglatok bn-bpe-28k"),
    (
        "SentencePiece Unigram 57,925, original training data",
        "SentencePiece Unigram, original data",
    ),
    ("tiktoken o200k_base", "tiktoken o200k_base (GPT-4o)"),
    ("MuRIL (Google)", "MuRIL"),
    ("BanglaBERT (csebuetnlp)", "BanglaBERT"),
    ("XLM-R / mE5 / BGE-M3", "XLM-R / mE5 / BGE-M3"),
    ("Qwen3", "Qwen3"),
]
MULTI_AXIS_ROWS = [
    ("banglatok bn-bpe-58k", "banglatok bn-bpe-58k"),
    ("banglatok bn-bpe-28k", "banglatok bn-bpe-28k"),
    ("SentencePiece Unigram 57,925", "SentencePiece Unigram 58k"),
    ("tiktoken o200k_base", "tiktoken o200k_base (GPT-4o)"),
    ("MuRIL (Google)", "MuRIL"),
    ("BanglaBERT (csebuetnlp)", "BanglaBERT"),
    ("XLM-R / mE5 / BGE-M3", "XLM-R / mE5 / BGE-M3"),
    ("Qwen3", "Qwen3"),
]
LABEL_WIDTH = 290
PANEL_WIDTH = 280
GAP = 50
TOP = 72
ROW = 34
BAR = 22
THEMES = {
    "light": {
        "text": "#1f2328",
        "note": "#59636e",
        "ours": "#0969da",
        "other": "#afb8c1",
        "background": "#ffffff",
        "border": "#d1d9e0",
    },
    "dark": {
        "text": "#f0f6fc",
        "note": "#9198a1",
        "ours": "#4493f8",
        "other": "#3d444d",
        "background": "#0d1117",
        "border": "#3d444d",
    },
}


def panel(x: float, title: str, values: list[float], digits: int) -> list[str]:
    largest = max(values)
    parts = [f'<text class="title" x="{x}" y="{TOP - 24}">{escape(title)}</text>']
    for i, value in enumerate(values):
        y = TOP + i * ROW
        width = PANEL_WIDTH * value / largest
        kind = "ours" if i < 2 else "other"
        parts.append(
            f'<rect class="{kind}" x="{x}" y="{y}" width="{width:.1f}" height="{BAR}" rx="4"/>'
        )
        parts.append(
            f'<text class="value" x="{x + width + 8:.1f}" y="{y + BAR - 6}">'
            f"{value:.{digits}f}</text>"
        )
    return parts


def chart(result: dict, theme: str = "light") -> str:
    colors = THEMES[theme]
    if "corpora" in result:
        rows = ROWS
        candidates = result["corpora"][CORPUS]["candidates"]
        tokens = [candidates[name]["quality"]["all"]["tokens_per_word"] for name, _ in rows]
        speed = [candidates[name]["speed"]["single_MB_per_second"] for name, _ in rows]
        reviews = result["corpora"][CORPUS]["records"]
        cpu = result.get("cpu_model") or "unknown CPU"
        footer = (
            f"{reviews:,} unseen BanglishRev reviews, {cpu}, Python {result['python']}."
            " Source: benchmarks/POPULAR_COMPARISON.md"
        )
    else:
        rows = MULTI_AXIS_ROWS
        tokens = [result["compression"][name]["all"]["tokens_per_word"] for name, _ in rows]
        speed = [result["speed"][name]["short_single_MB_per_s"] for name, _ in rows]
        total = result["corpus_summary"]["total_texts"]
        cpu = result.get("cpu_model") or "unknown CPU"
        footer = (
            f"{total:,} held-out texts (Bangla, Banglish, English, mixed), {cpu},"
            f" Python {result['python']}. Source: benchmarks/results/multi-axis-evaluation.json"
        )
    left = LABEL_WIDTH
    right = left + PANEL_WIDTH + GAP + 40
    width = right + PANEL_WIDTH + 76
    height = TOP + len(rows) * ROW + 40
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"'
        f' viewBox="0 0 {width} {height}" role="img"'
        ' aria-label="Tokens per word and single-thread speed of banglatok and other tokenizers">',
        "<style>",
        "text { font: 15px -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;"
        f" fill: {colors['text']}; }}",
        ".title { font-size: 16px; font-weight: 600; } .value { font-weight: 600; }",
        f".note {{ font-size: 12px; fill: {colors['note']}; }}",
        f".ours {{ fill: {colors['ours']}; }} .other {{ fill: {colors['other']}; }}",
        "</style>",
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10"'
        f' fill="{colors["background"]}" stroke="{colors["border"]}"/>',
    ]
    for i, (_, label) in enumerate(rows):
        y = TOP + i * ROW + BAR - 6
        weight = ' font-weight="600"' if i < 2 else ""
        parts.append(
            f'<text x="{left - 12}" y="{y}" text-anchor="end"{weight}>{escape(label)}</text>'
        )
    parts += panel(left, "Tokens per word (↓ lower is better)", tokens, 2)
    parts += panel(right, "MB/s on one thread (↑ higher is better)", speed, 1)
    parts.append(f'<text class="note" x="24" y="{height - 14}">{escape(footer)}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--theme", choices=sorted(THEMES), default="light")
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding="utf-8"))
    args.output.write_text(chart(result, args.theme))


if __name__ == "__main__":
    main()
