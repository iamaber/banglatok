"""Draw the runtime & training speedup chart from runtime-improvements.json.

Writes a standalone SVG with no plotting dependency, in a light or dark theme:

    python benchmarks/plot_runtime.py assets/benchmark-runtime.svg
    python benchmarks/plot_runtime.py --theme dark assets/benchmark-runtime-dark.svg
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMBINED = REPO_ROOT / "benchmarks" / "results" / "runtime-improvements.json"
DEFAULT_REPORT = REPO_ROOT / "benchmarks" / "POPULAR_COMPARISON.md"

WIDTH = 960
HEIGHT = 468

THEMES = {
    "light": {
        "text": "#1f2328",
        "muted": "#59636e",
        "bg": "#ffffff",
        "border": "#d1d9e0",
        "grid": "#e5e9ee",
        "track": "#f6f8fa",
        "pill_bg": "#eff4ff",
        "pill_text": "#0969da",
        "blue": "#0969da",
        "green": "#1a7f37",
        "purple": "#8250df",
        "amber": "#bf8700",
        "blue_soft": "#ddf4ff",
        "green_soft": "#dafbe1",
        "purple_soft": "#fbefff",
        "amber_soft": "#fff8c5",
    },
    "dark": {
        "text": "#f0f6fc",
        "muted": "#9198a1",
        "bg": "#0d1117",
        "border": "#3d444d",
        "grid": "#21262d",
        "track": "#161b22",
        "pill_bg": "#12263f",
        "pill_text": "#4493f8",
        "blue": "#4493f8",
        "green": "#3fb950",
        "purple": "#a371f7",
        "amber": "#d29922",
        "blue_soft": "#0c2d6b",
        "green_soft": "#0f3d20",
        "purple_soft": "#2d1d4f",
        "amber_soft": "#3d2e00",
    },
}


@dataclass(frozen=True)
class WinRow:
    pr: str
    title: str
    detail: str
    before: str
    after: str
    speedup: float
    note: str
    color: str


def _parse_report_row(report_text: str, pr: str, needle: str) -> tuple[str, str, float]:
    for line in report_text.splitlines():
        if f"| {pr} |" in line and needle in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 5:
                before = re.sub(r"\s*\(.*?\)", "", cells[2]).strip()
                after = re.sub(r"\s*\(.*?\)", "", cells[3]).strip()
                speedup_match = re.search(r"([\d,.]+)x", cells[4])
                if speedup_match:
                    return before, after, float(speedup_match.group(1).replace(",", ""))
    raise ValueError(f"Could not find row ({pr}, {needle!r}) in report")


def _fmt_speedup(value: float) -> str:
    if value >= 100:
        return f"{round(value):,}x"
    return f"{value:.1f}x"


def _fmt_us(value: float) -> str:
    if value >= 1000:
        return f"{value / 1000:.2f} ms"
    if value >= 100:
        return f"{value:.0f} µs"
    return f"{value:.1f} µs"


def _fmt_ms(value: float) -> str:
    if value >= 1000:
        return f"{value / 1000:.2f} s"
    if value >= 100:
        return f"{value:.1f} ms"
    if value >= 10:
        return f"{value:.1f} ms"
    if value >= 1:
        return f"{value:.2f} ms"
    if value >= 0.1:
        return f"{value:.2f} ms"
    return f"{value:.3f} ms"


def load_rows(combined_path: Path | None, report_path: Path) -> list[WinRow]:
    report_text = report_path.read_text(encoding="utf-8")
    combined = (
        json.loads(combined_path.read_text(encoding="utf-8"))
        if combined_path is not None and combined_path.exists()
        else None
    )

    if combined is not None:
        s48_base = float(combined["pr48_stream_decode"]["naive_8000_ms"]["base"]["median"])
        s48_new = float(combined["pr48_stream_decode"]["stream_8000_ms"]["merged"]["median"])
        s48_win = float(combined["pr48_stream_decode"]["window_8000_ms"]["base"]["median"])
        s48_x = s48_base / s48_new
        s48_win_x = s48_win / s48_new

        s44 = combined["pr44_small_batch_gil"]["encode_batch_9rows_1.5kb_p50_us"]
        s44_base = float(s44["base"]["median"])
        s44_new = float(s44["merged"]["median"])
        s44_x = s44_base / s44_new

        s46 = combined["pr46_incremental_normalize"]["1mb_u09df_max128_ms"]
        s46_base = float(s46["base"]["median"])
        s46_new = float(s46["merged"]["median"])
        s46_x = s46_base / s46_new

        s50 = combined["pr50_parallel_starvation"]["short_encode_p99_us"]
        s50_base = float(s50["base"]["median"])
        s50_new = float(s50["merged"]["median"])
        s50_x = s50_base / s50_new

        s53_data = combined["pr53_stage2_train"]["GOMAXPROCS_2"]["s2_zipf_1000x500_m500"]
        s53_base = float(s53_data["base"]["median"])
        s53_new = float(s53_data["merged"]["median"])
        s53_x = float(s53_data["speedup"])
        s53_real = float(
            combined["pr53_stage2_train"]["GOMAXPROCS_2"]["real_bn_w500_avg370_m500"]["speedup"]
        )
        s53_note = f"{s53_real:.1f}x real Bangla"
        s48_note = f"{s48_win_x:.1f}x vs window"
        s48_before, s48_after = _fmt_ms(s48_base), _fmt_ms(s48_new)
        s44_before, s44_after = _fmt_us(s44_base), _fmt_us(s44_new)
        s46_before, s46_after = _fmt_ms(s46_base), _fmt_ms(s46_new)
        s50_before, s50_after = _fmt_us(s50_base), _fmt_us(s50_new)
        s53_before, s53_after = _fmt_ms(s53_base), _fmt_ms(s53_new)
    else:
        s48_before, s48_after, s48_x = _parse_report_row(report_text, "#48", "8,000 tokens")
        s48_before = s48_before.split("/")[0].strip()
        s48_note = "15.7x vs window"
        s44_before, s44_after, s44_x = _parse_report_row(
            report_text, "#44", "encode_batch` (9 rows"
        )
        s44_before = s44_before.replace(",", "")
        s46_before, s46_after, s46_x = _parse_report_row(report_text, "#46", "U+09DF")
        s50_before, s50_after, s50_x = _parse_report_row(report_text, "#50", "p99")
        s53_before, s53_after, s53_x = _parse_report_row(
            report_text, "#53", "s2_zipf_1000x500_m500"
        )
        s53_note = "25.0x real Bangla"

    # Fresh C4-bn (8.2x) and cold fresh 1 MB base64 (316x) come from runtime-improvements.json
    # when present, falling back to POPULAR_COMPARISON.md for older combined_10wh.json files.
    if combined is not None and "1mb_base64_max128_cold_ms" in combined.get(
        "pr49_stop_inside_run", {}
    ):
        c49 = combined["pr49_stop_inside_run"]["1mb_base64_max128_cold_ms"]
        s49_before = f"{float(c49['base']['median']):.2f} ms"
        s49_after = f"{float(c49['merged']['median']):.3f} ms"
        s49_x = float(c49["speedup"])
    else:
        s49_before, s49_after, s49_x = _parse_report_row(report_text, "#49", "1 MB base64")
    if combined is not None and "c4_400docs_max128_1t_fresh_ms" in combined.get(
        "pr46_incremental_normalize", {}
    ):
        s46_c4_x = float(
            combined["pr46_incremental_normalize"]["c4_400docs_max128_1t_fresh_ms"]["speedup"]
        )
    else:
        _, _, s46_c4_x = _parse_report_row(report_text, "#46", "C4-bn")

    rows = [
        WinRow(
            pr="#48",
            title="Streaming decode (8k tok vs naive)",
            detail="O(1) DecodeStream vs full prefix decode",
            before=s48_before,
            after=s48_after,
            speedup=s48_x,
            note=s48_note,
            color="green",
        ),
        WinRow(
            pr="#44",
            title="Small-batch GIL contention (p50)",
            detail="9 rows, 1.6 KB, busy Python JSON thread",
            before=s44_before,
            after=s44_after,
            speedup=s44_x,
            note="≤2 KB batch limit",
            color="blue",
        ),
        WinRow(
            pr="#49",
            title="Unspaced max_length=128 (cold)",
            detail="1 MB base64, no spaces, 32 MiB flush",
            before=s49_before,
            after=s49_after,
            speedup=s49_x,
            note="289x minified JSON",
            color="purple",
        ),
        WinRow(
            pr="#46",
            title="Unnormalized Bangla max_length=128",
            detail="1 MB U+09DF (য়), incremental NFC",
            before=s46_before,
            after=s46_after,
            speedup=s46_x,
            note=f"{s46_c4_x:.1f}x C4-bn fresh",
            color="blue",
        ),
        WinRow(
            pr="#50",
            title="Concurrent short-call latency (p99)",
            detail="beside parallel count_tokens_batch (4T)",
            before=s50_before,
            after=s50_after,
            speedup=s50_x,
            note="p50: 0.75 → 24.3 µs",
            color="amber",
        ),
        WinRow(
            pr="#53",
            title="Stage-2 BPE training (1000×500)",
            detail="GOMAXPROCS=2, identical model hashes",
            before=s53_before,
            after=s53_after,
            speedup=s53_x,
            note=s53_note,
            color="green",
        ),
    ]
    rows.sort(key=lambda r: r.speedup, reverse=True)
    return rows


def chart(rows: list[WinRow], theme: str = "light") -> str:
    c = THEMES[theme]
    bar_x = 342.0
    bar_max_w = 362.0
    right_x = bar_x + bar_max_w + 18.0
    max_log = math.log10(2000.0)

    top_y = 92.0
    row_h = 54.0
    bar_h = 22.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}"'
        f' viewBox="0 0 {WIDTH} {HEIGHT}" role="img"'
        ' aria-label="Log-scale runtime and training speedups for banglatok on Apple M5">',
        "<style>",
        "text { font: 12.5px -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; }",
        f".heading {{ font-size: 16px; font-weight: 650; fill: {c['text']}; }}",
        ".sub { font-size: 12px; fill: " + c["muted"] + "; }",
        f".row-title {{ font-size: 13px; font-weight: 600; fill: {c['text']}; }}",
        ".row-detail { font-size: 11px; fill: " + c["muted"] + "; }",
        ".pr { font-size: 11px; font-weight: 600; }",
        ".speedup { font-size: 14px; font-weight: 700; }",
        ".times { font-size: 11.5px; fill: " + c["muted"] + "; }",
        ".tick { font-size: 11px; fill: " + c["muted"] + "; }",
        f".note {{ font-size: 11px; fill: {c['muted']}; }}",
        "</style>",
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="12"'
        f' fill="{c["bg"]}" stroke="{c["border"]}"/>',
        '<text class="heading" x="26" y="34">Targeted runtime &amp; training speedups'
        " (log scale)</text>",
        '<text class="sub" x="26" y="54">Apple M5 · 5 alternating repeats (median) ·'
        " main (b383bb6) vs baseline (aaab768) · identical IDs &amp; hashes</text>",
        f'<text class="sub" x="{right_x:.0f}" y="76" font-weight="600">Speedup &amp; timing</text>',
        '<text class="sub" x="26" y="76" font-weight="600">Workload (PR)</text>',
    ]

    axis_y_top = top_y - 6
    axis_y_bot = top_y + len(rows) * row_h - 14
    for tick in (1, 10, 100, 1000):
        tx = bar_x + bar_max_w * (math.log10(tick) / max_log)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{axis_y_top:.1f}" x2="{tx:.1f}" y2="{axis_y_bot:.1f}"'
            f' stroke="{c["grid"]}" stroke-width="1" stroke-dasharray="3 3"/>'
        )
        parts.append(
            f'<text class="tick" x="{tx:.1f}" y="{axis_y_bot + 16:.1f}"'
            f' text-anchor="middle">{tick:,}x</text>'
        )

    parts.append(
        f'<line x1="{bar_x:.1f}" y1="{axis_y_top:.1f}" x2="{bar_x:.1f}" y2="{axis_y_bot:.1f}"'
        f' stroke="{c["border"]}" stroke-width="1"/>'
    )

    for i, row in enumerate(rows):
        ry = top_y + i * row_h
        by = ry + 10
        w = max(8.0, bar_max_w * (math.log10(max(row.speedup, 1.0)) / max_log))
        fill = c[row.color]
        soft = c[f"{row.color}_soft"]

        if i > 0:
            parts.append(
                f'<line x1="26" y1="{ry - 3:.1f}" x2="{WIDTH - 26}" y2="{ry - 3:.1f}"'
                f' stroke="{c["grid"]}" stroke-width="1"/>'
            )

        # PR badge
        parts.append(
            f'<rect x="26" y="{ry + 11:.1f}" width="34" height="19" rx="5"'
            f' fill="{soft}" stroke="{fill}" stroke-opacity="0.35" stroke-width="1"/>'
        )
        parts.append(
            f'<text class="pr" x="43" y="{ry + 24.5:.1f}" text-anchor="middle"'
            f' style="fill: {fill};">{escape(row.pr)}</text>'
        )

        # Label + detail
        parts.append(f'<text class="row-title" x="70" y="{ry + 20:.1f}">{escape(row.title)}</text>')
        parts.append(
            f'<text class="row-detail" x="70" y="{ry + 36:.1f}">{escape(row.detail)}</text>'
        )

        # Bar track + filled bar
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{by:.1f}" width="{bar_max_w:.1f}" height="{bar_h}"'
            f' rx="5" fill="{c["track"]}"/>'
        )
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{by:.1f}" width="{w:.1f}" height="{bar_h}"'
            f' rx="5" fill="{fill}"/>'
        )

        # Speedup label inside/end? Always right column for clean alignment.
        parts.append(
            f'<text class="speedup" x="{right_x:.1f}" y="{ry + 21:.1f}"'
            f' style="fill: {fill};">{escape(_fmt_speedup(row.speedup))}</text>'
        )
        sx_offset = 56 if row.speedup >= 1000 else 44
        parts.append(
            f'<text class="times" x="{right_x + sx_offset:.1f}" y="{ry + 21:.1f}">'
            f"{escape(row.before)} → {escape(row.after)}</text>"
        )
        parts.append(
            f'<text class="row-detail" x="{right_x:.1f}" y="{ry + 36:.1f}">'
            f"{escape(row.note)}</text>"
        )

    footer_y = HEIGHT - 16
    parts.append(
        f'<text class="note" x="26" y="{footer_y}">'
        "Longer bar = larger speedup (log₁₀ scale, 1x–2,000x). "
        "C4-bn fresh &amp; cold base64 rows re-measured with empty caches. "
        "Source: benchmarks/POPULAR_COMPARISON.md</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--theme", choices=sorted(THEMES), default="light")
    parser.add_argument("--combined-json", type=Path, default=DEFAULT_COMBINED)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    rows = load_rows(args.combined_json, args.report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(chart(rows, args.theme), encoding="utf-8")


if __name__ == "__main__":
    main()
