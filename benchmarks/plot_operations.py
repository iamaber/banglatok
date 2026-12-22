"""Draw the README operations and GPU pipeline chart from operations-comparison.json.

Writes a standalone SVG with no plotting dependency, in a light or dark theme:

    python benchmarks/plot_operations.py \
        benchmarks/results/operations-comparison.json assets/benchmark-ops.svg
    python benchmarks/plot_operations.py --theme dark \
        benchmarks/results/operations-comparison.json assets/benchmark-ops-dark.svg
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

WIDTH = 960
HEIGHT = 384
THEMES = {
    "light": {
        "text": "#1f2328",
        "note": "#59636e",
        "arm": "#0969da",
        "x86": "#8c959f",
        "gpu": "#1a7f37",
        "muted": "#d0d7de",
        "background": "#ffffff",
        "border": "#d1d9e0",
        "divider": "#e5e9ee",
    },
    "dark": {
        "text": "#f0f6fc",
        "note": "#9198a1",
        "arm": "#4493f8",
        "x86": "#6e7681",
        "gpu": "#3fb950",
        "muted": "#3d444d",
        "background": "#0d1117",
        "border": "#3d444d",
        "divider": "#21262d",
    },
}

LEFT_OPS = [
    ("encode (1T)", "encode_single_1t"),
    ("decode_batch (1024)", "decode_batch_1024_all"),
    ("encode_batch (1024)", "encode_batch_1024_all"),
    ('return_tensors="np"', "call_np_batch_1024_all"),
    ("count_tokens_batch", "count_tokens_batch_1024_all"),
]


def _bar(x: float, y: float, w: float, h: float, cls: str) -> str:
    return (
        f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" '
        f'width="{max(w, 2.0):.1f}" height="{h}" rx="3"/>'
    )


def chart(data: dict[str, object], theme: str = "light") -> str:
    colors = THEMES[theme]
    hosts = data["hosts"]
    assert isinstance(hosts, dict)
    arm_env = hosts["apple_m5_arm64"]["environment"]
    x86_env = hosts["linux_x86_64_l4"]["environment"]
    arm_m = hosts["apple_m5_arm64"]["models"]["bn-bpe-58k"]
    x86_m = hosts["linux_x86_64_l4"]["models"]["bn-bpe-58k"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}"'
        f' viewBox="0 0 {WIDTH} {HEIGHT}" role="img"'
        ' aria-label="Operations and GPU pipeline throughput for banglatok bn-bpe-58k">',
        "<style>",
        "text { font: 12.5px -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;"
        f" fill: {colors['text']}; }}",
        ".heading { font-size: 16px; font-weight: 600; }",
        ".title { font-size: 14px; font-weight: 600; }",
        ".val { font-size: 12px; font-weight: 600; }",
        f".note {{ font-size: 11.5px; fill: {colors['note']}; }}",
        f".arm {{ fill: {colors['arm']}; }} .x86 {{ fill: {colors['x86']}; }}"
        f" .gpu {{ fill: {colors['gpu']}; }} .muted {{ fill: {colors['muted']}; }}",
        "</style>",
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="10"'
        f' fill="{colors["background"]}" stroke="{colors["border"]}"/>',
        '<text class="heading" x="24" y="34">Operations &amp; GPU pipeline (bn-bpe-58k)</text>',
    ]

    # Top-right legend
    arm_cores = int(arm_env["cpu_count"])
    x86_cores = int(x86_env["cpu_count"])
    legend = [
        (514, "arm", f"Apple M5 (arm64, {arm_cores}T)"),
        (686, "x86", f"Linux x86_64 ({x86_cores} vCPU)"),
        (856, "gpu", "NVIDIA L4"),
    ]
    for lx, cls, label in legend:
        parts.append(f'<rect class="{cls}" x="{lx}" y="23" width="11" height="11" rx="2"/>')
        parts.append(f'<text class="note" x="{lx + 16}" y="33">{escape(label)}</text>')

    # Vertical divider between left and right panels
    parts.append(
        f'<line x1="468" y1="54" x2="468" y2="342" stroke="{colors["divider"]}" stroke-width="1"/>'
    )

    # Left panel: core operations paired bars
    parts.append(
        '<text class="title" x="24" y="72">Core operations (MB/s, higher is better)</text>'
    )
    lx_label, lx_bar, l_max_w = 160, 170, 210
    l_peak = max(max(float(arm_m[k]["MB_per_s"]), float(x86_m[k]["MB_per_s"])) for _, k in LEFT_OPS)
    l_scale = max(500.0, ((int(l_peak) + 99) // 100) * 100.0)
    for i, (label, key) in enumerate(LEFT_OPS):
        y = 92 + i * 50
        arm_v = float(arm_m[key]["MB_per_s"])
        x86_v = float(x86_m[key]["MB_per_s"])
        parts.append(f'<text x="{lx_label}" y="{y + 21}" text-anchor="end">{escape(label)}</text>')
        arm_w = l_max_w * arm_v / l_scale
        x86_w = l_max_w * x86_v / l_scale
        parts.append(_bar(lx_bar, y, arm_w, 14, "arm"))
        parts.append(
            f'<text class="val" x="{lx_bar + arm_w + 6:.1f}" y="{y + 11.5}">{arm_v:.1f}</text>'
        )
        parts.append(_bar(lx_bar, y + 18, x86_w, 14, "x86"))
        parts.append(
            f'<text class="val" x="{lx_bar + x86_w + 6:.1f}" y="{y + 29.5}">{x86_v:.1f}</text>'
        )

    # Right panel top: NVIDIA L4 GPU feeding (batch 1,024)
    parts.append(
        '<text class="title" x="492" y="72">NVIDIA L4 GPU pipeline (MB/s, higher is better)</text>'
    )
    rx_label, rx_bar, r_max_w = 636, 646, 165
    gpu_rows = [
        (
            f"CPU NumPy ({x86_cores}T)",
            float(x86_m["call_np_batch_1024_all"]["MB_per_s"]),
            float(x86_m["call_np_batch_1024_all"]["tokens_per_s"]) / 1e6,
            "x86",
        ),
        (
            "L4 H2D copy only",
            float(x86_m["h2d_only_batch_1024"]["MB_per_s"]),
            float(x86_m["h2d_only_batch_1024"]["tokens_per_s"]) / 1e6,
            "gpu",
        ),
        (
            'CPU + .to("cuda")',
            float(x86_m["cpu_to_gpu_batch_1024_all"]["MB_per_s"]),
            float(x86_m["cpu_to_gpu_batch_1024_all"]["tokens_per_s"]) / 1e6,
            "gpu",
        ),
    ]
    r_scale = max(200.0, ((int(max(row[1] for row in gpu_rows)) + 49) // 50) * 50.0)
    for i, (label, mb_s, mtok_s, cls) in enumerate(gpu_rows):
        y = 90 + i * 27
        w = r_max_w * mb_s / r_scale
        parts.append(f'<text x="{rx_label}" y="{y + 12}" text-anchor="end">{escape(label)}</text>')
        parts.append(_bar(rx_bar, y, w, 15, cls))
        parts.append(
            f'<text class="val" x="{rx_bar + w + 6:.1f}" y="{y + 12}">'
            f"{mb_s:.1f} ({mtok_s:.1f}M tok/s)</text>"
        )

    # Right panel bottom: early-stop max_length=64 on concatenated long docs (1T).
    # The bounded call reads a fraction of each document, so MB/s would mislead.
    long_docs = int(data["long_docs"])
    docs_per_mb = long_docs * 1e6 / int(data["long_docs_utf8_bytes"])
    parts.append(
        '<text class="title" x="492" y="198">'
        f"Early-stop max_length=64 on {long_docs} long docs (1T, docs/s)</text>"
    )
    b_max_w = 120
    b_peak = docs_per_mb * max(
        float(arm_m["long_docs_max_length_64_1t"]["MB_per_s"]),
        float(x86_m["long_docs_max_length_64_1t"]["MB_per_s"]),
    )
    bounded_rows = [
        ("Apple M5 (1T)", arm_m, "arm"),
        ("Linux x86_64 (1T)", x86_m, "x86"),
    ]
    for i, (label, metrics, cls) in enumerate(bounded_rows):
        y = 218 + i * 50
        full = metrics["long_docs_full_encode_1t"]
        trunc = metrics["long_docs_max_length_64_1t"]
        full_v = docs_per_mb * float(full["MB_per_s"])
        trunc_v = docs_per_mb * float(trunc["MB_per_s"])
        full_w = max(b_max_w * full_v / b_peak, 2.0)
        trunc_w = b_max_w * trunc_v / b_peak
        parts.append(f'<text x="{rx_label}" y="{y + 21}" text-anchor="end">{escape(label)}</text>')
        parts.append(_bar(rx_bar, y, full_w, 14, "muted"))
        parts.append(
            f'<text class="note" x="{rx_bar + full_w + 6:.1f}" y="{y + 11.5}">'
            f"{full_v / 1e3:.1f}k full ({float(full['seconds']) * 1e3:.2f} ms)</text>"
        )
        parts.append(_bar(rx_bar, y + 18, trunc_w, 14, cls))
        parts.append(
            f'<text class="val" x="{rx_bar + trunc_w + 6:.1f}" y="{y + 29.5}">'
            f"{trunc_v / 1e3:.1f}k ({float(trunc['seconds']) * 1e3:.2f} ms, "
            f"{trunc_v / full_v:.1f}x)</text>"
        )
    parts.append(
        '<text class="note" x="492" y="328">'
        "Stops after 62 content tokens (~3.6% of each 13 KB doc); full-doc MB/s not used.</text>"
    )

    # Footer
    torch_v = str(x86_env.get("torch_version", "2.14")).split("+")[0]
    cuda_v = str(x86_env.get("cuda_version", "13.0"))
    parts.append(
        f'<text class="note" x="24" y="{HEIGHT - 16}">'
        f"{int(data['records']):,} unseen BanglishRev reviews ({data['warmup']} warmups, "
        f"median of {data['repeats']} passes). Tokenization runs on CPU; "
        f"L4 rows use PyTorch {escape(torch_v)} + CUDA {escape(cuda_v)}. "
        "Source: benchmarks/POPULAR_COMPARISON.md</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--theme", choices=sorted(THEMES), default="light")
    args = parser.parse_args()
    data = json.loads(args.result.read_text(encoding="utf-8"))
    args.output.write_text(chart(data, args.theme), encoding="utf-8")


if __name__ == "__main__":
    main()
