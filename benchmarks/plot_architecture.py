"""Draw the 4-stage banglatok architecture flow diagram.

Writes a standalone SVG with no plotting dependency, in a light or dark theme:

    python benchmarks/plot_architecture.py assets/architecture-flow.svg
    python benchmarks/plot_architecture.py --theme dark assets/architecture-flow-dark.svg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from html import escape
from pathlib import Path

WIDTH = 960
HEIGHT = 336

FONT_STACK = (
    "'Noto Sans Bengali', 'Kohinoor Bangla', 'Bangla Sangam MN', "
    "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
)

THEMES = {
    "light": {
        "text": "#1f2328",
        "muted": "#59636e",
        "bg": "#ffffff",
        "card_bg": "#f6f8fa",
        "border": "#d1d9e0",
        "divider": "#e5e9ee",
        "arrow": "#8c959f",
        "pill_bg": "#ffffff",
        "blue": "#0969da",
        "blue_soft": "#ddf4ff",
        "purple": "#8250df",
        "purple_soft": "#fbefff",
        "amber": "#bf8700",
        "amber_soft": "#fff8c5",
        "green": "#1a7f37",
        "green_soft": "#dafbe1",
    },
    "dark": {
        "text": "#f0f6fc",
        "muted": "#9198a1",
        "bg": "#0d1117",
        "card_bg": "#161b22",
        "border": "#3d444d",
        "divider": "#21262d",
        "arrow": "#6e7681",
        "pill_bg": "#0d1117",
        "blue": "#4493f8",
        "blue_soft": "#0c2d6b",
        "purple": "#a371f7",
        "purple_soft": "#2d1d4f",
        "amber": "#d29922",
        "amber_soft": "#3d2e00",
        "green": "#3fb950",
        "green_soft": "#0f3d20",
    },
}


@dataclass(frozen=True)
class Stage:
    num: str
    title: str
    subtitle: str
    bullets: tuple[str, str, str]
    badge: str
    color: str


STAGES = (
    Stage(
        num="01",
        title="Incremental",
        subtitle="Normalize",
        bullets=(
            "NFC + whitespace collapse",
            "Skips already-clean spans",
            "Stops early at max_length",
        ),
        badge="lossless contract",
        color="blue",
    ),
    Stage(
        num="02",
        title="Script-Aware",
        subtitle="Pre-tokenizer",
        bullets=(
            "unicode-v1 boundary rules",
            "Bangla · Banglish · English",
            "Digits, punct &amp; word cache",
        ),
        badge="leading-space v3",
        color="purple",
    ),
    Stage(
        num="03",
        title="Word-Only",
        subtitle="Stage-2 SuperBPE",
        bullets=(
            "Subwords → phrase merges",
            "No punct/digit glue merges",
            "UTF-8 byte fallback (no UNK)",
        ),
        badge="100% round-trip",
        color="amber",
    ),
    Stage(
        num="04",
        title="Native Go Core",
        subtitle="Zero-Dep C-ABI",
        bullets=(
            "Cooperative parallel workers",
            "Zero-copy NumPy / PyTorch",
            "O(1) DecodeStream output",
        ),
        badge="zero Python deps",
        color="green",
    ),
)


def _stage_icon(idx: int, x: float, y: float, color: str) -> str:
    if idx == 0:
        # Clean normalization bars
        return (
            f'<path d="M{x:.1f} {y + 3:.1f}h14M{x:.1f} {y + 8:.1f}h10'
            f'M{x:.1f} {y + 13:.1f}h14M{x + 12:.1f} {y + 6:.1f}l3 2-3 2"'
            f' fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round"'
            ' stroke-linejoin="round"/>'
        )
    if idx == 1:
        # Split chips icon
        return (
            f'<rect x="{x:.1f}" y="{y + 2:.1f}" width="6" height="12" rx="1.5"'
            f' fill="none" stroke="{color}" stroke-width="1.7"/>'
            f'<rect x="{x + 9:.1f}" y="{y + 2:.1f}" width="7" height="12" rx="1.5"'
            f' fill="none" stroke="{color}" stroke-width="1.7"/>'
        )
    if idx == 2:
        # Merge nodes icon
        return (
            f'<circle cx="{x + 3:.1f}" cy="{y + 4:.1f}" r="2.3" fill="none"'
            f' stroke="{color}" stroke-width="1.6"/>'
            f'<circle cx="{x + 3:.1f}" cy="{y + 12:.1f}" r="2.3" fill="none"'
            f' stroke="{color}" stroke-width="1.6"/>'
            f'<circle cx="{x + 13:.1f}" cy="{y + 8:.1f}" r="2.6" fill="{color}"/>'
            f'<path d="M{x + 5.5:.1f} {y + 4.5:.1f}L{x + 10.5:.1f} {y + 7.2:.1f}'
            f'M{x + 5.5:.1f} {y + 11.5:.1f}L{x + 10.5:.1f} {y + 8.8:.1f}"'
            f' stroke="{color}" stroke-width="1.5" stroke-linecap="round"/>'
        )
    # CPU / Go core icon
    return (
        f'<rect x="{x + 3:.1f}" y="{y + 3:.1f}" width="10" height="10" rx="2"'
        f' fill="none" stroke="{color}" stroke-width="1.7"/>'
        f'<path d="M{x + 6:.1f} {y:.1f}v3M{x + 10:.1f} {y:.1f}v3'
        f"M{x + 6:.1f} {y + 13:.1f}v3M{x + 10:.1f} {y + 13:.1f}v3"
        f"M{x:.1f} {y + 6:.1f}h3M{x:.1f} {y + 10:.1f}h3"
        f'M{x + 13:.1f} {y + 6:.1f}h3M{x + 13:.1f} {y + 10:.1f}h3"'
        f' stroke="{color}" stroke-width="1.5" stroke-linecap="round"/>'
    )


def chart(theme: str = "light") -> str:
    c = THEMES[theme]
    card_w = 206.0
    card_h = 166.0
    gap = 28.0
    start_x = 26.0
    card_y = 86.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}"'
        f' viewBox="0 0 {WIDTH} {HEIGHT}" role="img"'
        ' aria-label="Four-stage banglatok architecture pipeline from raw text to'
        ' native Go C-ABI">',
        "<style>",
        f"text {{ font-family: {FONT_STACK}; font-size: 12px; }}",
        f".heading {{ font-size: 16px; font-weight: 650; fill: {c['text']}; }}",
        f".sub {{ font-size: 12px; fill: {c['muted']}; }}",
        ".st-num { font-size: 11px; font-weight: 700; letter-spacing: 0.4px; }",
        f".st-title {{ font-size: 14px; font-weight: 700; fill: {c['text']}; }}",
        ".st-sub { font-size: 12.5px; font-weight: 600; }",
        f".bullet {{ font-size: 11.5px; fill: {c['muted']}; }}",
        ".badge { font-size: 10.5px; font-weight: 600; }",
        ".strip-label { font-size: 11px; font-weight: 600; }",
        f".strip-val {{ font-size: 11px; fill: {c['muted']}; }}",
        "</style>",
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="12"'
        f' fill="{c["bg"]}" stroke="{c["border"]}"/>',
        '<text class="heading" x="26" y="34">How banglatok works</text>',
        '<text class="sub" x="26" y="54">Raw Bangla, Banglish, or English text flows through a'
        " single native Go core compiled into the Python wheel</text>",
        # Input pill on top right
        f'<rect x="646" y="20" width="288" height="30" rx="15"'
        f' fill="{c["card_bg"]}" stroke="{c["border"]}"/>',
        f'<text class="strip-label" x="664" y="39" style="fill: {c["blue"]};">IN</text>',
        '<text class="strip-val" x="686" y="39">"meetingটা ১০টায়, don\'t be late!"</text>',
    ]

    for i, stage in enumerate(STAGES):
        x = start_x + i * (card_w + gap)
        accent = c[stage.color]
        soft = c[f"{stage.color}_soft"]

        # Card container
        parts.append(
            f'<rect x="{x:.1f}" y="{card_y:.1f}" width="{card_w:.1f}" height="{card_h:.1f}"'
            f' rx="10" fill="{c["card_bg"]}" stroke="{c["border"]}"/>'
        )
        # Top accent stripe
        parts.append(
            f'<rect x="{x:.1f}" y="{card_y:.1f}" width="{card_w:.1f}" height="4" rx="2"'
            f' fill="{accent}"/>'
        )

        # Icon chip + stage number
        parts.append(
            f'<rect x="{x + 14:.1f}" y="{card_y + 18:.1f}" width="28" height="28" rx="7"'
            f' fill="{soft}"/>'
        )
        parts.append(_stage_icon(i, x + 20, card_y + 24, accent))
        parts.append(
            f'<text class="st-num" x="{x + card_w - 14:.1f}" y="{card_y + 36:.1f}"'
            f' text-anchor="end" style="fill: {accent};">STAGE {stage.num}</text>'
        )

        # Title + subtitle
        parts.append(
            f'<text class="st-title" x="{x + 14:.1f}" y="{card_y + 66:.1f}">'
            f"{escape(stage.title)}</text>"
        )
        parts.append(
            f'<text class="st-sub" x="{x + 14:.1f}" y="{card_y + 83:.1f}"'
            f' style="fill: {accent};">{escape(stage.subtitle)}</text>'
        )

        # Divider
        parts.append(
            f'<line x1="{x + 14:.1f}" y1="{card_y + 93:.1f}" x2="{x + card_w - 14:.1f}"'
            f' y2="{card_y + 93:.1f}" stroke="{c["divider"]}" stroke-width="1"/>'
        )

        # 3 concise bullets
        for bi, b in enumerate(stage.bullets):
            by = card_y + 111 + bi * 16
            parts.append(f'<circle cx="{x + 18:.1f}" cy="{by - 3.5:.1f}" r="2" fill="{accent}"/>')
            parts.append(f'<text class="bullet" x="{x + 26:.1f}" y="{by:.1f}">{b}</text>')

        # Bottom mini badge inside card
        parts.append(
            f'<rect x="{x + 14:.1f}" y="{card_y + card_h + 12:.1f}"'
            f' width="{card_w - 28:.1f}" height="24" rx="12"'
            f' fill="{soft}" stroke="{accent}" stroke-opacity="0.3"/>'
        )
        parts.append(
            f'<text class="badge" x="{x + card_w / 2:.1f}" y="{card_y + card_h + 27.5:.1f}"'
            f' text-anchor="middle" style="fill: {accent};">{escape(stage.badge)}</text>'
        )

        # Connector arrow to next stage
        if i < len(STAGES) - 1:
            ax1 = x + card_w + 4
            ax2 = x + card_w + gap - 5
            ay = card_y + card_h / 2
            parts.append(
                f'<line x1="{ax1:.1f}" y1="{ay:.1f}" x2="{ax2 - 4:.1f}" y2="{ay:.1f}"'
                f' stroke="{c["arrow"]}" stroke-width="2" stroke-linecap="round"/>'
            )
            parts.append(
                f'<path d="M{ax2 - 7:.1f} {ay - 5:.1f}L{ax2:.1f} {ay:.1f}'
                f'L{ax2 - 7:.1f} {ay + 5:.1f}" fill="none" stroke="{c["arrow"]}"'
                ' stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
            )

    # Bottom guarantee strip
    strip_y = 294.0
    parts.append(
        f'<rect x="26" y="{strip_y:.1f}" width="{WIDTH - 52}" height="28" rx="7"'
        f' fill="{c["card_bg"]}" stroke="{c["divider"]}"/>'
    )
    items = [
        (44, "Outputs", "int IDs · NumPy/PyTorch tensors · DecodeStream · HF tokenizer.json"),
        (476, "Contract", "decode(encode(x)) == normalize(x) · 0 <unk> · CPython 3.10–3.15"),
    ]
    for ix, label, val in items:
        parts.append(
            f'<text class="strip-label" x="{ix}" y="{strip_y + 18:.1f}"'
            f' style="fill: {c["green"]};">{escape(label)}:</text>'
        )
        offset = 58 if label == "Outputs" else 62
        parts.append(
            f'<text class="strip-val" x="{ix + offset}" y="{strip_y + 18:.1f}">{escape(val)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--theme", choices=sorted(THEMES), default="light")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(chart(args.theme), encoding="utf-8")


if __name__ == "__main__":
    main()
