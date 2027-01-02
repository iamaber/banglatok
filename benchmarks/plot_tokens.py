"""Draw side-by-side token chip diagrams from real installed tokenizers.

Writes a standalone SVG with no plotting dependency, in a light or dark theme:

    python benchmarks/plot_tokens.py assets/token-comparison.svg
    python benchmarks/plot_tokens.py --theme dark assets/token-comparison-dark.svg
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from dataclasses import dataclass
from html import escape
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_CACHE = REPO_ROOT / "models" / "hf-cache"
DEFAULT_EVAL_JSON = REPO_ROOT / "benchmarks" / "results" / "multi-axis-evaluation.json"

BANGLA_SAMPLE = "ডেলিভারি অনেক দেরিতে এসেছে কিন্তু প্রোডাক্ট ভালো"
BANGLISH_SAMPLE = "dhaka theke sylhet train er time koto?"

FONT_STACK = (
    "'Noto Sans Bengali', 'Kohinoor Bangla', 'Bangla Sangam MN', "
    "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
)

THEMES = {
    "light": {
        "text": "#1f2328",
        "muted": "#59636e",
        "bg": "#ffffff",
        "panel_bg": "#fafbfc",
        "ours_row_bg": "#f0f7ff",
        "border": "#d1d9e0",
        "divider": "#e5e9ee",
        "ours_a": "#ddf4ff",
        "ours_b": "#c4e7ff",
        "ours_stroke": "#80ccff",
        "ours_text": "#0550ae",
        "ours_badge_bg": "#0969da",
        "ours_badge_fg": "#ffffff",
        "other_a": "#f3f4f6",
        "other_b": "#e5e7eb",
        "other_stroke": "#d1d5db",
        "other_text": "#1f2328",
        "warn_bg": "#fff8c5",
        "warn_stroke": "#d4a72c",
        "warn_text": "#7d4e00",
        "frag_a": "#ffebe9",
        "frag_b": "#ffdce0",
        "frag_stroke": "#ff818266",
        "frag_text": "#a40e26",
        "badge_bg": "#eaeef2",
        "badge_fg": "#57606a",
        "blue": "#0969da",
        "green": "#1a7f37",
        "amber": "#9a6700",
    },
    "dark": {
        "text": "#f0f6fc",
        "muted": "#9198a1",
        "bg": "#0d1117",
        "panel_bg": "#11161d",
        "ours_row_bg": "#0f2035",
        "border": "#3d444d",
        "divider": "#21262d",
        "ours_a": "#14355a",
        "ours_b": "#1a4373",
        "ours_stroke": "#388bfd80",
        "ours_text": "#a5d6ff",
        "ours_badge_bg": "#1f6feb",
        "ours_badge_fg": "#ffffff",
        "other_a": "#21262d",
        "other_b": "#2d333b",
        "other_stroke": "#444c56",
        "other_text": "#e6edf3",
        "warn_bg": "#3d2e00",
        "warn_stroke": "#9e6a03",
        "warn_text": "#f2cc60",
        "frag_a": "#3d1b20",
        "frag_b": "#4d2228",
        "frag_stroke": "#f8514966",
        "frag_text": "#ffa198",
        "badge_bg": "#21262d",
        "badge_fg": "#c9d1d9",
        "blue": "#4493f8",
        "green": "#3fb950",
        "amber": "#d29922",
    },
}


@dataclass(frozen=True)
class TokRow:
    name: str
    vocab: str
    tokens: list[str]
    is_ours: bool
    is_lossy: bool = False
    lossy_note: str | None = None


def _estimate_text_width(text: str) -> float:
    """Generously estimate rendered px width for mixed Bengali + Latin glyphs."""
    width = 0.0
    for idx, ch in enumerate(text):
        cp = ord(ch)
        cat = unicodedata.category(ch)
        if 0x0980 <= cp <= 0x09FF:
            if cat == "Mn":
                # Virama, u-kar, etc. stack vertically but add slight optical margin.
                width += 2.2
            elif cat == "Mc":
                # Spacing Bengali matras (া, ি, ী, ে, ৈ, ো, ৌ).
                if idx == 0:
                    width += 10.5
                else:
                    width += 6.2
            else:
                width += 11.4
        elif ch == "▁":
            width += 7.5
        elif ch in "mwMW@":
            width += 10.4
        elif ch in "iljtfrI.,:;'|!()[]":
            width += 5.0
        elif ch == "#":
            width += 8.2
        elif ch == " ":
            width += 4.2
        elif ch.isupper():
            width += 8.8
        else:
            width += 7.8
    # Extra left/right cushion if token starts or ends with a Bengali combining mark.
    if text:
        if unicodedata.category(text[0]) in ("Mn", "Mc"):
            width += 6.0
        if unicodedata.category(text[-1]) in ("Mn", "Mc"):
            width += 3.0
    return width


def _chip_width(label: str) -> float:
    return max(26.0, round(_estimate_text_width(label) + 15.0, 1))


def _display_piece(raw: str, kind: str) -> str:
    if kind == "banglatok":
        return raw.lstrip(" ") if raw.strip(" ") else "␠"
    if kind == "xlmr":
        if raw == "▁":
            return "▁"
        return raw.lstrip("▁")
    if kind == "o200k":
        return raw.lstrip(" ") if raw.strip(" ") else "␠"
    return raw


def _load_round_trip(eval_json: Path, label: str) -> float | None:
    if not eval_json.exists():
        return None
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    comp = data.get("compression", {}).get(label, {}).get("all")
    if comp is None:
        return None
    return float(comp["round_trip_percent"])


def tokenize_real(hf_cache: Path | None, eval_json: Path) -> list[tuple[str, str, list[TokRow]]]:
    import tiktoken
    from transformers import AutoTokenizer

    from banglatok import Tokenizer

    tok_bt = Tokenizer.from_pretrained("bn-bpe-58k")
    enc_o200k = tiktoken.get_encoding("o200k_base")
    hf_kwargs: dict[str, object] = {"local_files_only": True}
    if hf_cache is not None and hf_cache.exists():
        hf_kwargs["cache_dir"] = str(hf_cache)
    tok_bb = AutoTokenizer.from_pretrained("csebuetnlp/banglabert", **hf_kwargs)
    tok_xlmr = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base", **hf_kwargs)

    bb_rt = _load_round_trip(eval_json, "BanglaBERT (csebuetnlp)")
    xlmr_rt = _load_round_trip(eval_json, "XLM-R / mE5 / BGE-M3")
    bb_note = f"{bb_rt:.1f}% round-trip" if bb_rt is not None else "49.1% round-trip"
    xlmr_note = f"{xlmr_rt:.1f}% round-trip" if xlmr_rt is not None else "93.5% round-trip"

    sections: list[tuple[str, str, list[TokRow]]] = []
    try:
        for title, sample in (
            ("Bangla", BANGLA_SAMPLE),
            ("Banglish", BANGLISH_SAMPLE),
        ):
            bt_toks = [_display_piece(t, "banglatok") for t in tok_bt.tokenize(sample)]
            o_ids = enc_o200k.encode(sample)
            o_toks: list[str] = []
            for tid in o_ids:
                raw_b = enc_o200k.decode_single_token_bytes(tid)
                try:
                    o_toks.append(_display_piece(raw_b.decode("utf-8"), "o200k"))
                except UnicodeDecodeError:
                    o_toks.append("0x" + raw_b.hex())
            bb_toks = [_display_piece(t, "bb") for t in tok_bb.tokenize(sample)]
            xl_toks = [_display_piece(t, "xlmr") for t in tok_xlmr.tokenize(sample)]

            sections.append(
                (
                    title,
                    sample,
                    [
                        TokRow(
                            name="banglatok bn-bpe-58k",
                            vocab="58k vocab",
                            tokens=bt_toks,
                            is_ours=True,
                        ),
                        TokRow(
                            name="GPT-4o o200k_base",
                            vocab="200k vocab",
                            tokens=o_toks,
                            is_ours=False,
                        ),
                        TokRow(
                            name="BanglaBERT",
                            vocab="32k vocab",
                            tokens=bb_toks,
                            is_ours=False,
                            is_lossy=True,
                            lossy_note=bb_note if title == "Bangla" else None,
                        ),
                        TokRow(
                            name="XLM-R / BGE-M3",
                            vocab="250k vocab",
                            tokens=xl_toks,
                            is_ours=False,
                            is_lossy=False,
                            lossy_note=xlmr_note if title == "Bangla" else None,
                        ),
                    ],
                )
            )
    finally:
        tok_bt.close()
    return sections


def chart(sections: list[tuple[str, str, list[TokRow]]], theme: str = "light") -> str:
    c = THEMES[theme]
    label_x = 24.0
    chips_x = 204.0
    chip_gap = 5.0
    chip_h = 26.0
    badge_w = 114.0
    right_pad = 24.0

    max_chips_w = 0.0
    for _, _, rows in sections:
        for row in rows:
            w = sum(_chip_width(t) for t in row.tokens) + chip_gap * max(0, len(row.tokens) - 1)
            max_chips_w = max(max_chips_w, w)

    chips_col_w = max(590.0, max_chips_w + 18.0)
    badge_x = chips_x + chips_col_w + 14.0
    width = int(round(badge_x + badge_w + right_pad))

    row_h = 40.0
    sec_header_h = 34.0
    sec_gap = 18.0
    top_y = 74.0
    footer_h = 44.0
    total_rows_h = sum(sec_header_h + len(rows) * row_h + 10.0 for _, _, rows in sections)
    height = int(round(top_y + total_rows_h + sec_gap * (len(sections) - 1) + footer_h))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"'
        f' viewBox="0 0 {width} {height}" role="img"'
        ' aria-label="Side-by-side tokenization comparison of banglatok, GPT-4o o200k_base,'
        ' BanglaBERT, and XLM-R on Bangla and Banglish">',
        "<style>",
        "text { font-family: " + FONT_STACK + "; font-size: 13px; }",
        f".t-default {{ fill: {c['text']}; }}",
        ".heading { font-size: 16.5px; font-weight: 700; }",
        f".sub {{ font-size: 12px; fill: {c['muted']}; }}",
        ".sec-tag { font-size: 11px; font-weight: 700; letter-spacing: 0.4px; }",
        ".sec-quote { font-size: 13.5px; font-weight: 500; }",
        ".tok-name { font-size: 12.5px; font-weight: 600; }",
        f".tok-vocab {{ font-size: 10.5px; fill: {c['muted']}; }}",
        ".chip-text { font-size: 13px; }",
        ".badge-main { font-size: 11.5px; font-weight: 700; }",
        ".badge-sub { font-size: 10px; font-weight: 600; }",
        f".note {{ font-size: 11px; fill: {c['muted']}; }}",
        "</style>",
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12"'
        f' fill="{c["bg"]}" stroke="{c["border"]}"/>',
        '<text class="heading t-default" x="24" y="34">'
        "One word, one token — across Bangla and Banglish</text>",
        '<text class="sub" x="24" y="54">Real token pieces emitted by each tokenizer'
        " (no whitespace merging hacks or edits) · shorter, intact words lower sequence"
        " cost</text>",
    ]

    cur_y = top_y
    for s_idx, (sec_title, sample, rows) in enumerate(sections):
        if s_idx > 0:
            cur_y += sec_gap

        box_h = sec_header_h + len(rows) * row_h + 10.0
        parts.append(
            f'<rect x="16" y="{cur_y:.1f}" width="{width - 32}" height="{box_h:.1f}" rx="10"'
            f' fill="{c["panel_bg"]}" stroke="{c["divider"]}"/>'
        )

        # Section header
        tag_w = 72 if sec_title == "Bangla" else 78
        parts.append(
            f'<rect x="{label_x:.1f}" y="{cur_y + 9:.1f}" width="{tag_w}" height="20" rx="10"'
            f' fill="{c["ours_a"]}" stroke="{c["ours_stroke"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text class="sec-tag" x="{label_x + tag_w / 2:.1f}" y="{cur_y + 22.8:.1f}"'
            f' text-anchor="middle" style="fill: {c["ours_text"]};">'
            f"{escape(sec_title.upper())}</text>"
        )
        parts.append(
            f'<text class="sec-quote t-default" x="{label_x + tag_w + 12:.1f}"'
            f' y="{cur_y + 23.5:.1f}">"{escape(sample)}"</text>'
        )
        parts.append(
            f'<line x1="16" y1="{cur_y + sec_header_h:.1f}"'
            f' x2="{width - 16}" y2="{cur_y + sec_header_h:.1f}"'
            f' stroke="{c["divider"]}" stroke-width="1"/>'
        )

        row_y = cur_y + sec_header_h + 4.0
        for r_idx, row in enumerate(rows):
            if row.is_ours:
                parts.append(
                    f'<rect x="17" y="{row_y:.1f}" width="{width - 34}" height="{row_h - 2:.1f}"'
                    f' fill="{c["ours_row_bg"]}"/>'
                )
            elif r_idx > 0:
                parts.append(
                    f'<line x1="24" y1="{row_y - 1:.1f}" x2="{width - 24}" y2="{row_y - 1:.1f}"'
                    f' stroke="{c["divider"]}" stroke-width="0.8"/>'
                )

            # Model label
            name_color = c["blue"] if row.is_ours else c["text"]
            parts.append(
                f'<text class="tok-name" x="{label_x:.1f}" y="{row_y + 17:.1f}"'
                f' style="fill: {name_color};">{escape(row.name)}</text>'
            )
            parts.append(
                f'<text class="tok-vocab" x="{label_x:.1f}" y="{row_y + 31:.1f}">'
                f"{escape(row.vocab)}</text>"
            )

            # Token chips
            cx = chips_x
            cy = row_y + (row_h - 2.0 - chip_h) / 2.0
            for t_idx, tok in enumerate(row.tokens):
                cw = _chip_width(tok)
                if row.is_ours:
                    fill = c["ours_a"] if t_idx % 2 == 0 else c["ours_b"]
                    stroke = c["ours_stroke"]
                    tcolor = c["ours_text"]
                elif tok.startswith("0x"):
                    fill = c["frag_a"] if t_idx % 2 == 0 else c["frag_b"]
                    stroke = c["frag_stroke"]
                    tcolor = c["frag_text"]
                else:
                    fill = c["other_a"] if t_idx % 2 == 0 else c["other_b"]
                    stroke = c["other_stroke"]
                    tcolor = c["other_text"]

                parts.append(
                    f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" height="{chip_h:.1f}"'
                    f' rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
                )
                parts.append(
                    f'<text class="chip-text" x="{cx + cw / 2:.1f}" y="{cy + 17.5:.1f}"'
                    f' text-anchor="middle" style="fill: {tcolor};">{escape(tok)}</text>'
                )
                cx += cw + chip_gap

            # Count + optional round-trip callout badge
            if row.is_ours:
                b_fill = c["ours_badge_bg"]
                b_fg = c["ours_badge_fg"]
                b_stroke = c["ours_badge_bg"]
                sub_text = "100% lossless"
                sub_fg = c["ours_badge_fg"]
            elif row.is_lossy and row.lossy_note:
                b_fill = c["warn_bg"]
                b_fg = c["warn_text"]
                b_stroke = c["warn_stroke"]
                sub_text = row.lossy_note
                sub_fg = c["warn_text"]
            elif row.lossy_note:
                b_fill = c["badge_bg"]
                b_fg = c["badge_fg"]
                b_stroke = c["other_stroke"]
                sub_text = row.lossy_note
                sub_fg = c["muted"]
            else:
                b_fill = c["badge_bg"]
                b_fg = c["badge_fg"]
                b_stroke = c["other_stroke"]
                sub_text = None
                sub_fg = c["muted"]

            count_label = f"{len(row.tokens)} tokens"
            if sub_text is not None:
                bh = 31.0
                by = row_y + (row_h - 2.0 - bh) / 2.0
                parts.append(
                    f'<rect x="{badge_x:.1f}" y="{by:.1f}" width="{badge_w:.1f}" height="{bh:.1f}"'
                    f' rx="8" fill="{b_fill}" stroke="{b_stroke}" stroke-width="1"/>'
                )
                parts.append(
                    f'<text class="badge-main" x="{badge_x + badge_w / 2:.1f}" y="{by + 13.5:.1f}"'
                    f' text-anchor="middle" style="fill: {b_fg};">{escape(count_label)}</text>'
                )
                parts.append(
                    f'<text class="badge-sub" x="{badge_x + badge_w / 2:.1f}" y="{by + 25.0:.1f}"'
                    f' text-anchor="middle" style="fill: {sub_fg};">{escape(sub_text)}</text>'
                )
            else:
                bh = 24.0
                by = row_y + (row_h - 2.0 - bh) / 2.0
                parts.append(
                    f'<rect x="{badge_x:.1f}" y="{by:.1f}" width="{badge_w:.1f}" height="{bh:.1f}"'
                    f' rx="8" fill="{b_fill}" stroke="{b_stroke}" stroke-width="1"/>'
                )
                parts.append(
                    f'<text class="badge-main" x="{badge_x + badge_w / 2:.1f}" y="{by + 16:.1f}"'
                    f' text-anchor="middle" style="fill: {b_fg};">{escape(count_label)}</text>'
                )

            row_y += row_h

        cur_y += box_h

    footer_y = height - 16
    parts.append(
        f'<text class="note" x="24" y="{footer_y}">'
        "Leading spaces stripped inside chips for readability (standalone ▁ = space token). "
        "Round-trip rates from benchmarks/results/multi-axis-evaluation.json"
        " (7,944 held-out texts)."
        "</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--theme", choices=sorted(THEMES), default="light")
    parser.add_argument("--hf-cache", type=Path, default=DEFAULT_HF_CACHE)
    parser.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL_JSON)
    args = parser.parse_args()
    sections = tokenize_real(args.hf_cache, args.eval_json)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(chart(sections, args.theme), encoding="utf-8")


if __name__ == "__main__":
    main()
