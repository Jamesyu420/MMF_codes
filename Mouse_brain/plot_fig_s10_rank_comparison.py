#!/usr/bin/env python3
"""Generate Supplementary Figure S10 (2-panel vector PDF-1.4):
  (a) MMF: Section 1 vs Section 2 selected programs per cell type (n=16), with y=x line
  (b) MacSGP: Section 1 vs Section 2 selected programs per cell type (n=16), with y=x line

Reads `rank_comparison.csv` (from `Mouse_brain/evaluate_head2head.py`) and writes a clean
100% vector PDF-1.4 figure.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict
from pathlib import Path

import fitz  # PyMuPDF

MINIMAL_PDF14 = (
    b"%PDF-1.4\n"
    b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
    b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >> endobj\n"
    b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
    b"0000000058 00000 n \n0000000115 00000 n \n"
    b"trailer << /Size 4 /Root 1 0 R >>\nstartxref\n183\n%%EOF\n"
)

# Palette matching supplement figures
COL_MMF = (0x08 / 255.0, 0x7F / 255.0, 0x80 / 255.0)     # #087f80
COL_MACSGP = (0xA5 / 255.0, 0x48 / 255.0, 0x29 / 255.0)  # #a54829
COL_SPINE = (0x43 / 255.0, 0x53 / 255.0, 0x61 / 255.0)   # #435361
COL_LABEL = (0x25 / 255.0, 0x33 / 255.0, 0x40 / 255.0)   # #253340
COL_DIAG = (0x75 / 255.0, 0x81 / 255.0, 0x8B / 255.0)    # #75818b
COL_GRID = (0xE8 / 255.0, 0xEC / 255.0, 0xEF / 255.0)    # #e8ecef
BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)


def resolve_dejavu_font(filename: str, font_dir: Path | None = None) -> str:
    """Locate a DejaVu TrueType font file portably across Linux and macOS."""
    if font_dir is not None:
        p = font_dir / filename
        if p.is_file():
            return str(p)
    try:
        import matplotlib
        mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / filename
        if mpl_ttf.is_file():
            return str(mpl_ttf)
    except Exception:
        pass
    for base in (
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/dejavu"),
        Path("/usr/share/fonts/TTF"),
        Path("/usr/local/share/fonts"),
        Path("/Library/TeX/Root/texmf-dist/fonts/truetype/public/dejavu"),
        Path("/System/Library/Fonts/Supplemental"),
    ):
        cand = base / filename
        if cand.is_file():
            return str(cand)
    try:
        from matplotlib import font_manager
        stem = Path(filename).stem.lower()
        for fp in font_manager.findSystemFonts(fontext="ttf"):
            if Path(fp).stem.lower() == stem:
                return fp
    except Exception:
        pass
    raise FileNotFoundError(
        f"Could not locate {filename}. Install matplotlib or DejaVu fonts, or pass --font-dir."
    )


def new_pdf14_doc(width: float, height: float):
    doc = fitz.open(stream=MINIMAL_PDF14, filetype="pdf")
    doc.delete_page(0)
    page = doc.new_page(width=width, height=height)
    return doc, page


def draw_text_centered(page, fontname, font_obj, text, cx, baseline_y, fontsize, color):
    w = font_obj.text_length(text, fontsize=fontsize)
    page.insert_text((cx - w / 2.0, baseline_y), text, fontname=fontname, fontsize=fontsize, color=color)


def draw_text_right(page, fontname, font_obj, text, rx, baseline_y, fontsize, color):
    w = font_obj.text_length(text, fontsize=fontsize)
    page.insert_text((rx - w, baseline_y), text, fontname=fontname, fontsize=fontsize, color=color)


def draw_text_rotated_90(page, fontname, font_obj, text, baseline_x, cy, fontsize, color):
    w = font_obj.text_length(text, fontsize=fontsize)
    start_y = cy + w / 2.0
    m = fitz.Matrix(90)
    page.insert_text(
        (baseline_x, start_y),
        text,
        fontname=fontname,
        fontsize=fontsize,
        color=color,
        morph=(fitz.Point(baseline_x, start_y), m),
    )


def cluster_offsets(n: int, on_diag: bool):
    """Deterministic micro-cluster offsets (in data units) centered at (0, 0)."""
    if n == 1:
        return [(0.0, 0.0)]
    if n == 2:
        if on_diag:
            d = 0.115
            return [(-d, -d), (d, d)]
        d = 0.145
        return [(-d, 0.0), (d, 0.0)]
    if n == 3:
        r = 0.18
        return [(r * math.cos(math.radians(90 + 120 * i)), r * math.sin(math.radians(90 + 120 * i))) for i in range(3)]
    if n == 4:
        d = 0.14
        return [(-d, -d), (d, -d), (-d, d), (d, d)]
    if n == 6:
        r = 0.27
        return [
            (r * math.cos(math.radians(45 + 60 * i)), r * math.sin(math.radians(45 + 60 * i)))
            for i in range(6)
        ]
    r = 0.28
    return [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def compute_rank_stats(pairs):
    n = len(pairs)
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    eq = sum(a == b for a, b in pairs)
    mae = sum(abs(a - b) for a, b in pairs) / n
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    r = num / den if den > 0 else 0.0
    return eq, n, mae, r


def draw_rank_scatter_panel(page, sh, font_reg, ax: fitz.Rect, pairs, color, panel_letter, method_name, show_ylabel=True):
    vmin, vmax = -0.55, 6.55
    ticks = [0, 1, 2, 3, 4, 5, 6]

    def x_of(v):
        return ax.x0 + (v - vmin) / (vmax - vmin) * ax.width

    def y_of(v):
        return ax.y1 - (v - vmin) / (vmax - vmin) * ax.height

    for tv in ticks:
        tx = x_of(tv)
        ty = y_of(tv)
        sh.draw_line((tx, ax.y0), (tx, ax.y1))
        sh.finish(color=COL_GRID, width=0.55, closePath=False)
        sh.draw_line((ax.x0, ty), (ax.x1, ty))
        sh.finish(color=COL_GRID, width=0.55, closePath=False)

    d0, d1 = -0.45, 6.45
    sh.draw_line((x_of(d0), y_of(d0)), (x_of(d1), y_of(d1)))
    sh.finish(color=COL_DIAG, width=0.95, dashes="[3.2 2.8] 0", closePath=False)

    sh.draw_line((ax.x0, ax.y0), (ax.x0, ax.y1))
    sh.finish(color=COL_SPINE, width=0.8, closePath=False)
    sh.draw_line((ax.x0, ax.y1), (ax.x1, ax.y1))
    sh.finish(color=COL_SPINE, width=0.8, closePath=False)
    for tv in ticks:
        tx = x_of(tv)
        ty = y_of(tv)
        sh.draw_line((tx, ax.y1), (tx, ax.y1 + 3.2))
        sh.finish(color=COL_SPINE, width=0.75, closePath=False)
        sh.draw_line((ax.x0 - 3.2, ty), (ax.x0, ty))
        sh.finish(color=COL_SPINE, width=0.75, closePath=False)

    groups = defaultdict(list)
    for idx, (s1, s2) in enumerate(pairs):
        groups[(s1, s2)].append(idx)

    dot_r = 2.85
    for (s1, s2), members in sorted(groups.items()):
        offs = cluster_offsets(len(members), on_diag=(s1 == s2))
        for dx, dy in offs:
            cx = x_of(s1 + dx)
            cy = y_of(s2 + dy)
            sh.draw_circle((cx, cy), dot_r)
            sh.finish(fill=color, fill_opacity=0.90, color=WHITE, width=0.65)

    def draw_labels():
        page.insert_text((ax.x0, ax.y0 - 9.0), panel_letter, fontname="DVSB", fontsize=10.5, color=BLACK)
        page.insert_text((ax.x0 + 13.0, ax.y0 - 9.0), method_name, fontname="DVSB", fontsize=10.0, color=BLACK)

        for tv in ticks:
            draw_text_centered(page, "DVS", font_reg, str(tv), x_of(tv), ax.y1 + 13.0, 8.2, COL_SPINE)
            draw_text_right(page, "DVS", font_reg, str(tv), ax.x0 - 5.5, y_of(tv) + 2.8, 8.2, COL_SPINE)

        draw_text_centered(
            page, "DVS", font_reg, "Section 1 programs", 0.5 * (ax.x0 + ax.x1), ax.y1 + 27.5, 8.8, COL_LABEL
        )
        if show_ylabel:
            draw_text_rotated_90(
                page, "DVS", font_reg, "Section 2 programs", ax.x0 - 22.5, 0.5 * (ax.y0 + ax.y1), 8.8, COL_LABEL
            )

    return draw_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-csv", type=Path, required=True, help="Path to rank_comparison.csv.")
    parser.add_argument("--output", type=Path, required=True, help="Output PDF path (e.g., FigS10_brain_head2head_summary.pdf).")
    parser.add_argument("--font-dir", type=Path, default=None, help="Optional directory containing DejaVuSans.ttf and DejaVuSans-Bold.ttf.")
    args = parser.parse_args()

    font_reg_path = resolve_dejavu_font("DejaVuSans.ttf", args.font_dir)
    font_bold_path = resolve_dejavu_font("DejaVuSans-Bold.ttf", args.font_dir)
    font_reg = fitz.Font(fontfile=font_reg_path)

    rank_rows = []
    with args.rank_csv.open(newline="") as f:
        for r in csv.DictReader(f):
            if str(r.get("is_nuisance", "False")).strip().lower() != "true":
                rank_rows.append(r)
    assert len(rank_rows) == 16, f"Expected 16 biological types, got {len(rank_rows)}"
    mmf_pairs = [(int(r["MMF_S1"]), int(r["MMF_S2"])) for r in rank_rows]
    mac_pairs = [(int(r["MacSGP_S1"]), int(r["MacSGP_S2"])) for r in rank_rows]

    W, H = 391.0, 213.0
    doc, page = new_pdf14_doc(W, H)
    page.insert_font(fontname="DVS", fontfile=font_reg_path)
    page.insert_font(fontname="DVSB", fontfile=font_bold_path)

    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(0, 0, W, H))
    sh.finish(fill=WHITE, color=None)

    top_y = 24.0
    box_h = 152.0
    gap = 32.0
    ax_a = fitz.Rect(42.0, top_y, 42.0 + box_h, top_y + box_h)
    ax_b = fitz.Rect(ax_a.x1 + gap, top_y, ax_a.x1 + gap + box_h, top_y + box_h)

    cb_a = draw_rank_scatter_panel(page, sh, font_reg, ax_a, mmf_pairs, COL_MMF, "a", "MMF", show_ylabel=True)
    cb_b = draw_rank_scatter_panel(page, sh, font_reg, ax_b, mac_pairs, COL_MACSGP, "b", "MacSGP", show_ylabel=False)

    sh.commit()
    cb_a()
    cb_b()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.subset_fonts()
    doc.save(args.output, deflate=True, garbage=4)
    doc.close()
    assert args.output.read_bytes()[:9].startswith(b"%PDF-1.4")
    print(f"[SAVED] {args.output} ({os.path.getsize(args.output):,} B)")
    print(f"  MMF:    {compute_rank_stats(mmf_pairs)}")
    print(f"  MacSGP: {compute_rank_stats(mac_pairs)}")


if __name__ == "__main__":
    main()
