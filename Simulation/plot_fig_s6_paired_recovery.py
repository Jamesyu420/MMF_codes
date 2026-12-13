#!/usr/bin/env python3
"""Generate Supplementary Figure S6 (PDF-1.4, 100% vector):
Paired recovery of MMF vs MacSGP across the 50 primary simulation datasets (1x3 layout):
  (a) Cell-type proportions: Proportion RMSE
  (b) Gene loadings: Mean absolute correlation
  (c) Spatial activities: Mean oriented correlation
"""
from __future__ import annotations

import argparse
import csv
import os
import random
from pathlib import Path
from typing import Any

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

# Exact palette from FigS6_paired_recovery.pdf
COL_MMF = (0x17 / 255.0, 0x65 / 255.0, 0x7B / 255.0)     # #17657b
COL_MAC = (0xA1 / 255.0, 0x49 / 255.0, 0x2D / 255.0)     # #a1492d
COL_LINK = (0x8E / 255.0, 0x97 / 255.0, 0x9D / 255.0)    # #8e979d
COL_SPINE = (0x4F / 255.0, 0x58 / 255.0, 0x5C / 255.0)   # #4f585c
COL_MED = (0x19 / 255.0, 0x24 / 255.0, 0x2A / 255.0)     # #19242a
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


def median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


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


def load_primary_pairs(csv_path: Path, expect_n: int = 50) -> list[dict[str, Any]]:
    by_seed: dict[str, dict[str, dict[str, str]]] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            reg = row.get("regime", "").strip().lower()
            if reg and "primary" not in reg:
                continue
            sid = str(row.get("seed") or row.get("dataset_id"))
            meth = row["method"].strip()
            by_seed.setdefault(sid, {})[meth] = row

    seeds = sorted(by_seed.keys(), key=lambda s: int(s) if s.isdigit() else s)
    assert len(seeds) == expect_n, f"Expected {expect_n} primary seeds, got {len(seeds)}"

    pairs = []
    for sid in seeds:
        assert "MMF" in by_seed[sid] and "MacSGP" in by_seed[sid], f"Unpaired seed {sid}"
        m_row = by_seed[sid]["MMF"]
        g_row = by_seed[sid]["MacSGP"]
        if m_row.get("input_sha256") and g_row.get("input_sha256"):
            assert m_row["input_sha256"] == g_row["input_sha256"], f"SHA mismatch on seed {sid}"
        pairs.append(
            {
                "seed": sid,
                "mmf_tau": float(m_row["tau"]) if m_row.get("tau") else None,
                "pi_rmse": (float(m_row["proportion_rmse"]), float(g_row["proportion_rmse"])),
                "load_r": (float(m_row["matched_loading_corr"]), float(g_row["matched_loading_corr"])),
                "act_r": (float(m_row["matched_activity_corr"]), float(g_row["matched_activity_corr"])),
            }
        )
    return pairs


def draw_paired_panel(
    page,
    sh,
    font_reg,
    ax: fitz.Rect,
    panel_letter: str,
    letter_x: float,
    title: str,
    ylabel: str,
    ylabel_x: float,
    val_pairs: list[tuple[float, float]],
    ymin: float,
    ymax: float,
    yticks: list[float],
    ytick_fmt,
    rng: random.Random,
):
    def y_of(v: float) -> float:
        return ax.y1 - (v - ymin) / (ymax - ymin) * ax.height

    cx_mmf = ax.x0 + 0.21 * ax.width
    cx_mac = ax.x0 + 0.79 * ax.width
    bar_hw = 13.5
    jitter_hw = 8.5

    sh.draw_line((ax.x0, ax.y0), (ax.x0, ax.y1))
    sh.finish(color=COL_SPINE, width=0.70, closePath=False)
    sh.draw_line((ax.x0, ax.y1), (ax.x1, ax.y1))
    sh.finish(color=COL_SPINE, width=0.70, closePath=False)

    for tv in yticks:
        ty = y_of(tv)
        sh.draw_line((ax.x0 - 3.2, ty), (ax.x0, ty))
        sh.finish(color=COL_SPINE, width=0.70, closePath=False)

    for cx in (cx_mmf, cx_mac):
        sh.draw_line((cx, ax.y1), (cx, ax.y1 + 3.2))
        sh.finish(color=COL_SPINE, width=0.70, closePath=False)

    pts = []
    for vm, vg in val_pairs:
        xm = cx_mmf + rng.uniform(-jitter_hw, jitter_hw)
        xg = cx_mac + rng.uniform(-jitter_hw, jitter_hw)
        pts.append((xm, y_of(vm), xg, y_of(vg)))

    for xm, ym, xg, yg in pts:
        sh.draw_line((xm, ym), (xg, yg))
        sh.finish(color=COL_LINK, stroke_opacity=0.45, width=0.55, closePath=False)

    dot_r = 2.25
    for xm, ym, _, _ in pts:
        sh.draw_circle((xm, ym), dot_r)
        sh.finish(fill=COL_MMF, fill_opacity=0.92, color=WHITE, width=0.50)
    for _, _, xg, yg in pts:
        sh.draw_circle((xg, yg), dot_r)
        sh.finish(fill=COL_MAC, fill_opacity=0.92, color=WHITE, width=0.50)

    med_m = median([v[0] for v in val_pairs])
    med_g = median([v[1] for v in val_pairs])
    sh.draw_line((cx_mmf - bar_hw, y_of(med_m)), (cx_mmf + bar_hw, y_of(med_m)))
    sh.finish(color=COL_MED, width=1.60, closePath=False)
    sh.draw_line((cx_mac - bar_hw, y_of(med_g)), (cx_mac + bar_hw, y_of(med_g)))
    sh.finish(color=COL_MED, width=1.60, closePath=False)

    def draw_labels():
        page.insert_text((letter_x, ax.y0 - 6.8), panel_letter, fontname="DVSB", fontsize=12.0, color=BLACK)
        draw_text_centered(page, "DVS", font_reg, title, 0.5 * (ax.x0 + ax.x1), ax.y0 - 6.8, 10.0, COL_MED)
        for tv in yticks:
            draw_text_right(page, "DVS", font_reg, ytick_fmt(tv), ax.x0 - 5.5, y_of(tv) + 2.9, 8.5, COL_MED)
        draw_text_centered(page, "DVS", font_reg, "MMF", cx_mmf, ax.y1 + 12.5, 8.8, COL_MED)
        draw_text_centered(page, "DVS", font_reg, "MacSGP", cx_mac, ax.y1 + 12.5, 8.8, COL_MED)
        draw_text_rotated_90(
            page, "DVS", font_reg, ylabel, ylabel_x, 0.5 * (ax.y0 + ax.y1), 9.0, COL_MED
        )

    return draw_labels, (med_m, med_g)


def build_fig_s6(pairs: list[dict[str, Any]], out_pdf: Path, font_reg_path: str, font_bold_path: str):
    font_reg = fitz.Font(fontfile=font_reg_path)
    W, H = 606.0, 190.0
    doc, page = new_pdf14_doc(W, H)
    page.insert_font(fontname="DVS", fontfile=font_reg_path)
    page.insert_font(fontname="DVSB", fontfile=font_bold_path)

    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(0, 0, W, H))
    sh.finish(fill=WHITE, color=None)

    y0, y1 = 23.0, 167.0
    ax_w = 144.0
    ax_a = fitz.Rect(54.0, y0, 54.0 + ax_w, y1)
    ax_b = fitz.Rect(251.0, y0, 251.0 + ax_w, y1)
    ax_c = fitz.Rect(453.5, y0, 453.5 + ax_w, y1)

    rng = random.Random(20261212)

    max_rmse = max(max(p["pi_rmse"]) for p in pairs)
    a_ymax = max(0.199, max_rmse * 1.06)

    cb_a, med_a = draw_paired_panel(
        page, sh, font_reg, ax_a, "a", 7.5, "Cell-type proportions", "Proportion RMSE", 15.0,
        [p["pi_rmse"] for p in pairs], 0.0, a_ymax,
        [0.000, 0.025, 0.050, 0.075, 0.100, 0.125, 0.150, 0.175], lambda v: f"{v:.3f}", rng,
    )
    cb_b, med_b = draw_paired_panel(
        page, sh, font_reg, ax_b, "b", 215.0, "Gene loadings", "Mean absolute correlation", 222.5,
        [p["load_r"] for p in pairs], 0.20, 1.032, [0.2, 0.4, 0.6, 0.8, 1.0], lambda v: f"{v:.1f}", rng,
    )
    cb_c, med_c = draw_paired_panel(
        page, sh, font_reg, ax_c, "c", 412.0, "Spatial activities", "Mean oriented correlation", 419.5,
        [p["act_r"] for p in pairs], 0.30, 1.032, [0.30, 0.45, 0.60, 0.75, 0.90], lambda v: f"{v:.2f}", rng,
    )

    sh.commit()
    cb_a()
    cb_b()
    cb_c()

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.subset_fonts()
    doc.save(out_pdf, deflate=True, garbage=4)
    doc.close()
    assert out_pdf.read_bytes()[:9].startswith(b"%PDF-1.4")
    print(f"[SAVED] {out_pdf} ({os.path.getsize(out_pdf):,} B)")
    taus = sorted({p["mmf_tau"] for p in pairs if p["mmf_tau"] is not None})
    print(f"  Primary n={len(pairs)}, MMF tau={taus}")
    print(
        f"  Medians (MMF vs MacSGP): pi_rmse={med_a[0]:.4f}/{med_a[1]:.4f}, "
        f"load_r={med_b[0]:.4f}/{med_b[1]:.4f}, act_r={med_c[0]:.4f}/{med_c[1]:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired4-csv", type=Path, required=True, help="Path to 4-regime per_dataset_metrics.csv.")
    parser.add_argument("--output", type=Path, required=True, help="Output PDF path (e.g., FigS6_paired_recovery.pdf).")
    parser.add_argument("--expect-n", type=int, default=50, help="Expected number of primary replicates (default: 50).")
    parser.add_argument("--font-dir", type=Path, default=None, help="Optional directory containing DejaVuSans.ttf and DejaVuSans-Bold.ttf.")
    args = parser.parse_args()

    font_reg_path = resolve_dejavu_font("DejaVuSans.ttf", args.font_dir)
    font_bold_path = resolve_dejavu_font("DejaVuSans-Bold.ttf", args.font_dir)

    pairs = load_primary_pairs(args.paired4_csv, expect_n=args.expect_n)
    build_fig_s6(pairs, args.output, font_reg_path, font_bold_path)


if __name__ == "__main__":
    main()
