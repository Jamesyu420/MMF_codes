#!/usr/bin/env python3
"""Generate Supplementary Figures S1, S2, S3, and S4 (100% vector PDF-1.4).

Reads unified primary-50 rescoring outputs (`--rescore-dir`), representative seed
truth & MMF fits (either via `--truth-dir` + `--mmf-dir` from fresh runs, or via
a pre-bundled `--raw-fits-dir`), paired 4-regime metrics (`--paired4-csv`), and
baseline runtimes (`--runtime-csv`), and writes:
  - <output-dir>/FigS1_native_and_residual.pdf
  - <output-dir>/FigS2_runtime_boxplots.pdf
  - <output-dir>/FigS3_composition_by_type.pdf
  - <output-dir>/FigS4_program_recovery.pdf
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

# Minimal valid blank PDF-1.4 template (zero external file dependency)
MINIMAL_PDF14 = (
    b"%PDF-1.4\n"
    b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
    b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >> endobj\n"
    b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
    b"0000000058 00000 n \n0000000115 00000 n \n"
    b"trailer << /Size 4 /Root 1 0 R >>\nstartxref\n183\n%%EOF\n"
)

PAL_S145 = {
    "MMF": "#3679a3",
    "MacSGP": "#c85a53",
    "RCTD": "#74a28f",
    "STAMP": "#ce8a5c",
    "SpiceMix": "#8d7eae",
    "NMF": "#809595",
}
PAL_FIG1 = {
    "MMF": "#25627d",
    "MacSGP": "#c85a53",
    "RCTD": "#82ae9e",
    "STAMP": "#cc956b",
    "SpiceMix": "#9b8bb9",
    "NMF": "#a8aaac",
}

INK = (0x24 / 255, 0x37 / 255, 0x46 / 255)
INK_FIG1 = (0x22 / 255, 0x31 / 255, 0x3B / 255)
WHISKER_COL = (0x82 / 255, 0x92 / 255, 0x9D / 255)
WHISKER_FIG1 = (0x77 / 255, 0x77 / 255, 0x77 / 255)
MEDIAN_FIG1 = (0x33 / 255, 0x33 / 255, 0x33 / 255)
GRID_COL = (0xE5 / 255, 0xE5 / 255, 0xE5 / 255)
DIAG_COL = (0x7A / 255, 0x86 / 255, 0x8F / 255)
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


def hex_to_rgb01(h: str):
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def new_pdf14_doc(width: float, height: float):
    """Create a fresh blank PDF-1.4 document so pdflatex emits zero PDF-version warnings."""
    doc = fitz.open(stream=MINIMAL_PDF14, filetype="pdf")
    doc.delete_page(0)
    page = doc.new_page(width=width, height=height)
    return doc, page


def _resolve_first(base_dir: Path, patterns: tuple[str, ...], label: str) -> Path:
    tried = []
    for rel in patterns:
        p = base_dir / rel
        if p.is_file():
            return p
        tried.append(str(p))
    raise FileNotFoundError(f"Could not find {label}. Tried: {tried}")


def load_npz_numeric(path: Path, keys: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """Load numeric arrays from an .npz archive, safely ignoring string/Unicode metadata."""
    with np.load(path, allow_pickle=False) as d:
        names = keys if keys is not None else tuple(d.files)
        out: dict[str, np.ndarray] = {}
        for k in names:
            if k in d.files:
                arr = d[k]
                if arr.dtype.kind in ("f", "i", "u", "b"):
                    out[k] = np.asarray(arr, dtype=np.float64)
        return out


def _load_truth_h(
    seed: int,
    raw_fits_dir: Path | None,
    truth_dir: Path | None,
    truth_macsgp_dir: Path | None,
) -> list[list[float]]:
    if truth_dir is not None:
        p = _resolve_first(
            truth_dir,
            (
                f"input_{seed}/evaluation_only.npz",
                f"{seed}/evaluation_only.npz",
                f"{seed}.npz",
            ),
            f"truth NPZ for seed {seed}",
        )
    elif truth_macsgp_dir is not None:
        p = _resolve_first(truth_macsgp_dir, (f"{seed}.npz",), f"truth+MacSGP NPZ for seed {seed}")
    elif raw_fits_dir is not None:
        p = _resolve_first(
            raw_fits_dir,
            (
                f"truth_and_macsgp/{seed}.npz",
                f"inputs/input_{seed}/evaluation_only.npz",
                f"input_{seed}/evaluation_only.npz",
                f"{seed}/evaluation_only.npz",
            ),
            f"truth NPZ for seed {seed}",
        )
    else:
        raise ValueError("Provide --truth-dir, --truth-macsgp-dir, or --raw-fits-dir.")
    d = load_npz_numeric(p, keys=("h_true", "truth_h_true"))
    if "h_true" in d:
        return d["h_true"].tolist()
    if "truth_h_true" in d:
        return d["truth_h_true"].tolist()
    raise KeyError(f"Expected 'h_true' or 'truth_h_true' in {p}")


def _load_mmf_h(
    seed: int,
    raw_fits_dir: Path | None,
    mmf_dir: Path | None,
) -> list[list[float]]:
    if mmf_dir is not None:
        p = _resolve_first(
            mmf_dir,
            (
                f"{seed}.npz",
                f"sim_{seed}_MMF/final.npz",
                f"{seed}/final.npz",
            ),
            f"MMF NPZ for seed {seed}",
        )
    elif raw_fits_dir is not None:
        p = _resolve_first(
            raw_fits_dir,
            (
                f"mmf_tau009/{seed}.npz",
                f"mmf/{seed}.npz",
                f"mmf_tau009/sim_{seed}_MMF/final.npz",
                f"mmf/sim_{seed}_MMF/final.npz",
                f"sim_{seed}_MMF/final.npz",
                f"{seed}/final.npz",
            ),
            f"MMF NPZ for seed {seed}",
        )
    else:
        raise ValueError("Provide --mmf-dir or --raw-fits-dir.")
    d = load_npz_numeric(p, keys=("h_mean",))
    if "h_mean" not in d:
        raise KeyError(f"Expected 'h_mean' in {p}")
    return d["h_mean"].tolist()


def box_stats(vals):
    vs = sorted(vals)

    def q(p):
        idx = p * (len(vs) - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        return vs[lo] + (idx - lo) * (vs[hi] - vs[lo])

    q1, med, q3 = q(0.25), q(0.50), q(0.75)
    iqr = q3 - q1
    wlo = min(v for v in vs if v >= q1 - 1.5 * iqr)
    whi = max(v for v in vs if v <= q3 + 1.5 * iqr)
    return {"q1": q1, "med": med, "q3": q3, "wlo": wlo, "whi": whi}


def draw_text_centered(page, fontname, font_obj, text, cx, baseline_y, fontsize, color):
    w = font_obj.text_length(text, fontsize=fontsize)
    page.insert_text((cx - w / 2.0, baseline_y), text, fontname=fontname, fontsize=fontsize, color=color)


def draw_text_right(page, fontname, font_obj, text, rx, baseline_y, fontsize, color):
    w = font_obj.text_length(text, fontsize=fontsize)
    page.insert_text((rx - w, baseline_y), text, fontname=fontname, fontsize=fontsize, color=color)


def draw_text_rotated(page, fontname, font_obj, text, anchor_x, anchor_y, fontsize, color, angle_deg, ha="right"):
    rad = math.radians(angle_deg)
    tw = font_obj.text_length(text, fontsize=fontsize)
    ux, uy = math.cos(rad), -math.sin(rad)
    if ha == "right":
        start_x = anchor_x - tw * ux
        start_y = anchor_y - tw * uy
    elif ha == "center":
        start_x = anchor_x - 0.5 * tw * ux
        start_y = anchor_y - 0.5 * tw * uy
    else:
        start_x, start_y = anchor_x, anchor_y
    m = fitz.Matrix(angle_deg)
    page.insert_text(
        (start_x, start_y),
        text,
        fontname=fontname,
        fontsize=fontsize,
        color=color,
        morph=(fitz.Point(start_x, start_y), m),
    )


def draw_boxplot_vec(
    shape,
    cx,
    bw,
    stats,
    y_of,
    color_rgb,
    fill_opacity,
    median_color,
    whisker_color,
    whisker_lw=0.65,
    median_lw=1.0,
    box_edge=False,
    box_edge_lw=0.65,
):
    y_q1 = y_of(stats["q1"])
    y_q3 = y_of(stats["q3"])
    y_med = y_of(stats["med"])
    y_wlo = y_of(stats["wlo"])
    y_whi = y_of(stats["whi"])
    top_y = min(y_q1, y_q3)
    bot_y = max(y_q1, y_q3)
    if bot_y - top_y < 0.35:
        mid = 0.5 * (top_y + bot_y)
        top_y, bot_y = mid - 0.175, mid + 0.175
    rect = fitz.Rect(cx - bw / 2.0, top_y, cx + bw / 2.0, bot_y)
    shape.draw_rect(rect)
    shape.finish(
        fill=color_rgb,
        fill_opacity=fill_opacity,
        color=(color_rgb if box_edge else None),
        stroke_opacity=(0.85 if box_edge else 1.0),
        width=(box_edge_lw if box_edge else 0),
    )
    cap_w = bw * 0.50
    for p0, p1 in [
        ((cx, bot_y), (cx, y_wlo)),
        ((cx, top_y), (cx, y_whi)),
        ((cx - cap_w / 2.0, y_wlo), (cx + cap_w / 2.0, y_wlo)),
        ((cx - cap_w / 2.0, y_whi), (cx + cap_w / 2.0, y_whi)),
    ]:
        shape.draw_line(p0, p1)
        shape.finish(color=whisker_color, width=whisker_lw, closePath=False)
    shape.draw_line((cx - bw / 2.0, y_med), (cx + bw / 2.0, y_med))
    shape.finish(color=median_color, width=median_lw, closePath=False)


def draw_jitter_dots(shape, cx, jitter_half_w, vals, y_of, color_rgb, radius, fill_opacity, rng):
    for v in vals:
        dx = rng.uniform(-jitter_half_w, jitter_half_w)
        shape.draw_circle((cx + dx, y_of(v)), radius)
    shape.finish(fill=color_rgb, fill_opacity=fill_opacity, color=None, width=0)


def load_finalized_data(rescore_dir: Path, paired4_csv: Path, runtime_csv: Path):
    """Load unified primary-50 rescore CSVs and runtimes."""
    rmse = {"MMF": [], "RCTD": [], "MacSGP": []}
    with (rescore_dir / "primary50_per_seed_metrics.csv").open() as f:
        for r in csv.DictReader(f):
            m = r["method"]
            if m in rmse:
                rmse[m].append((int(r["seed"]), float(r["composition_rmse"])))
    rmse = {m: [v for _, v in sorted(vs)] for m, vs in rmse.items()}
    for m, vs in rmse.items():
        assert len(vs) == 50, f"Expected 50 RMSE values for {m}, got {len(vs)}"

    pi_by_type = {m: {c: [] for c in range(5)} for m in ("MMF", "MacSGP", "RCTD", "STAMP", "SpiceMix", "NMF")}
    with (rescore_dir / "primary50_per_type_composition.csv").open() as f:
        for r in csv.DictReader(f):
            pi_by_type[r["method"]][int(r["cell_type"])].append((int(r["seed"]), float(r["composition_r"])))
    for m in pi_by_type:
        for c in range(5):
            pi_by_type[m][c] = [v for _, v in sorted(pi_by_type[m][c])]
            assert len(pi_by_type[m][c]) == 50

    w_by_prog = {m: {p: [] for p in range(5)} for m in ("MMF", "MacSGP", "STAMP", "SpiceMix", "NMF")}
    h_by_prog = {m: {p: [] for p in range(5)} for m in ("MMF", "MacSGP", "STAMP", "SpiceMix", "NMF")}
    with (rescore_dir / "primary50_per_program_recovery.csv").open() as f:
        for r in csv.DictReader(f):
            m = r["method"]
            p = int(r["true_program"])
            sd = int(r["seed"])
            w_by_prog[m][p].append((sd, float(r["loading_abs_r"])))
            h_by_prog[m][p].append((sd, float(r["oriented_activity_r"])))
    for m in w_by_prog:
        for p in range(5):
            w_by_prog[m][p] = [v for _, v in sorted(w_by_prog[m][p])]
            h_by_prog[m][p] = [v for _, v in sorted(h_by_prog[m][p])]
            assert len(w_by_prog[m][p]) == 50 and len(h_by_prog[m][p]) == 50

    rt_sec = {"MMF": [], "MacSGP": [], "STAMP": [], "SpiceMix": [], "NMF": []}
    with paired4_csv.open() as f:
        for r in csv.DictReader(f):
            if r["regime"] == "primary_gradient" and r["method"] in ("MMF", "MacSGP"):
                rt_sec[r["method"]].append((int(r["seed"]), float(r["runtime_sec"])))
    with runtime_csv.open() as f:
        for r in csv.DictReader(f):
            if r["method"] in ("STAMP", "SpiceMix", "NMF"):
                rt_sec[r["method"]].append((int(r["seed"]), float(r["seconds"])))
    rt_sec = {m: [v for _, v in sorted(vs)] for m, vs in rt_sec.items()}
    for m, vs in rt_sec.items():
        assert len(vs) == 50, f"Expected 50 runtimes for {m}, got {len(vs)}"

    print("[OK] Loaded finalized primary-50 rescore CSVs & runtimes (50 replicates each).")
    return {"rmse": rmse, "pi_by_type": pi_by_type, "w_by_prog": w_by_prog, "h_by_prog": h_by_prog, "rt_sec": rt_sec}


def build_fig_s1(
    data,
    rescore_dir: Path,
    raw_fits_dir: Path | None,
    out_dir: Path,
    font_reg_path: str,
    font_bold_path: str,
    seed: int = 2026102901,
    truth_dir: Path | None = None,
    mmf_dir: Path | None = None,
    truth_macsgp_dir: Path | None = None,
):
    font_reg = fitz.Font(fontfile=font_reg_path)
    W, H = 582.50, 323.0
    doc, page = new_pdf14_doc(W, H)
    page.insert_font(fontname="DVS", fontfile=font_reg_path)
    page.insert_font(fontname="DVSB", fontfile=font_bold_path)

    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(0, 0, W, H))
    sh.finish(fill=WHITE, color=None)

    det = json.loads((rescore_dir / f"seed_{seed}_details.json").read_text())
    t_h = _load_truth_h(seed, raw_fits_dir, truth_dir, truth_macsgp_dir)
    f_h = _load_mmf_h(seed, raw_fits_dir, mmf_dir)

    panel_rects = [
        fitz.Rect(49.84, 21.85, 188.12, 122.16),
        fitz.Rect(243.43, 21.85, 381.71, 122.16),
        fitz.Rect(437.02, 21.85, 575.30, 122.16),
        fitz.Rect(49.84, 187.37, 188.12, 287.68),
        fitz.Rect(243.43, 187.37, 381.71, 287.68),
    ]
    prog_titles = ["T1 P1", "T2 P1", "T2 P2", "T4 P1", "T5 P1"]
    col_mmf = hex_to_rgb01(PAL_S145["MMF"])

    scatter_meta = []
    for p_idx in range(5):
        ax = panel_rects[p_idx]
        rec = det["programs"]["MMF"][p_idx]
        q = int(rec["matched_factor"])
        sgn = int(rec["sign"])
        xs = t_h[p_idx]
        ys = [sgn * v for v in f_h[q]]

        lo = min(min(xs), min(ys))
        hi = max(max(xs), max(ys))
        pad = 0.08 * (hi - lo)
        vmin, vmax = lo - pad, hi + pad
        ticks = [t for t in (-15, 0, 15) if vmin <= t <= vmax]

        def x_of(v, a=ax, lo_=vmin, hi_=vmax):
            return a.x0 + (v - lo_) / (hi_ - lo_) * a.width

        def y_of(v, a=ax, lo_=vmin, hi_=vmax):
            return a.y1 - (v - lo_) / (hi_ - lo_) * a.height

        sh.draw_line((x_of(vmin), y_of(vmin)), (x_of(vmax), y_of(vmax)))
        sh.finish(color=DIAG_COL, width=0.70, closePath=False)

        for xv, yv in zip(xs, ys):
            sh.draw_circle((x_of(xv), y_of(yv)), 1.05)
        sh.finish(fill=col_mmf, fill_opacity=0.62, color=None, width=0)

        sh.draw_line((ax.x0, ax.y0), (ax.x0, ax.y1))
        sh.finish(color=BLACK, width=0.65, closePath=False)
        sh.draw_line((ax.x0, ax.y1), (ax.x1, ax.y1))
        sh.finish(color=BLACK, width=0.65, closePath=False)
        for tv in ticks:
            tx, ty = x_of(tv), y_of(tv)
            sh.draw_line((ax.x0 - 3.5, ty), (ax.x0, ty))
            sh.finish(color=BLACK, width=0.65, closePath=False)
            sh.draw_line((tx, ax.y1), (tx, ax.y1 + 3.5))
            sh.finish(color=BLACK, width=0.65, closePath=False)

        scatter_meta.append((ax, prog_titles[p_idx], ticks, vmin, vmax))

    # Panel (b): Proportion RMSE
    ax_b = fitz.Rect(437.02, 187.37, 575.30, 287.68)
    b_ymin, b_ymax = 0.0, 0.205
    b_ticks = [0.00, 0.05, 0.10, 0.15, 0.20]

    def y_of_b(v):
        return ax_b.y1 - (v - b_ymin) / (b_ymax - b_ymin) * ax_b.height

    for tv in b_ticks:
        ty = y_of_b(tv)
        sh.draw_line((ax_b.x0, ty), (ax_b.x1, ty))
        sh.finish(color=GRID_COL, width=0.55, closePath=False)
        sh.draw_line((ax_b.x0 - 3.5, ty), (ax_b.x0, ty))
        sh.finish(color=BLACK, width=0.65, closePath=False)

    methods_b = ["MMF", "RCTD", "MacSGP"]
    step_b = ax_b.width / len(methods_b)
    bw_b = step_b * 0.50
    rng = random.Random(20261207)

    for idx, m in enumerate(methods_b):
        cx = ax_b.x0 + (idx + 0.5) * step_b
        col = hex_to_rgb01(PAL_S145[m])
        st = box_stats(data["rmse"][m])
        draw_boxplot_vec(
            sh, cx, bw_b, st, y_of_b, col, 0.24, INK, WHISKER_COL,
            whisker_lw=0.65, median_lw=1.05, box_edge=True, box_edge_lw=0.65,
        )
        draw_jitter_dots(sh, cx, step_b * 0.16, data["rmse"][m], y_of_b, col, 1.45, 0.60, rng)
        sh.draw_line((cx, ax_b.y1), (cx, ax_b.y1 + 3.5))
        sh.finish(color=BLACK, width=0.65, closePath=False)

    sh.draw_line((ax_b.x0, ax_b.y0), (ax_b.x0, ax_b.y1))
    sh.finish(color=BLACK, width=0.65, closePath=False)
    sh.draw_line((ax_b.x0, ax_b.y1), (ax_b.x1, ax_b.y1))
    sh.finish(color=BLACK, width=0.65, closePath=False)
    sh.commit()

    page.insert_text((33.25, 15.55), "a", fontname="DVSB", fontsize=11.0, color=BLACK)
    for p_idx, (ax, title, ticks, vmin, vmax) in enumerate(scatter_meta):
        draw_text_centered(page, "DVS", font_reg, title, 0.5 * (ax.x0 + ax.x1), ax.y0 - 6.0, 10.0, INK)
        for tv in ticks:
            tx = ax.x0 + (tv - vmin) / (vmax - vmin) * ax.width
            ty = ax.y1 - (tv - vmin) / (vmax - vmin) * ax.height
            lbl = f"\u2212{abs(tv)}" if tv < 0 else str(tv)
            draw_text_right(page, "DVS", font_reg, lbl, ax.x0 - 6.0, ty + 2.8, 8.0, BLACK)
            draw_text_centered(page, "DVS", font_reg, lbl, tx, ax.y1 + 13.0, 8.0, BLACK)
        draw_text_centered(page, "DVS", font_reg, "True activity", 0.5 * (ax.x0 + ax.x1), ax.y1 + 26.5, 9.0, INK)
        if p_idx in (0, 3):
            draw_text_rotated(page, "DVS", font_reg, "Estimated activity", 18.0, 0.5 * (ax.y0 + ax.y1), 9.0, INK, 90.0, ha="center")

    for tv in b_ticks:
        draw_text_right(page, "DVS", font_reg, f"{tv:.2f}", ax_b.x0 - 6.0, y_of_b(tv) + 2.8, 8.0, BLACK)
    for idx, m in enumerate(methods_b):
        cx = ax_b.x0 + (idx + 0.5) * step_b
        draw_text_centered(page, "DVS", font_reg, m, cx, 300.76, 8.0, BLACK)
    draw_text_centered(page, "DVS", font_reg, "Proportion RMSE", 0.5 * (ax_b.x0 + ax_b.x1), 181.37, 10.0, INK)
    page.insert_text((420.43, 181.07), "b", fontname="DVSB", fontsize=11.0, color=BLACK)
    draw_text_rotated(page, "DVS", font_reg, "Composition RMSE", 401.22, 0.5 * (ax_b.y0 + ax_b.y1), 9.0, INK, 90.0, ha="center")

    out_path = out_dir / "FigS1_native_and_residual.pdf"
    doc.subset_fonts()
    doc.save(out_path, deflate=True, garbage=4)
    doc.close()
    print(f"[SAVED] {out_path} ({os.path.getsize(out_path):,} B)")


def build_fig_s2(data, out_dir: Path, font_reg_path: str):
    font_reg = fitz.Font(fontfile=font_reg_path)
    methods = ["MMF", "MacSGP", "STAMP", "SpiceMix", "NMF"]
    rt = {m: [math.log10(s / 60.0) for s in data["rt_sec"][m]] for m in methods}

    W, H = 264.0, 188.0
    doc, page = new_pdf14_doc(W, H)
    page.insert_font(fontname="DVS", fontfile=font_reg_path)

    ax = fitz.Rect(42.0, 22.0, 254.0, 149.0)
    ymin, ymax = -2.0, 2.0
    ticks = [-2, -1, 0, 1, 2]

    def y_of(v):
        return ax.y1 - (v - ymin) / (ymax - ymin) * ax.height

    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(0, 0, W, H))
    sh.finish(fill=WHITE, color=None)

    for tv in ticks:
        ty = y_of(tv)
        sh.draw_line((ax.x0, ty), (ax.x1, ty))
        sh.finish(color=GRID_COL, width=0.5, closePath=False)
        sh.draw_line((ax.x0 - 3.5, ty), (ax.x0, ty))
        sh.finish(color=BLACK, width=0.65, closePath=False)

    step = ax.width / len(methods)
    bw = step * 0.50
    rng = random.Random(202612071)

    for idx, m in enumerate(methods):
        cx = ax.x0 + (idx + 0.5) * step
        col = hex_to_rgb01(PAL_FIG1[m])
        st = box_stats(rt[m])
        draw_boxplot_vec(sh, cx, bw, st, y_of, col, 0.25, MEDIAN_FIG1, WHISKER_FIG1, whisker_lw=0.7, median_lw=1.1, box_edge=False)
        draw_jitter_dots(sh, cx, step * 0.16, rt[m], y_of, col, 1.55, 0.65, rng)
        sh.draw_line((cx, ax.y1), (cx, ax.y1 + 3.5))
        sh.finish(color=BLACK, width=0.65, closePath=False)

    sh.draw_line((ax.x0, ax.y0), (ax.x0, ax.y1))
    sh.finish(color=BLACK, width=0.65, closePath=False)
    sh.draw_line((ax.x0, ax.y1), (ax.x1, ax.y1))
    sh.finish(color=BLACK, width=0.65, closePath=False)
    sh.commit()

    for tv in ticks:
        ty = y_of(tv)
        lbl = f"\u2212{abs(tv)}" if tv < 0 else str(tv)
        draw_text_right(page, "DVS", font_reg, lbl, ax.x0 - 6.0, ty + 2.8, 8.0, BLACK)
    for idx, m in enumerate(methods):
        cx = ax.x0 + (idx + 0.5) * step
        draw_text_rotated(page, "DVS", font_reg, m, cx + 2.0, ax.y1 + 11.0, 8.0, BLACK, 24.0, ha="right")

    draw_text_centered(page, "DVS", font_reg, "Runtime", 0.5 * (ax.x0 + ax.x1), 14.0, 10.0, INK_FIG1)
    cy = 0.5 * (ax.y0 + ax.y1)
    w1 = font_reg.text_length("log", fontsize=9.0)
    w2 = font_reg.text_length("10", fontsize=6.3)
    w3 = font_reg.text_length(" (minutes)", fontsize=9.0)
    tot = w1 + w2 + w3
    y_start = cy + tot / 2.0
    m90 = fitz.Matrix(90)
    page.insert_text((14.0, y_start), "log", fontname="DVS", fontsize=9.0, color=INK_FIG1, morph=(fitz.Point(14.0, y_start), m90))
    page.insert_text((15.8, y_start - w1), "10", fontname="DVS", fontsize=6.3, color=INK_FIG1, morph=(fitz.Point(15.8, y_start - w1), m90))
    page.insert_text((14.0, y_start - w1 - w2), " (minutes)", fontname="DVS", fontsize=9.0, color=INK_FIG1, morph=(fitz.Point(14.0, y_start - w1 - w2), m90))

    out_path = out_dir / "FigS2_runtime_boxplots.pdf"
    doc.subset_fonts()
    doc.save(out_path, deflate=True, garbage=4)
    doc.close()
    print(f"[SAVED] {out_path} ({os.path.getsize(out_path):,} B)")


def build_fig_s3(data, out_dir: Path, font_reg_path: str, font_bold_path: str):
    font_reg = fitz.Font(fontfile=font_reg_path)
    panels = [
        {"bg": fitz.Rect(39.65, 23.39, 206.30, 162.22), "y_top": 26.92, "y_bot": 144.58},
        {"bg": fitz.Rect(232.30, 23.39, 398.95, 162.22), "y_top": 26.92, "y_bot": 144.58},
        {"bg": fitz.Rect(424.95, 23.39, 591.60, 162.22), "y_top": 26.92, "y_bot": 144.58},
        {"bg": fitz.Rect(39.65, 224.99, 206.30, 363.82), "y_top": 228.52, "y_bot": 346.18},
        {"bg": fitz.Rect(232.30, 224.99, 398.95, 363.82), "y_top": 228.52, "y_bot": 346.18},
    ]

    W, H = 598.8, 411.6
    doc, page = new_pdf14_doc(W, H)
    page.insert_font(fontname="DVS", fontfile=font_reg_path)
    page.insert_font(fontname="DVSB", fontfile=font_bold_path)

    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(0, 0, W, H))
    sh.finish(fill=WHITE, color=None)

    titles = ["Type 1", "Type 2", "Type 3 (no program)", "Type 4", "Type 5"]
    letters = ["a", "b", "c", "d", "e"]
    methods = ["MMF", "MacSGP", "RCTD", "STAMP", "SpiceMix", "NMF"]
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    rng = random.Random(202612072)

    for pi in range(5):
        pinfo = panels[pi]
        bg = pinfo["bg"]
        y_top, y_bot = pinfo["y_top"], pinfo["y_bot"]

        def y_of(v, yt=y_top, yb=y_bot):
            return yt + (1.0 - v) * (yb - yt)

        for tv in ticks:
            ty = y_of(tv)
            sh.draw_line((bg.x0, ty), (bg.x1, ty))
            sh.finish(color=GRID_COL, width=0.5, closePath=False)
            sh.draw_line((bg.x0 - 3.5, ty), (bg.x0, ty))
            sh.finish(color=BLACK, width=0.65, closePath=False)

        step = bg.width / len(methods)
        bw = step * 0.52

        for idx, m in enumerate(methods):
            cx = bg.x0 + (idx + 0.5) * step
            col = hex_to_rgb01(PAL_S145[m])
            vals = data["pi_by_type"][m][pi]
            st = box_stats(vals)
            draw_boxplot_vec(sh, cx, bw, st, y_of, col, 0.22, INK, WHISKER_COL, whisker_lw=0.65, median_lw=1.0, box_edge=False)
            draw_jitter_dots(sh, cx, step * 0.17, vals, y_of, col, 1.25, 0.58, rng)
            sh.draw_line((cx, bg.y1), (cx, bg.y1 + 3.5))
            sh.finish(color=BLACK, width=0.65, closePath=False)

        sh.draw_line((bg.x0, bg.y0), (bg.x0, bg.y1))
        sh.finish(color=BLACK, width=0.65, closePath=False)
        sh.draw_line((bg.x0, bg.y1), (bg.x1, bg.y1))
        sh.finish(color=BLACK, width=0.65, closePath=False)

    sh.commit()

    for pi in range(5):
        pinfo = panels[pi]
        bg = pinfo["bg"]
        y_top, y_bot = pinfo["y_top"], pinfo["y_bot"]

        def y_of(v, yt=y_top, yb=y_bot):
            return yt + (1.0 - v) * (yb - yt)

        if pi in (0, 3):
            for tv in ticks:
                draw_text_right(page, "DVS", font_reg, f"{tv:.1f}", bg.x0 - 6.0, y_of(tv) + 2.8, 8.0, BLACK)
            draw_text_rotated(page, "DVS", font_reg, "Composition-pattern correlation", 14.0, 0.5 * (bg.y0 + bg.y1), 9.0, INK, 90.0, ha="center")

        step = bg.width / len(methods)
        for idx, m in enumerate(methods):
            cx = bg.x0 + (idx + 0.5) * step
            draw_text_rotated(page, "DVS", font_reg, m, cx + 1.5, bg.y1 + 8.5, 8.0, BLACK, 55.0, ha="right")

        draw_text_centered(page, "DVS", font_reg, titles[pi], 0.5 * (bg.x0 + bg.x1), bg.y0 - 6.0, 10.0, INK)
        page.insert_text((bg.x0 - 20.0, bg.y0 - 7.8), letters[pi], fontname="DVSB", fontsize=11.0, color=BLACK)

    out_path = out_dir / "FigS3_composition_by_type.pdf"
    doc.subset_fonts()
    doc.save(out_path, deflate=True, garbage=4)
    doc.close()
    print(f"[SAVED] {out_path} ({os.path.getsize(out_path):,} B)")


def build_fig_s4(data, out_dir: Path, font_reg_path: str, font_bold_path: str):
    font_reg = fitz.Font(fontfile=font_reg_path)
    x_spans = [
        (51.45, 145.63),
        (162.94, 257.13),
        (274.43, 368.62),
        (385.92, 480.11),
        (497.42, 591.60),
    ]
    panels = []
    for x0, x1 in x_spans:
        panels.append({"bg": fitz.Rect(x0, 22.70, x1, 144.18), "y_top": 26.07, "y_bot": 138.55})
    for x0, x1 in x_spans:
        panels.append({"bg": fitz.Rect(x0, 206.35, x1, 327.82), "y_top": 208.74, "y_bot": 318.00})

    W, H = 598.8, 375.6
    doc, page = new_pdf14_doc(W, H)
    page.insert_font(fontname="DVS", fontfile=font_reg_path)
    page.insert_font(fontname="DVSB", fontfile=font_bold_path)

    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(0, 0, W, H))
    sh.finish(fill=WHITE, color=None)

    col_titles = ["T1 P1", "T2 P1", "T2 P2", "T4 P1", "T5 P1"]
    methods = ["MMF", "MacSGP", "STAMP", "SpiceMix", "NMF"]
    rng = random.Random(202612073)

    for pi in range(10):
        row = pi // 5
        col_i = pi % 5
        pinfo = panels[pi]
        bg = pinfo["bg"]
        y_top, y_bot = pinfo["y_top"], pinfo["y_bot"]
        if row == 0:
            v_top, v_bot = 1.0, 0.0
            ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        else:
            v_top, v_bot = 1.0, -0.25
            ticks = [-0.25, 0.00, 0.25, 0.50, 0.75, 1.00]

        def y_of(v, yt=y_top, yb=y_bot, vt=v_top, vb=v_bot):
            return yt + (vt - v) / (vt - vb) * (yb - yt)

        for tv in ticks:
            ty = y_of(tv)
            sh.draw_line((bg.x0, ty), (bg.x1, ty))
            sh.finish(color=GRID_COL, width=0.5, closePath=False)
            sh.draw_line((bg.x0 - 3.5, ty), (bg.x0, ty))
            sh.finish(color=BLACK, width=0.65, closePath=False)

        step = bg.width / len(methods)
        bw = step * 0.52

        for idx, m in enumerate(methods):
            cx = bg.x0 + (idx + 0.5) * step
            col = hex_to_rgb01(PAL_S145[m])
            vals = data["w_by_prog"][m][col_i] if row == 0 else data["h_by_prog"][m][col_i]
            st = box_stats(vals)
            draw_boxplot_vec(sh, cx, bw, st, y_of, col, 0.22, INK, WHISKER_COL, whisker_lw=0.65, median_lw=1.0, box_edge=False)
            draw_jitter_dots(sh, cx, step * 0.17, vals, y_of, col, 1.15, 0.58, rng)
            sh.draw_line((cx, bg.y1), (cx, bg.y1 + 3.5))
            sh.finish(color=BLACK, width=0.65, closePath=False)

        sh.draw_line((bg.x0, bg.y0), (bg.x0, bg.y1))
        sh.finish(color=BLACK, width=0.65, closePath=False)
        sh.draw_line((bg.x0, bg.y1), (bg.x1, bg.y1))
        sh.finish(color=BLACK, width=0.65, closePath=False)

    sh.commit()

    for pi in range(10):
        row = pi // 5
        col_i = pi % 5
        pinfo = panels[pi]
        bg = pinfo["bg"]
        y_top, y_bot = pinfo["y_top"], pinfo["y_bot"]
        if row == 0:
            v_top, v_bot = 1.0, 0.0
            ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            fmt = lambda v: f"{v:.1f}"
        else:
            v_top, v_bot = 1.0, -0.25
            ticks = [-0.25, 0.00, 0.25, 0.50, 0.75, 1.00]
            fmt = lambda v: f"\u2212{abs(v):.2f}" if v < 0 else f"{v:.2f}"

        def y_of(v, yt=y_top, yb=y_bot, vt=v_top, vb=v_bot):
            return yt + (vt - v) / (vt - vb) * (yb - yt)

        if col_i == 0:
            for tv in ticks:
                draw_text_right(page, "DVS", font_reg, fmt(tv), bg.x0 - 6.0, y_of(tv) + 2.8, 8.0, BLACK)
            page.insert_text((40.15, bg.y0 - 7.1), "a" if row == 0 else "b", fontname="DVSB", fontsize=11.0, color=BLACK)
            ylabel = "Loading similarity" if row == 0 else "Activity correlation"
            draw_text_rotated(page, "DVS", font_reg, ylabel, 16.0 if row == 1 else 25.0, 0.5 * (bg.y0 + bg.y1), 9.0, INK, 90.0, ha="center")

        if row == 0:
            draw_text_centered(page, "DVS", font_reg, col_titles[col_i], 0.5 * (bg.x0 + bg.x1), bg.y0 - 6.0, 10.0, INK)

        step = bg.width / len(methods)
        for idx, m in enumerate(methods):
            cx = bg.x0 + (idx + 0.5) * step
            draw_text_rotated(page, "DVS", font_reg, m, cx + 1.5, bg.y1 + 8.0, 7.6, BLACK, 55.0, ha="right")

    out_path = out_dir / "FigS4_program_recovery.pdf"
    doc.subset_fonts()
    doc.save(out_path, deflate=True, garbage=4)
    doc.close()
    print(f"[SAVED] {out_path} ({os.path.getsize(out_path):,} B)")


def verify_outputs(out_dir: Path):
    for fn in [
        "FigS1_native_and_residual.pdf",
        "FigS2_runtime_boxplots.pdf",
        "FigS3_composition_by_type.pdf",
        "FigS4_program_recovery.pdf",
    ]:
        p = out_dir / fn
        hdr = p.read_bytes()[:9]
        assert hdr.startswith(b"%PDF-1.4"), f"{fn} header is {hdr!r}, expected %PDF-1.4"
        doc = fitz.open(p)
        imgs = doc[0].get_images(full=True)
        assert len(imgs) == 0, f"{fn} has {len(imgs)} images, expected 0"
        fonts = doc[0].get_fonts(full=True)
        for f in fonts:
            assert "+" in f[3], f"{fn} has unsubsetted font {f[3]}"
        doc.close()
    print("[OK] Verified all 4 PDFs: %PDF-1.4, all fonts subsetted, 100% vector (0 raster images).")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rescore-dir", type=Path, required=True, help="Directory containing unified primary-50 rescore CSVs and seed_2026102901_details.json.")
    p.add_argument("--raw-fits-dir", type=Path, default=None, help="Optional combined directory containing truth_and_macsgp/ and mmf_tau009/ (or mmf/) NPZ fits.")
    p.add_argument("--truth-dir", type=Path, default=None, help="Alternative to --raw-fits-dir: directory containing input_<seed>/evaluation_only.npz.")
    p.add_argument("--truth-macsgp-dir", type=Path, default=None, help="Alternative to --truth-dir: directory containing combined truth+MacSGP <seed>.npz files.")
    p.add_argument("--mmf-dir", type=Path, default=None, help="Alternative to --raw-fits-dir: directory containing MMF <seed>.npz or sim_<seed>_MMF/final.npz.")
    p.add_argument("--paired4-csv", type=Path, required=True, help="Path to 4-regime per_dataset_metrics.csv (for MMF & MacSGP runtimes in Fig S2).")
    p.add_argument("--runtime-csv", type=Path, required=True, help="Path to runtime_source.csv (for STAMP, SpiceMix, NMF runtimes in Fig S2).")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for FigS1..FigS4 PDFs.")
    p.add_argument("--seed", type=int, default=2026102901, help="Representative seed for Fig S1a (default: 2026102901).")
    p.add_argument("--font-dir", type=Path, default=None, help="Optional directory containing DejaVuSans.ttf and DejaVuSans-Bold.ttf.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.raw_fits_dir is None and ((args.truth_dir is None and args.truth_macsgp_dir is None) or args.mmf_dir is None):
        raise ValueError("Provide --raw-fits-dir OR both (--truth-dir or --truth-macsgp-dir) and --mmf-dir.")
    font_reg_path = resolve_dejavu_font("DejaVuSans.ttf", args.font_dir)
    font_bold_path = resolve_dejavu_font("DejaVuSans-Bold.ttf", args.font_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_finalized_data(args.rescore_dir, args.paired4_csv, args.runtime_csv)
    build_fig_s1(
        data,
        args.rescore_dir,
        args.raw_fits_dir,
        args.output_dir,
        font_reg_path,
        font_bold_path,
        seed=args.seed,
        truth_dir=args.truth_dir,
        mmf_dir=args.mmf_dir,
        truth_macsgp_dir=args.truth_macsgp_dir,
    )
    build_fig_s2(data, args.output_dir, font_reg_path)
    build_fig_s3(data, args.output_dir, font_reg_path, font_bold_path)
    build_fig_s4(data, args.output_dir, font_reg_path, font_bold_path)
    verify_outputs(args.output_dir)
    print("[DONE] Generated Figs S1-S4 cleanly.")


if __name__ == "__main__":
    main()
