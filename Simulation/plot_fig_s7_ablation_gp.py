#!/usr/bin/env python3
"""Generate Supplementary Figure S7 (PDF-1.4, vector graphics + lossless spatial maps):
Known-rank GP spatial prior ablation (2x2 layout):
  (a) Composition Error across Regimes (Mean +/- SE)
  (b) Type-2 Loading Recovery (Mean +/- SE)
  (c) L = 6k, T2-P1 spatial activity maps (Truth, Nystrom GP, NoGP)
  (d) L = 6k, T2-P2 spatial activity maps (Truth, Nystrom GP, NoGP)

Supports two modes for panels (c)-(d):
  1. Direct from raw NPZ fits (`--ablation-fits-dir` or explicit `--truth-npz`,
     `--nystrom-npz`, `--nogp-npz`): matches Type-2 programs, computes exact
     overall correlations r, and renders crisp lossless spatial heatmaps in memory.
  2. Pre-rendered PNG directory (`--heatmap-dir` containing
     `{p1,p2}_{truth,nystrom,nogp}.png`, with optional `--r-labels`).
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import os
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

# Exact matplotlib tab10 colors used in Fig_ablation_GP
C_NYSTROM = (0x1F / 255.0, 0x77 / 255.0, 0xB4 / 255.0)  # #1f77b4
C_FULLGP = (0x2C / 255.0, 0xA0 / 255.0, 0x2C / 255.0)   # #2ca02c
C_NOGP = (0xFF / 255.0, 0x7F / 255.0, 0x0E / 255.0)     # #ff7f0e
BLACK = (0.0, 0.0, 0.0)
GRID_COL = (0.85, 0.85, 0.85)
SPINE_COL = (0.15, 0.15, 0.15)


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


def blend_with_white(rgb: tuple[float, float, float], alpha: float) -> tuple[float, float, float]:
    return tuple(alpha * c + (1.0 - alpha) * 1.0 for c in rgb)


def new_pdf14_doc(width: float, height: float):
    doc = fitz.open(stream=MINIMAL_PDF14, filetype="pdf")
    doc.delete_page(0)
    page = doc.new_page(width=width, height=height)
    return doc, page


def measure_runs(font_map: dict[str, fitz.Font], runs: list[tuple[str, str, float, float]]) -> float:
    return sum(font_map[fn].text_length(txt, fontsize=fs) for fn, txt, fs, _ in runs)


def draw_runs(page, font_map: dict[str, fitz.Font], runs: list[tuple[str, str, float, float]], x: float, y: float, color=BLACK, align: str = "left"):
    total_w = measure_runs(font_map, runs)
    if align == "center":
        cx = x - 0.5 * total_w
    elif align == "right":
        cx = x - total_w
    else:
        cx = x
    for fn, txt, fs, dy in runs:
        page.insert_text(
            fitz.Point(cx, y + dy),
            txt,
            fontname=fn,
            fontsize=fs,
            color=color,
        )
        cx += font_map[fn].text_length(txt, fontsize=fs)
    return total_w


def draw_rotated_ylabel(page, font_map: dict[str, fitz.Font], runs: list[tuple[str, str, float, float]], x: float, cy: float, color=BLACK, hat_idx: int | None = None):
    total_w = measure_runs(font_map, runs)
    cur_y = cy + 0.5 * total_w
    for idx, (fn, txt, fs, dy) in enumerate(runs):
        w = font_map[fn].text_length(txt, fontsize=fs)
        page.insert_text(
            fitz.Point(x + dy, cur_y),
            txt,
            fontname=fn,
            fontsize=fs,
            color=color,
            rotate=90,
        )
        if hat_idx is not None and idx == hat_idx:
            mid_y = cur_y - 0.5 * w - 0.65
            hat_x_base = x + dy - fs * 0.80
            hat_x_peak = x + dy - fs * 1.02
            page.draw_polyline(
                [
                    fitz.Point(hat_x_base, mid_y + fs * 0.28),
                    fitz.Point(hat_x_peak, mid_y),
                    fitz.Point(hat_x_base, mid_y - fs * 0.28),
                ],
                color=color,
                width=0.65,
                lineCap=1,
                lineJoin=1,
            )
        cur_y -= w


def load_stats(csv_path: Path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    regimes = ["L6000_eps015", "L12000_eps015", "L24000_eps015", "L24000_eps030"]
    methods = ["MMF-NystromGP", "MMF-FullGP", "MMF-NoGP"]
    stats: dict[str, dict[str, dict[str, tuple[float, float]]]] = {}
    for metric in ("pi_rmse", "w_abs_cos_type2"):
        stats[metric] = {}
        for m in methods:
            stats[metric][m] = {}
            for r in regimes:
                vals = [float(row[metric]) for row in rows if row["regime"] == r and row["method"] == m]
                assert len(vals) > 1, f"Insufficient rows for metric={metric}, method={m}, regime={r}"
                mean = sum(vals) / len(vals)
                var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
                se = math.sqrt(var / len(vals))
                stats[metric][m][r] = (mean, se)
    return stats


def _safe_corr(a, b) -> float:
    import numpy as np

    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a, b = a - a.mean(), b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if (na < 1e-12 or nb < 1e-12) else float(np.dot(a, b) / (na * nb))


def _safe_cos(a, b) -> float:
    import numpy as np

    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if (na < 1e-12 or nb < 1e-12) else float(np.dot(a, b) / (na * nb))


def _match_type2(truth_npz, fit_npz):
    """Match Type-2 programs (program_cell_type == 1) and orient activities by sign(cos(W))."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    t_idx = np.where(truth_npz["program_cell_type"] == 1)[0]
    f_idx = np.where(fit_npz["program_cell_type"] == 1)[0]
    t_W = truth_npz["loadings_true"][t_idx]
    t_H = truth_npz["h_true"][t_idx]
    f_W = fit_npz["loadings"][f_idx]
    f_H = fit_npz["h_mean"][f_idx]

    mat = np.zeros((len(t_idx), len(f_idx)), dtype=np.float64)
    for i in range(len(t_idx)):
        for j in range(len(f_idx)):
            mat[i, j] = abs(_safe_cos(t_W[i], f_W[j])) + abs(_safe_corr(t_H[i], f_H[j]))
    ri, ci = linear_sum_assignment(-mat)

    aH, h_corr = [], []
    for i, j in zip(ri, ci):
        rc = _safe_cos(t_W[i], f_W[j])
        sgn = 1.0 if rc >= 0 else -1.0
        aH.append(sgn * f_H[j])
        h_corr.append(_safe_corr(t_H[i], sgn * f_H[j]))
    return t_H, np.array(aH), h_corr


def _render_grid_png_bytes(vec, grid_size: int = 20, out_px: int = 360) -> bytes:
    """Render a spatial activity vector into a crisp lossless coolwarm RGB PNG (origin='lower')."""
    import matplotlib
    import numpy as np

    grid = np.asarray(vec, dtype=np.float64).reshape(grid_size, grid_size)
    vmax = float(np.percentile(np.abs(grid), 98)) + 1e-8
    norm = np.clip((grid + vmax) / (2.0 * vmax), 0.0, 1.0)
    # origin="lower": row 0 at bottom -> flipud for top-down image rows
    norm_img = np.flipud(norm)
    cmap = matplotlib.colormaps["coolwarm"]
    rgb = (cmap(norm_img)[..., :3] * 255.0 + 0.5).astype(np.uint8)

    buf = io.BytesIO()
    try:
        from PIL import Image

        im = Image.fromarray(rgb, mode="RGB")
        if out_px and out_px != grid_size:
            im = im.resize((out_px, out_px), Image.Resampling.NEAREST)
        im.save(buf, format="PNG")
    except Exception:
        import matplotlib.pyplot as plt

        plt.imsave(buf, grid, origin="lower", cmap="coolwarm", vmin=-vmax, vmax=vmax, format="png")
    return buf.getvalue()


def _resolve_ablation_npz_paths(
    ablation_fits_dir: Path | None,
    truth_npz: Path | None,
    nystrom_npz: Path | None,
    nogp_npz: Path | None,
    regime: str,
    seed: int,
) -> tuple[Path, Path, Path]:
    if truth_npz is None:
        assert ablation_fits_dir is not None
        for rel in (
            f"inputs/{regime}/input_{seed}/evaluation_only.npz",
            f"{regime}/input_{seed}/evaluation_only.npz",
            f"input_{seed}/evaluation_only.npz",
        ):
            cand = ablation_fits_dir / rel
            if cand.is_file():
                truth_npz = cand
                break
        if truth_npz is None:
            raise FileNotFoundError(
                f"Could not locate truth evaluation_only.npz for {regime}/seed={seed} under {ablation_fits_dir}"
            )

    if nystrom_npz is None:
        assert ablation_fits_dir is not None
        for rel in (
            f"runs/ablation2_fixed/{regime}/MMF-NystromGP_seed{seed}/final.npz",
            f"ablation2_fixed/{regime}/MMF-NystromGP_seed{seed}/final.npz",
            f"{regime}/MMF-NystromGP_seed{seed}/final.npz",
            f"MMF-NystromGP_seed{seed}/final.npz",
        ):
            cand = ablation_fits_dir / rel
            if cand.is_file():
                nystrom_npz = cand
                break
        if nystrom_npz is None:
            raise FileNotFoundError(
                f"Could not locate MMF-NystromGP final.npz for {regime}/seed={seed} under {ablation_fits_dir}"
            )

    if nogp_npz is None:
        assert ablation_fits_dir is not None
        for rel in (
            f"runs/ablation2_fixed/{regime}/MMF-NoGP_seed{seed}/final.npz",
            f"ablation2_fixed/{regime}/MMF-NoGP_seed{seed}/final.npz",
            f"{regime}/MMF-NoGP_seed{seed}/final.npz",
            f"MMF-NoGP_seed{seed}/final.npz",
        ):
            cand = ablation_fits_dir / rel
            if cand.is_file():
                nogp_npz = cand
                break
        if nogp_npz is None:
            raise FileNotFoundError(
                f"Could not locate MMF-NoGP final.npz for {regime}/seed={seed} under {ablation_fits_dir}"
            )

    return truth_npz, nystrom_npz, nogp_npz


def load_heatmaps_from_npz(
    truth_p: Path,
    nystrom_p: Path,
    nogp_p: Path,
    grid_size: int = 20,
) -> tuple[list[tuple[bytes, str, str | None]], list[tuple[bytes, str, str | None]]]:
    import numpy as np

    with np.load(truth_p, allow_pickle=False) as truth, np.load(nystrom_p, allow_pickle=False) as nys, np.load(nogp_p, allow_pickle=False) as nogp:
        t_H, n_H, n_hc = _match_type2(truth, nys)
        _, z_H, z_hc = _match_type2(truth, nogp)

    p1_spec = [
        (_render_grid_png_bytes(t_H[0], grid_size=grid_size), "Truth", None),
        (_render_grid_png_bytes(n_H[0], grid_size=grid_size), "Nyström GP", f"{n_hc[0]:.3f}"),
        (_render_grid_png_bytes(z_H[0], grid_size=grid_size), "NoGP", f"{z_hc[0]:.3f}"),
    ]
    p2_spec = [
        (_render_grid_png_bytes(t_H[1], grid_size=grid_size), "Truth", None),
        (_render_grid_png_bytes(n_H[1], grid_size=grid_size), "Nyström GP", f"{n_hc[1]:.3f}"),
        (_render_grid_png_bytes(z_H[1], grid_size=grid_size), "NoGP", f"{z_hc[1]:.3f}"),
    ]
    print(
        f"[OK] Rendered heatmaps & exact correlations from NPZ fits: "
        f"T2-P1 (Nystrom={n_hc[0]:.3f}, NoGP={z_hc[0]:.3f}), "
        f"T2-P2 (Nystrom={n_hc[1]:.3f}, NoGP={z_hc[1]:.3f})"
    )
    return p1_spec, p2_spec


def load_heatmaps_from_dir(
    heatmap_dir: Path,
    r_labels: tuple[str, str, str, str],
) -> tuple[list[tuple[bytes, str, str | None]], list[tuple[bytes, str, str | None]]]:
    r_p1_nys, r_p1_nogp, r_p2_nys, r_p2_nogp = r_labels
    p1_spec = [
        ((heatmap_dir / "p1_truth.png").read_bytes(), "Truth", None),
        ((heatmap_dir / "p1_nystrom.png").read_bytes(), "Nyström GP", r_p1_nys),
        ((heatmap_dir / "p1_nogp.png").read_bytes(), "NoGP", r_p1_nogp),
    ]
    p2_spec = [
        ((heatmap_dir / "p2_truth.png").read_bytes(), "Truth", None),
        ((heatmap_dir / "p2_nystrom.png").read_bytes(), "Nyström GP", r_p2_nys),
        ((heatmap_dir / "p2_nogp.png").read_bytes(), "NoGP", r_p2_nogp),
    ]
    return p1_spec, p2_spec


def draw_bar_panel(
    page,
    font_map: dict[str, fitz.Font],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    panel_letter: str,
    letter_x: float,
    title_runs: list[tuple[str, str, float, float]],
    ylabel_runs: list[tuple[str, str, float, float]],
    ylabel_hat_idx: int | None,
    metric_stats: dict[str, dict[str, tuple[float, float]]],
    ymin: float,
    ymax: float,
    yticks: list[float],
    ytick_fmt: str,
):
    regimes = ["L6000_eps015", "L12000_eps015", "L24000_eps015", "L24000_eps030"]
    reg_xlabels = [
        ("6", "0.15"),
        ("12", "0.15"),
        ("24", "0.15"),
        ("24", "0.30"),
    ]
    methods = [
        ("MMF-NystromGP", blend_with_white(C_NYSTROM, 0.82), [("FReg", "MMF-NyströmGP (", 7.2, 0), ("FItal", "d", 7.2, 0), ("FReg", " = 48)", 7.2, 0)]),
        ("MMF-FullGP", blend_with_white(C_FULLGP, 0.82), [("FReg", "MMF-FullGP (", 7.2, 0), ("FItal", "d", 7.2, 0), ("FReg", " = ", 7.2, 0), ("FItal", "N", 7.2, 0), ("FReg", ")", 7.2, 0)]),
        ("MMF-NoGP", blend_with_white(C_NOGP, 0.82), [("FReg", "MMF-NoGP (", 7.2, 0), ("FItal", "K", 7.2, 0), ("FReg", " = ", 7.2, 0), ("FItal", "I", 7.2, 0), ("FReg", ")", 7.2, 0)]),
    ]

    pw = x1 - x0
    ph = y1 - y0

    def map_y(val: float) -> float:
        return y1 - (val - ymin) / (ymax - ymin) * ph

    draw_runs(page, font_map, [("FBold", panel_letter, 14.0, 0)], letter_x, y0 - 8.5, color=BLACK, align="left")
    draw_runs(page, font_map, title_runs, 0.5 * (x0 + x1), y0 - 8.5, color=BLACK, align="center")

    for tv in yticks:
        py = map_y(tv)
        if tv > ymin + 1e-12:
            page.draw_line(fitz.Point(x0, py), fitz.Point(x1, py), color=GRID_COL, width=0.55)
        page.draw_line(fitz.Point(x0 - 3.2, py), fitz.Point(x0, py), color=SPINE_COL, width=0.75)
        lbl = ytick_fmt.format(tv)
        draw_runs(page, font_map, [("FReg", lbl, 7.6, 0)], x0 - 5.5, py + 2.6, color=BLACK, align="right")

    xmin_data, xmax_data = -0.56, 3.56

    def map_x(val: float) -> float:
        return x0 + (val - xmin_data) / (xmax_data - xmin_data) * pw

    w_step = 0.25
    bar_w_data = w_step * 0.88
    bar_w_pt = bar_w_data / (xmax_data - xmin_data) * pw

    for r_idx, reg in enumerate(regimes):
        cx = map_x(float(r_idx))
        page.draw_line(fitz.Point(cx, y1), fitz.Point(cx, y1 + 3.2), color=SPINE_COL, width=0.75)
        l_num, eps_num = reg_xlabels[r_idx]
        line1 = [("FItal", "L", 7.6, 0), ("FReg", f" = {l_num}k", 7.6, 0)]
        line2 = [("FItal", "σ", 7.6, 0), ("FItal", "ε", 5.6, 1.8), ("FReg", f" = {eps_num}", 7.6, 0)]
        draw_runs(page, font_map, line1, cx, y1 + 12.0, color=BLACK, align="center")
        draw_runs(page, font_map, line2, cx, y1 + 21.8, color=BLACK, align="center")

        for m_idx, (mname, fill_col, _) in enumerate(methods):
            mean, se = metric_stats[mname][reg]
            bx_center = map_x(float(r_idx) + (m_idx - 1) * w_step)
            bx0 = bx_center - 0.5 * bar_w_pt
            bx1 = bx_center + 0.5 * bar_w_pt
            by_top = map_y(mean)
            page.draw_rect(
                fitz.Rect(bx0, by_top, bx1, y1),
                color=None,
                fill=fill_col,
            )
            ey_hi = map_y(mean + se)
            ey_lo = map_y(mean - se)
            cap = 2.2
            page.draw_line(fitz.Point(bx_center, ey_lo), fitz.Point(bx_center, ey_hi), color=BLACK, width=0.95)
            page.draw_line(fitz.Point(bx_center - cap, ey_hi), fitz.Point(bx_center + cap, ey_hi), color=BLACK, width=0.85)
            page.draw_line(fitz.Point(bx_center - cap, ey_lo), fitz.Point(bx_center + cap, ey_lo), color=BLACK, width=0.85)

    page.draw_line(fitz.Point(x0, y0), fitz.Point(x0, y1), color=SPINE_COL, width=0.8)
    page.draw_line(fitz.Point(x0, y1), fitz.Point(x1, y1), color=SPINE_COL, width=0.8)

    ylabel_x = x0 - 34.0 if ytick_fmt == "{:.3f}" else x0 - 27.0
    draw_rotated_ylabel(page, font_map, ylabel_runs, ylabel_x, 0.5 * (y0 + y1), color=BLACK, hat_idx=ylabel_hat_idx)

    swatch_w = 11.5
    swatch_h = 5.5
    swatch_gap = 3.5
    item_gap = 10.5
    item_widths = [swatch_w + swatch_gap + measure_runs(font_map, lbl) for _, _, lbl in methods]
    total_leg_w = sum(item_widths) + item_gap * (len(methods) - 1)
    lx = 0.5 * (x0 + x1) - 0.5 * total_leg_w
    ly = y0 + 10.0
    page.draw_rect(
        fitz.Rect(lx - 4.0, ly - swatch_h - 2.0, lx + total_leg_w + 4.0, ly + 2.8),
        color=None,
        fill=(1.0, 1.0, 1.0),
    )
    for (_, fill_col, lbl), iw in zip(methods, item_widths):
        page.draw_rect(
            fitz.Rect(lx, ly - swatch_h + 0.5, lx + swatch_w, ly + 0.5),
            color=None,
            fill=fill_col,
        )
        draw_runs(page, font_map, lbl, lx + swatch_w + swatch_gap, ly, color=BLACK, align="left")
        lx += iw + item_gap


def draw_heatmap_group(
    page,
    font_map: dict[str, fitz.Font],
    x0: float,
    x1: float,
    title_y: float,
    map_top_y: float,
    panel_letter: str,
    letter_x: float,
    panel_title_runs: list[tuple[str, str, float, float]],
    maps_spec: list[tuple[bytes, str, str | None]],
):
    draw_runs(page, font_map, [("FBold", panel_letter, 14.0, 0)], letter_x, title_y, color=BLACK, align="left")
    draw_runs(page, font_map, panel_title_runs, 0.5 * (x0 + x1), title_y, color=BLACK, align="center")

    gap = 12.0
    map_size = (x1 - x0 - 2.0 * gap) / 3.0
    line2_y = map_top_y - 4.5
    line1_y = map_top_y - 14.0

    for j, (img_bytes, name, r_str) in enumerate(maps_spec):
        mx0 = x0 + j * (map_size + gap)
        mx1 = mx0 + map_size
        mcx = 0.5 * (mx0 + mx1)

        if r_str is None:
            draw_runs(page, font_map, [("FReg", name, 8.0, 0)], mcx, line2_y, color=BLACK, align="center")
        else:
            draw_runs(page, font_map, [("FReg", name, 8.0, 0)], mcx, line1_y, color=BLACK, align="center")
            draw_runs(
                page,
                font_map,
                [("FItal", "r", 7.8, 0), ("FReg", f" = {r_str}", 7.8, 0)],
                mcx,
                line2_y,
                color=BLACK,
                align="center",
            )

        rect = fitz.Rect(mx0, map_top_y, mx1, map_top_y + map_size)
        page.insert_image(rect, stream=img_bytes, keep_proportion=False)
        page.draw_rect(rect, color=SPINE_COL, width=0.7)

    return map_top_y + map_size


def build_figure(
    csv_path: Path,
    p1_spec: list[tuple[bytes, str, str | None]],
    p2_spec: list[tuple[bytes, str, str | None]],
    out_pdf: Path,
    font_paths: dict[str, str],
):
    stats = load_stats(csv_path)
    font_map = {k: fitz.Font(fontfile=p) for k, p in font_paths.items()}

    W, H = 780.0, 442.0
    doc, page = new_pdf14_doc(W, H)
    for k, p in font_paths.items():
        page.insert_font(fontname=k, fontfile=p)
    page.draw_rect(fitz.Rect(0, 0, W, H), color=None, fill=(1.0, 1.0, 1.0))

    left_x0 = 52.0
    col_w = 330.0
    left_x1 = left_x0 + col_w
    gutter = 54.0
    right_x0 = left_x1 + gutter
    right_x1 = right_x0 + col_w

    top_y0 = 26.0
    top_y1 = 230.0
    left_letter_x = 12.0
    right_letter_x = 402.0

    # a: Composition Error across Regimes
    draw_bar_panel(
        page=page,
        font_map=font_map,
        x0=left_x0,
        y0=top_y0,
        x1=left_x1,
        y1=top_y1,
        panel_letter="a",
        letter_x=left_letter_x,
        title_runs=[
            ("FBold", "Composition Error across Regimes (Mean ", 9.3, 0),
            ("FReg", "±", 9.3, 0),
            ("FBold", " SE)", 9.3, 0),
        ],
        ylabel_runs=[
            ("FReg", "Composition RMSE (", 8.4, 0),
            ("FItal", "π", 8.4, 0),
            ("FReg", ")", 8.4, 0),
        ],
        ylabel_hat_idx=None,
        metric_stats=stats["pi_rmse"],
        ymin=0.0,
        ymax=0.0365,
        yticks=[0.000, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035],
        ytick_fmt="{:.3f}",
    )

    # b: Type-2 Loading Recovery
    draw_bar_panel(
        page=page,
        font_map=font_map,
        x0=right_x0,
        y0=top_y0,
        x1=right_x1,
        y1=top_y1,
        panel_letter="b",
        letter_x=right_letter_x,
        title_runs=[
            ("FBold", "Type-2 Loading Recovery (Mean ", 9.3, 0),
            ("FReg", "±", 9.3, 0),
            ("FBold", " SE)", 9.3, 0),
        ],
        ylabel_runs=[
            ("FReg", "Type-2 Loading |cos(", 8.4, 0),
            ("FItal", "W", 8.4, 0),
            ("FReg", ", ", 8.4, 0),
            ("FItal", "W", 8.4, 0),
            ("FReg", ")|", 8.4, 0),
        ],
        ylabel_hat_idx=3,
        metric_stats=stats["w_abs_cos_type2"],
        ymin=0.50,
        ymax=1.14,
        yticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
        ytick_fmt="{:.1f}",
    )

    bot_title_y = 292.0
    map_top_y = 324.0

    draw_heatmap_group(
        page=page,
        font_map=font_map,
        x0=left_x0,
        x1=left_x1,
        title_y=bot_title_y,
        map_top_y=map_top_y,
        panel_letter="c",
        letter_x=left_letter_x,
        panel_title_runs=[("FBI", "L", 9.3, 0), ("FBold", " = 6k, T2-P1", 9.3, 0)],
        maps_spec=p1_spec,
    )

    draw_heatmap_group(
        page=page,
        font_map=font_map,
        x0=right_x0,
        x1=right_x1,
        title_y=bot_title_y,
        map_top_y=map_top_y,
        panel_letter="d",
        letter_x=right_letter_x,
        panel_title_runs=[("FBI", "L", 9.3, 0), ("FBold", " = 6k, T2-P2", 9.3, 0)],
        maps_spec=p2_spec,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.subset_fonts()
    doc.save(str(out_pdf), garbage=4, deflate=True, clean=True)
    doc.close()
    assert out_pdf.read_bytes()[:9].startswith(b"%PDF-1.4")
    print(f"[SAVED] {out_pdf} ({os.path.getsize(out_pdf):,} B)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gp-csv", type=Path, required=True, help="Path to item5_gp_replicates.csv.")
    p.add_argument("--output", type=Path, required=True, help="Output PDF path (e.g., FigS7_ablation_GP.pdf).")
    p.add_argument("--ablation-fits-dir", type=Path, default=None, help="Root directory containing inputs/<regime>/input_<seed>/evaluation_only.npz and runs/ablation2_fixed/<regime>/MMF-{NystromGP,NoGP}_seed<seed>/final.npz.")
    p.add_argument("--truth-npz", type=Path, default=None, help="Optional explicit path to seed evaluation_only.npz.")
    p.add_argument("--nystrom-npz", type=Path, default=None, help="Optional explicit path to MMF-NystromGP final.npz.")
    p.add_argument("--nogp-npz", type=Path, default=None, help="Optional explicit path to MMF-NoGP final.npz.")
    p.add_argument("--heatmap-dir", type=Path, default=None, help="Alternative to --ablation-fits-dir: directory with pre-rendered {p1,p2}_{truth,nystrom,nogp}.png.")
    p.add_argument("--r-labels", type=str, default="0.994,0.984,0.996,0.987", help="Comma-separated r labels (p1_nystrom,p1_nogp,p2_nystrom,p2_nogp) used only with --heatmap-dir.")
    p.add_argument("--regime", type=str, default="L6000_eps015", help="Regime for representative heatmaps (default: L6000_eps015).")
    p.add_argument("--seed", type=int, default=2026102901, help="Representative seed for heatmaps (default: 2026102901).")
    p.add_argument("--grid-size", type=int, default=20, help="Spatial grid side length for NPZ heatmaps (default: 20).")
    p.add_argument("--font-dir", type=Path, default=None, help="Optional directory containing DejaVuSans*.ttf files.")
    return p.parse_args()


def main():
    args = parse_args()
    use_npz = args.ablation_fits_dir is not None or (
        args.truth_npz is not None and args.nystrom_npz is not None and args.nogp_npz is not None
    )
    if not use_npz and args.heatmap_dir is None:
        raise ValueError(
            "Provide either --ablation-fits-dir (or --truth-npz/--nystrom-npz/--nogp-npz) OR --heatmap-dir."
        )

    font_paths = {
        "FReg": resolve_dejavu_font("DejaVuSans.ttf", args.font_dir),
        "FBold": resolve_dejavu_font("DejaVuSans-Bold.ttf", args.font_dir),
        "FItal": resolve_dejavu_font("DejaVuSans-Oblique.ttf", args.font_dir),
        "FBI": resolve_dejavu_font("DejaVuSans-BoldOblique.ttf", args.font_dir),
    }

    if use_npz:
        truth_p, nys_p, nogp_p = _resolve_ablation_npz_paths(
            args.ablation_fits_dir,
            args.truth_npz,
            args.nystrom_npz,
            args.nogp_npz,
            regime=args.regime,
            seed=args.seed,
        )
        p1_spec, p2_spec = load_heatmaps_from_npz(truth_p, nys_p, nogp_p, grid_size=args.grid_size)
    else:
        parts = tuple(s.strip() for s in args.r_labels.split(","))
        if len(parts) != 4:
            raise ValueError(f"--r-labels must have 4 comma-separated values, got {args.r_labels!r}")
        p1_spec, p2_spec = load_heatmaps_from_dir(args.heatmap_dir, parts)

    build_figure(args.gp_csv, p1_spec, p2_spec, args.output, font_paths)


if __name__ == "__main__":
    main()
