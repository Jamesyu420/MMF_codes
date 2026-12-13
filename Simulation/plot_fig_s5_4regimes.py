#!/usr/bin/env python3
"""Generate Supplementary Figure S5 (PDF-1.4, 100% vector):
Unified 2-panel comparison of MMF vs MacSGP automatic rank selection across
all 4 paired simulation regimes (default: Gradient, Weak signal,
Localized hotspot, Pure null; optional --exclude-pure-null for 3 regimes):
  (a) Exact recovery of all five ranks (% with Wilson 95% CI and k/n labels)
  (b) False positive in a null type (% with Wilson 95% CI and k/n labels)
"""
from __future__ import annotations

import argparse
import csv
import math
import os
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

# Palette matching FigS5 / FigS10 supplement figures
COL_MMF = (0x08 / 255.0, 0x7F / 255.0, 0x80 / 255.0)       # #087f80 teal
COL_MMF_TXT = (0x05 / 255.0, 0x61 / 255.0, 0x62 / 255.0)   # #056162 dark teal
COL_MAC = (0xA5 / 255.0, 0x48 / 255.0, 0x29 / 255.0)       # #a54829 terracotta
COL_MAC_TXT = (0x85 / 255.0, 0x36 / 255.0, 0x1D / 255.0)   # #85361d dark terracotta

COL_SPINE = (0x43 / 255.0, 0x53 / 255.0, 0x61 / 255.0)     # #435361
COL_LABEL = (0x25 / 255.0, 0x33 / 255.0, 0x40 / 255.0)     # #253340
COL_DARK = (0x14 / 255.0, 0x25 / 255.0, 0x2D / 255.0)      # #14252d
COL_GRID = (0xE6 / 255.0, 0xEA / 255.0, 0xEE / 255.0)      # #e6eaee
COL_ROW_ALT = (0xF5 / 255.0, 0xF7 / 255.0, 0xF9 / 255.0)   # #f5f7f9
COL_SEP = (0xDF / 255.0, 0xE5 / 255.0, 0xEA / 255.0)       # #dfe5ea
BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)

REGIME_SPECS_3 = [
    ("primary_gradient", "Gradient"),
    ("weak_signal", "Weak signal"),
    ("localized_hotspot", "Localized hotspot"),
]

REGIME_SPECS_4 = REGIME_SPECS_3 + [
    ("pure_null", "Pure null"),
]

Z_95 = 1.959963984540054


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


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score 95% CI returned as proportions in [0, 1]."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def canonical_regime(raw: str) -> str:
    s = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if "primary" in s or "gradient" in s:
        return "primary_gradient"
    if "weak" in s:
        return "weak_signal"
    if "hotspot" in s or "local" in s:
        return "localized_hotspot"
    if "null" in s:
        return "pure_null"
    raise ValueError(f"Unrecognized regime name: {raw!r}")


def canonical_method(raw: str) -> str:
    s = raw.strip().lower()
    if s == "mmf":
        return "MMF"
    if s == "macsgp":
        return "MacSGP"
    raise ValueError(f"Unrecognized method name: {raw!r}")


def parse_binary(val: Any) -> int:
    if isinstance(val, bool):
        return int(val)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes"):
        return 1
    if s in ("0", "false", "no"):
        return 0
    return int(round(float(s)))


def pick_col(row: dict[str, str], candidates: tuple[str, ...]) -> str:
    for c in candidates:
        if c in row and row[c] != "":
            return row[c]
    raise KeyError(f"None of columns {candidates} found in {list(row.keys())}")


def load_paired_data(
    csv_path: Path,
    regime_specs: list[tuple[str, str]],
    expect_n: int | None = None,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    allowed = {key for key, _ in regime_specs}
    records: dict[str, dict[str, list[dict[str, Any]]]] = {
        key: {"MMF": [], "MacSGP": []} for key, _ in regime_specs
    }
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            reg = canonical_regime(pick_col(row, ("regime", "scenario", "setting")))
            if reg not in allowed:
                continue
            meth = canonical_method(pick_col(row, ("method", "model")))
            ds_id = str(pick_col(row, ("dataset_id", "seed", "replicate_id", "replicate")))
            exact = parse_binary(pick_col(row, ("exact_recovery", "exact", "exact_k", "exact_rank")))
            null_fp = parse_binary(pick_col(row, ("null_fp", "null_type_fp", "fp_null", "any_fp")))
            rank_err = float(pick_col(row, ("abs_rank_error", "rank_l1", "l1_rank_error", "rank_error")))
            tau_raw = row.get("tau", "")
            tau_val = float(tau_raw) if (tau_raw is not None and str(tau_raw).strip() != "") else None
            records[reg][meth].append(
                {
                    "dataset_id": ds_id,
                    "exact": exact,
                    "null_fp": null_fp,
                    "rank_err": rank_err,
                    "tau": tau_val,
                }
            )

    for reg, _ in regime_specs:
        mmf_ids = sorted(r["dataset_id"] for r in records[reg]["MMF"])
        mac_ids = sorted(r["dataset_id"] for r in records[reg]["MacSGP"])
        if len(mmf_ids) == 0:
            raise ValueError(f"No MMF records found for regime {reg}")
        if mmf_ids != mac_ids:
            raise ValueError(
                f"Unpaired dataset IDs in {reg}: MMF has {len(mmf_ids)}, MacSGP has {len(mac_ids)}"
            )
        if len(set(mmf_ids)) != len(mmf_ids):
            raise ValueError(f"Duplicate dataset IDs detected in {reg}")
        if expect_n is not None and len(mmf_ids) != expect_n:
            raise ValueError(f"Expected n={expect_n} in {reg}, got n={len(mmf_ids)}")

    return records


def summarize_records(
    records: dict[str, dict[str, list[dict[str, Any]]]],
    regime_specs: list[tuple[str, str]],
) -> dict[str, dict[str, dict[str, Any]]]:
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for reg, _ in regime_specs:
        summary[reg] = {}
        for meth in ("MMF", "MacSGP"):
            rows = records[reg][meth]
            n = len(rows)
            k_ex = sum(r["exact"] for r in rows)
            k_fp = sum(r["null_fp"] for r in rows)
            errs = [r["rank_err"] for r in rows]
            mean_err = sum(errs) / n
            sd_err = math.sqrt(sum((e - mean_err) ** 2 for e in errs) / (n - 1)) if n > 1 else 0.0
            se_err = sd_err / math.sqrt(n) if n > 0 else 0.0
            sorted_e = sorted(errs)
            med_err = (
                sorted_e[n // 2]
                if n % 2 == 1
                else 0.5 * (sorted_e[n // 2 - 1] + sorted_e[n // 2])
            )
            taus = sorted({r["tau"] for r in rows if r.get("tau") is not None})
            summary[reg][meth] = {
                "n": n,
                "taus": taus,
                "exact_k": k_ex,
                "exact_rate": k_ex / n,
                "exact_ci": wilson_ci(k_ex, n),
                "null_fp_k": k_fp,
                "null_fp_rate": k_fp / n,
                "null_fp_ci": wilson_ci(k_fp, n),
                "errs": errs,
                "err_mean": mean_err,
                "err_se": se_err,
                "err_median": med_err,
                "err_max": max(errs),
            }
    return summary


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


def draw_marker(sh, cx: float, cy: float, method: str, r: float = 2.8):
    if method == "MMF":
        sh.draw_circle((cx, cy), r)
        sh.finish(fill=COL_MMF, color=WHITE, width=0.65)
    else:
        s = r * 0.92
        sh.draw_rect(fitz.Rect(cx - s, cy - s, cx + s, cy + s))
        sh.finish(fill=COL_MAC, color=WHITE, width=0.65)


def draw_ci_panel(
    page,
    sh,
    font_reg,
    ax: fitz.Rect,
    row_centers: list[float],
    row_h: float,
    regime_specs: list[tuple[str, str]],
    summary: dict[str, dict[str, dict[str, Any]]],
    metric_prefix: str,
    panel_letter: str,
    title: str,
    xlabel: str,
):
    vmin, vmax = -0.05, 1.05
    ticks = [0.0, 0.25, 0.50, 0.75, 1.00]

    def x_of(p: float) -> float:
        return ax.x0 + (p - vmin) / (vmax - vmin) * ax.width

    for i, cy in enumerate(row_centers):
        ry0, ry1 = cy - row_h / 2.0, cy + row_h / 2.0
        if i % 2 == 1:
            sh.draw_rect(fitz.Rect(ax.x0, ry0, ax.x1, ry1))
            sh.finish(fill=COL_ROW_ALT, color=None)
        if i > 0:
            sh.draw_line((ax.x0, ry0), (ax.x1, ry0))
            sh.finish(color=COL_SEP, width=0.50, closePath=False)

    for tv in ticks:
        tx = x_of(tv)
        sh.draw_line((tx, ax.y0), (tx, ax.y1))
        sh.finish(color=COL_GRID, width=0.55, closePath=False)
        sh.draw_line((tx, ax.y1), (tx, ax.y1 + 3.0))
        sh.finish(color=COL_SPINE, width=0.75, closePath=False)

    sh.draw_line((ax.x0, ax.y0), (ax.x0, ax.y1))
    sh.finish(color=COL_SPINE, width=0.80, closePath=False)
    sh.draw_line((ax.x0, ax.y1), (ax.x1, ax.y1))
    sh.finish(color=COL_SPINE, width=0.80, closePath=False)

    for cy in row_centers:
        sh.draw_line((ax.x0 - 3.0, cy), (ax.x0, cy))
        sh.finish(color=COL_SPINE, width=0.75, closePath=False)

    dodge = 6.6
    label_specs = []
    for i, (reg, _) in enumerate(regime_specs):
        cy = row_centers[i]
        for meth, dy, col, txt_col, above in [
            ("MMF", -dodge, COL_MMF, COL_MMF_TXT, True),
            ("MacSGP", +dodge, COL_MAC, COL_MAC_TXT, False),
        ]:
            st = summary[reg][meth]
            p = st[f"{metric_prefix}_rate"]
            lo, hi = st[f"{metric_prefix}_ci"]
            k = st[f"{metric_prefix}_k"]
            n = st["n"]
            ym = cy + dy

            sh.draw_line((x_of(lo), ym), (x_of(hi), ym))
            sh.finish(color=col, width=1.95, lineCap=1, closePath=False)
            draw_marker(sh, x_of(p), ym, meth, r=2.85)

            lbl = f"{k}/{n}"
            tw = font_reg.text_length(lbl, fontsize=7.2)
            if p <= 0.04:
                lx = max(ax.x0 + 2.5, x_of(p) - 2.0)
            elif p >= 0.96:
                lx = min(ax.x1 - 2.5, x_of(p) + 2.0) - tw
            else:
                lx = x_of(p) - tw / 2.0
                lx = max(ax.x0 + 2.5, min(ax.x1 - 2.5 - tw, lx))
            ly = (ym - 4.5) if above else (ym + 9.8)
            label_specs.append((lx, ly, lbl, txt_col))

    def draw_labels():
        page.insert_text((ax.x0, ax.y0 - 10.0), panel_letter, fontname="DVSB", fontsize=10.5, color=BLACK)
        page.insert_text((ax.x0 + 11.5, ax.y0 - 10.0), title, fontname="DVSB", fontsize=8.8, color=COL_DARK)

        for tv in ticks:
            draw_text_centered(
                page, "DVS", font_reg, f"{int(round(tv * 100))}%", x_of(tv), ax.y1 + 12.5, 7.8, COL_SPINE
            )
        draw_text_centered(
            page, "DVS", font_reg, xlabel, 0.5 * (ax.x0 + ax.x1), ax.y1 + 26.0, 8.3, COL_LABEL
        )
        for lx, ly, lbl, txt_col in label_specs:
            page.insert_text((lx, ly), lbl, fontname="DVS", fontsize=7.2, color=txt_col)

    return draw_labels


def draw_top_legend(page, sh, font_reg, cx: float, cy: float):
    """Draw a compact horizontal legend (MMF, MacSGP) centered at (cx, cy)."""
    fs = 8.1
    items = [
        ("MMF", "MMF", COL_MMF),
        ("MacSGP", "MacSGP", COL_MAC),
    ]
    swatch_w = 18.0
    gap_swatch_txt = 5.0
    gap_items = 22.0

    widths = [swatch_w + gap_swatch_txt + font_reg.text_length(lbl, fontsize=fs) for _, lbl, _ in items]
    total_w = sum(widths) + gap_items * (len(items) - 1)
    x = cx - total_w / 2.0

    text_cbs = []
    for (kind, lbl, col), item_w in zip(items, widths):
        sx0, sx1 = x, x + swatch_w
        smid = 0.5 * (sx0 + sx1)
        sh.draw_line((sx0, cy), (sx1, cy))
        sh.finish(color=col, width=1.95, lineCap=1, closePath=False)
        draw_marker(sh, smid, cy, kind, r=2.85)
        tx = sx1 + gap_swatch_txt
        text_cbs.append((tx, cy + 2.8, lbl))
        x += item_w + gap_items

    def draw_labels():
        for tx, ty, lbl in text_cbs:
            page.insert_text((tx, ty), lbl, fontname="DVS", fontsize=fs, color=COL_DARK)

    return draw_labels


def build_figure(
    summary: dict[str, dict[str, dict[str, Any]]],
    regime_specs: list[tuple[str, str]],
    out_pdf: Path,
    font_reg_path: str,
    font_bold_path: str,
):
    font_reg = fitz.Font(fontfile=font_reg_path)
    n_rows = len(regime_specs)
    top_y = 43.0
    row_h = 42.0 if n_rows == 3 else 41.0
    plot_h = row_h * n_rows
    bot_y = top_y + plot_h

    panel_w = 166.0
    panel_gap = 26.0
    left_x0 = 96.0
    ax_a = fitz.Rect(left_x0, top_y, left_x0 + panel_w, bot_y)
    ax_b = fitz.Rect(ax_a.x1 + panel_gap, top_y, ax_a.x1 + panel_gap + panel_w, bot_y)

    W, H = ax_b.x1 + 16.0, bot_y + 36.0
    doc, page = new_pdf14_doc(W, H)
    page.insert_font(fontname="DVS", fontfile=font_reg_path)
    page.insert_font(fontname="DVSB", fontfile=font_bold_path)

    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(0, 0, W, H))
    sh.finish(fill=WHITE, color=None)

    row_centers = [top_y + (i + 0.5) * row_h for i in range(n_rows)]

    cb_leg = draw_top_legend(page, sh, font_reg, 0.5 * (ax_a.x0 + ax_b.x1), 13.0)
    cb_a = draw_ci_panel(
        page,
        sh,
        font_reg,
        ax_a,
        row_centers,
        row_h,
        regime_specs,
        summary,
        metric_prefix="exact",
        panel_letter="a",
        title="Exact rank-vector recovery",
        xlabel="Exact recovery (%)",
    )
    cb_b = draw_ci_panel(
        page,
        sh,
        font_reg,
        ax_b,
        row_centers,
        row_h,
        regime_specs,
        summary,
        metric_prefix="null_fp",
        panel_letter="b",
        title="Null-type false positive",
        xlabel="False-positive rate (%)",
    )

    sh.commit()

    for i, (_reg, disp_name) in enumerate(regime_specs):
        cy = row_centers[i]
        draw_text_right(page, "DVS", font_reg, disp_name, ax_a.x0 - 8.5, cy + 3.0, 8.6, COL_DARK)

    cb_leg()
    cb_a()
    cb_b()

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.subset_fonts()
    doc.save(out_pdf, deflate=True, garbage=4)
    doc.close()
    assert out_pdf.read_bytes()[:9].startswith(b"%PDF-1.4")
    print(f"[SAVED] {out_pdf} ({os.path.getsize(out_pdf):,} B)")


def cross_check_regime_summary_csv(
    summary: dict[str, dict[str, dict[str, Any]]],
    regime_specs: list[tuple[str, str]],
    csv_path: Path,
):
    """Strictly verify every plotted statistic matches regime_summary.csv."""
    if not csv_path.exists():
        return
    allowed = {reg for reg, _ in regime_specs}
    max_diff = 0.0
    checked = 0
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            reg = canonical_regime(row["regime"])
            if reg not in allowed:
                continue
            meth = canonical_method(row["method"])
            st = summary[reg][meth]
            assert st["n"] == int(row["n"]), f"n mismatch in {reg}/{meth}"
            assert st["exact_k"] == int(row["exact_count"]), f"exact_count mismatch in {reg}/{meth}"
            assert st["null_fp_k"] == int(row["null_fp_count"]), f"null_fp_count mismatch in {reg}/{meth}"
            ex_lo, ex_hi = st["exact_ci"]
            fp_lo, fp_hi = st["null_fp_ci"]
            diffs = [
                abs(ex_lo - float(row["exact_ci95_lo"])),
                abs(ex_hi - float(row["exact_ci95_hi"])),
                abs(fp_lo - float(row["null_fp_ci95_lo"])),
                abs(fp_hi - float(row["null_fp_ci95_hi"])),
                abs(st["err_mean"] - float(row["abs_rank_error_mean"])),
                abs(st["err_se"] - float(row["abs_rank_error_mcse"])),
            ]
            max_diff = max(max_diff, max(diffs))
            checked += 1
    expected_rows = len(regime_specs) * 2
    assert checked == expected_rows, f"Expected {expected_rows} rows in regime_summary.csv, checked {checked}"
    assert max_diff < 1e-12, f"Mismatch vs regime_summary.csv: max_diff={max_diff}"
    print(f"[OK] Verified {checked}/{expected_rows} regime-method rows against {csv_path.name} (max_diff={max_diff:.2e})")


def print_summary_table(
    summary: dict[str, dict[str, dict[str, Any]]],
    regime_specs: list[tuple[str, str]],
):
    print("\nVerified plotted metrics:")
    hdr = f"{'Regime':<18} {'Method':<7} {'Exact K (Wilson 95% CI)':<26} {'Null FP (Wilson 95% CI)':<26} {'||K_hat-K||_1 (Mean +/- SE)':<20}"
    print(hdr)
    print("-" * len(hdr))
    for reg, disp in regime_specs:
        for meth in ("MMF", "MacSGP"):
            st = summary[reg][meth]
            ex_lo, ex_hi = st["exact_ci"]
            fp_lo, fp_hi = st["null_fp_ci"]
            ex_str = f"{st['exact_k']}/{st['n']} ({ex_lo*100:.1f}, {ex_hi*100:.1f})"
            fp_str = f"{st['null_fp_k']}/{st['n']} ({fp_lo*100:.1f}, {fp_hi*100:.1f})"
            err_str = f"{st['err_mean']:.2f} +/- {st['err_se']:.2f}"
            print(f"{disp:<18} {meth:<7} {ex_str:<26} {fp_str:<26} {err_str:<20}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired4-csv", type=Path, required=True, help="Path to 4-regime per_dataset_metrics.csv.")
    parser.add_argument("--regime-summary-csv", type=Path, default=None, help="Optional regime_summary.csv for strict (<1e-12) cross-check.")
    parser.add_argument("--output", type=Path, required=True, help="Output PDF path (e.g., FigS5_rank_selection_4regimes.pdf).")
    parser.add_argument("--expect-n", type=int, default=50, help="Expected replicates per regime (default: 50).")
    parser.add_argument("--exclude-pure-null", action="store_true", help="Exclude pure_null (render 3 signal-bearing regimes only).")
    parser.add_argument("--font-dir", type=Path, default=None, help="Optional directory containing DejaVuSans.ttf and DejaVuSans-Bold.ttf.")
    args = parser.parse_args()

    font_reg_path = resolve_dejavu_font("DejaVuSans.ttf", args.font_dir)
    font_bold_path = resolve_dejavu_font("DejaVuSans-Bold.ttf", args.font_dir)

    regime_specs = REGIME_SPECS_3 if args.exclude_pure_null else REGIME_SPECS_4
    records = load_paired_data(args.paired4_csv, regime_specs, expect_n=args.expect_n)
    summary = summarize_records(records, regime_specs)

    summary_csv = args.regime_summary_csv
    if summary_csv is None:
        sibling = args.paired4_csv.parent / "regime_summary.csv"
        if sibling.is_file():
            summary_csv = sibling
    if summary_csv is not None and summary_csv.is_file():
        cross_check_regime_summary_csv(summary, regime_specs, summary_csv)

    print_summary_table(summary, regime_specs)
    build_figure(summary, regime_specs, args.output, font_reg_path, font_bold_path)


if __name__ == "__main__":
    main()
