"""Audit-grade paired evaluator for Item 4 (W ablation) and Item 5 (GP ablation).

Produces:
- item5_gp_replicates.csv, item5_gp_summary.csv, item5_gp_paired_diffs.csv, item5_gp_summary.json
- item4_w_replicates.csv, item4_w_summary.csv, item4_w_paired_diffs.csv, item4_w_summary.json
- audit_overview.json (single unified JSON with all headline numbers & verification checks)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO_ROOT / "outputs" / "sim_ablations"

PRIMARY20_SEEDS = list(range(2026102901, 2026102921))
ROTATIONAL20_SEEDS = list(range(2026120301, 2026120321))
GP_REGIMES = ["L24000_eps015", "L12000_eps015", "L6000_eps015", "L24000_eps030"]
GP_METHODS = ["MMF-NystromGP", "MMF-FullGP", "MMF-NoGP"]
W_ARMS = ["MMF-Simplex", "MMF-SignedL2-MatchedInit", "MMF-SignedL2-WarmStart"]


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a, b = a - a.mean(), b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if (na < 1e-12 or nb < 1e-12) else float(np.dot(a, b) / (na * nb))


def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if (na < 1e-12 or nb < 1e-12) else float(np.dot(a, b) / (na * nb))


def _gini(x: np.ndarray) -> float:
    x = np.abs(np.asarray(x, float).ravel())
    s = x.sum()
    if s <= 1e-12:
        return 0.0
    xs = np.sort(x)
    n = len(xs)
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * xs)) / (n * s) - (n + 1.0) / n)


def _effective_genes(w: np.ndarray) -> float:
    p = np.abs(np.asarray(w, float).ravel())
    s = p.sum()
    if s <= 1e-12:
        return 0.0
    p = p / s
    return float(1.0 / np.sum(p * p))


def evaluate_fit(fit_npz: Path, truth_npz: Path, status_json: Path) -> dict:
    truth = np.load(truth_npz, allow_pickle=False)
    fit = np.load(fit_npz, allow_pickle=False)
    status = json.loads(status_json.read_text())

    pi_true = truth["pi_true"]
    pi_hat = fit["pi"]
    C = pi_true.shape[1]
    pi_corr = float(np.mean([_safe_corr(pi_true[:, c], pi_hat[:, c]) for c in range(C)]))
    pi_rmse = float(np.sqrt(np.mean((pi_true - pi_hat) ** 2)))

    t_types = truth["program_cell_type"]
    t_W = truth["loadings_true"]
    t_H = truth["h_true"]
    f_types = fit["program_cell_type"]
    f_W = fit["loadings"]
    f_H = fit["h_mean"]

    w_single, h_single = [], []
    w_t2, h_t2 = [], []
    w_all, h_all = [], []
    h_low_pi, h_high_pi = [], []
    t8_all, t8_t2 = [], []
    eff_all, gini_all, neg_all = [], [], []

    for c in range(C):
        t_idx = np.where(t_types == c)[0]
        f_idx = np.where(f_types == c)[0]
        if len(t_idx) == 0:
            continue
        # Identical bottom-quartile and top-quartile true-pi spot masks across all methods
        q25 = np.quantile(pi_true[:, c], 0.25)
        q75 = np.quantile(pi_true[:, c], 0.75)
        low_mask = pi_true[:, c] <= q25
        high_mask = pi_true[:, c] >= q75

        # Within-type 1-to-1 Hungarian matching on |cos(W)| + |r(H)|
        score = np.zeros((len(t_idx), len(f_idx)))
        for i, ti in enumerate(t_idx):
            for j, fi in enumerate(f_idx):
                score[i, j] = abs(_safe_cos(t_W[ti], f_W[fi])) + abs(_safe_corr(t_H[ti], f_H[fi]))
        ri, ci = linear_sum_assignment(-score)
        for i, j in zip(ri, ci):
            ti, fi = t_idx[i], f_idx[j]
            raw_cos = _safe_cos(t_W[ti], f_W[fi])
            # Apply loading sign to H (sign-aligned H correlation)
            sgn = 1.0 if raw_cos >= 0.0 else -1.0
            wc = abs(raw_cos)
            hc = _safe_corr(t_H[ti], sgn * f_H[fi])
            hc_low = _safe_corr(t_H[ti, low_mask], sgn * f_H[fi, low_mask])
            hc_high = _safe_corr(t_H[ti, high_mask], sgn * f_H[fi, high_mask])

            true_anchors = set(np.argsort(np.abs(t_W[ti]))[-8:].tolist())
            est_top8 = set(np.argsort(np.abs(f_W[fi]))[-8:].tolist())
            t8 = len(true_anchors & est_top8) / 8.0
            eg = _effective_genes(f_W[fi])
            gn = _gini(f_W[fi])
            nf = float(np.sum(np.maximum(-f_W[fi], 0.0)) / max(float(np.sum(np.abs(f_W[fi]))), 1e-12))

            w_all.append(wc)
            h_all.append(hc)
            h_low_pi.append(hc_low)
            h_high_pi.append(hc_high)
            t8_all.append(t8)
            eff_all.append(eg)
            gini_all.append(gn)
            neg_all.append(nf)
            if c == 1:
                w_t2.append(wc)
                h_t2.append(hc)
                t8_t2.append(t8)
            else:
                w_single.append(wc)
                h_single.append(hc)

    # Combined Type-2 log-expression surface H_2 W_2
    t2_t = np.where(t_types == 1)[0]
    t2_f = np.where(f_types == 1)[0]
    S_true = sum(t_H[i][:, None] * t_W[i][None, :] for i in t2_t)
    S_hat = sum(f_H[i][:, None] * f_W[i][None, :] for i in t2_f) if len(t2_f) else np.zeros_like(S_true)
    hw_rel_err = float(np.linalg.norm(S_hat - S_true, "fro") / max(float(np.linalg.norm(S_true, "fro")), 1e-12))
    S_true_c = S_true - S_true.mean(axis=0, keepdims=True)
    S_hat_c = S_hat - S_hat.mean(axis=0, keepdims=True)
    S_true_dc = S_true_c - S_true_c.mean(axis=1, keepdims=True)
    S_hat_dc = S_hat_c - S_hat_c.mean(axis=1, keepdims=True)
    hw_rel_err_dc = float(np.linalg.norm(S_hat_dc - S_true_dc, "fro") / max(float(np.linalg.norm(S_true_dc, "fro")), 1e-12))
    hw_corr_dc = _safe_corr(S_true_dc, S_hat_dc)

    return dict(
        seed=int(status["seed"]),
        input_sha256=status.get("input_sha256", ""),
        pi_corr=pi_corr,
        pi_rmse=pi_rmse,
        w_abs_cos_all=float(np.mean(w_all)),
        w_abs_cos_single=float(np.mean(w_single)),
        w_abs_cos_type2=float(np.mean(w_t2)),
        h_corr_all=float(np.mean(h_all)),
        h_corr_single=float(np.mean(h_single)),
        h_corr_type2=float(np.mean(h_t2)),
        h_corr_low_pi=float(np.mean(h_low_pi)),
        h_corr_high_pi=float(np.mean(h_high_pi)),
        hw_rel_err=hw_rel_err,
        hw_rel_err_dblcentered=hw_rel_err_dc,
        hw_corr_dblcentered=hw_corr_dc,
        top8_anchor_recall=float(np.mean(t8_all)),
        top8_anchor_recall_type2=float(np.mean(t8_t2)),
        effective_genes=float(np.mean(eff_all)),
        loading_gini=float(np.mean(gini_all)),
        neg_weight_frac=float(np.mean(neg_all)),
        elapsed_seconds=float(status.get("elapsed_seconds", np.nan)),
        actual_steps=int(status.get("actual_steps", status.get("fixed_k_terminal", {}).get("steps", -1))),
        stop_reason=str(status.get("stop_reason", "")),
        converged=bool(
            status.get("stop_reason") == "converged"
            or status.get("fixed_k_terminal", {}).get("status") == "training_probe_stable"
        ),
        final_elbo_common=float(status.get("final_elbo_common", np.nan)),
        final_elbo_fluctuation=float(status.get("final_elbo_fluctuation", np.nan)),
        initial_hw_max_diff=float(status.get("initial_hw_max_diff", np.nan)),
        initial_elbo_rel_diff=float(status.get("initial_elbo_rel_diff", np.nan)),
    )


def summarize_group(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, grp in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        n = len(grp)
        rec["n"] = int(n)
        rec["n_converged"] = int(grp["converged"].sum())
        for col in metric_cols:
            vals = grp[col].astype(float).dropna()
            rec[f"{col}_mean"] = float(vals.mean()) if len(vals) else np.nan
            rec[f"{col}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            rec[f"{col}_se"] = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            rec[f"{col}_median"] = float(vals.median()) if len(vals) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def paired_diffs(
    df: pd.DataFrame,
    regime_col: str,
    method_col: str,
    pairs: list[tuple[str, str]],
    metric_cols: list[str],
) -> pd.DataFrame:
    rows = []
    for reg, rgrp in df.groupby(regime_col):
        for m_a, m_b in pairs:
            ga = rgrp[rgrp[method_col] == m_a].set_index("seed")
            gb = rgrp[rgrp[method_col] == m_b].set_index("seed")
            common = sorted(set(ga.index) & set(gb.index))
            if not common:
                continue
            # Verify identical input_sha256 on every paired seed
            sha_ok = all(ga.loc[s, "input_sha256"] == gb.loc[s, "input_sha256"] for s in common)
            rec = dict(
                regime=reg,
                comparison=f"{m_a} - {m_b}",
                n_paired=len(common),
                sha256_all_matched=bool(sha_ok),
            )
            for col in metric_cols:
                d = ga.loc[common, col].astype(float) - gb.loc[common, col].astype(float)
                d = d.dropna()
                n = len(d)
                mean_d = float(d.mean()) if n else np.nan
                se_d = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                rec[f"{col}_diff_mean"] = mean_d
                rec[f"{col}_diff_se"] = se_d
                rec[f"{col}_diff_ci95_lo"] = mean_d - 1.96 * se_d
                rec[f"{col}_diff_ci95_hi"] = mean_d + 1.96 * se_d
            rows.append(rec)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = p.parse_args()
    root = Path(args.root)
    out_dir = root / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- Item 5: GP Ablation (Oracle-K, 4 regimes x 3 kernels x 20 seeds) ----------------
    gp_rows = []
    for reg in GP_REGIMES:
        for seed in PRIMARY20_SEEDS:
            truth_npz = root / "inputs" / reg / f"input_{seed}" / "evaluation_only.npz"
            for m in GP_METHODS:
                rdir = root / "runs" / "ablation2_fixed" / reg / f"{m}_seed{seed}"
                st = rdir / "experiment_status.json"
                fn = rdir / "final.npz"
                if not st.exists() or not fn.exists():
                    continue
                if json.loads(st.read_text()).get("phase") != "finished":
                    continue
                rec = evaluate_fit(fn, truth_npz, st)
                rec["regime"] = reg
                rec["method"] = m
                gp_rows.append(rec)

    gp_df = pd.DataFrame(gp_rows)
    gp_metrics = [
        "h_corr_low_pi",
        "h_corr_high_pi",
        "h_corr_all",
        "h_corr_type2",
        "pi_rmse",
        "pi_corr",
        "w_abs_cos_all",
        "w_abs_cos_type2",
        "hw_rel_err",
        "hw_rel_err_dblcentered",
        "elapsed_seconds",
    ]
    gp_sum = summarize_group(gp_df, ["regime", "method"], gp_metrics) if len(gp_df) else pd.DataFrame()
    gp_diff = (
        paired_diffs(
            gp_df,
            "regime",
            "method",
            [
                ("MMF-NystromGP", "MMF-NoGP"),
                ("MMF-NystromGP", "MMF-FullGP"),
                ("MMF-FullGP", "MMF-NoGP"),
            ],
            gp_metrics,
        )
        if len(gp_df)
        else pd.DataFrame()
    )
    gp_df.to_csv(out_dir / "item5_gp_replicates.csv", index=False)
    gp_sum.to_csv(out_dir / "item5_gp_summary.csv", index=False)
    gp_diff.to_csv(out_dir / "item5_gp_paired_diffs.csv", index=False)

    # ---------------- Item 4: W Ablation (Matched Init + Warm Start, K2=2 & K2=3, 20 seeds) ----------------
    w_rows = []
    for reg_name, run_sub, inp_sub, seeds in [
        ("K2_2", "item4_matched_k2", "L24000_eps015", PRIMARY20_SEEDS),
        ("K2_3", "item4_matched_k3", "rotational_k3", ROTATIONAL20_SEEDS),
    ]:
        for seed in seeds:
            truth_npz = root / "inputs" / inp_sub / f"input_{seed}" / "evaluation_only.npz"
            for arm in W_ARMS:
                rdir = root / "runs" / run_sub / f"{arm}_seed{seed}"
                st = rdir / "experiment_status.json"
                fn = rdir / "final.npz"
                if not st.exists() or not fn.exists():
                    continue
                if json.loads(st.read_text()).get("phase") != "finished":
                    continue
                rec = evaluate_fit(fn, truth_npz, st)
                rec["regime"] = reg_name
                rec["arm"] = arm
                w_rows.append(rec)

    w_df = pd.DataFrame(w_rows)
    w_metrics = [
        "w_abs_cos_all",
        "w_abs_cos_single",
        "w_abs_cos_type2",
        "h_corr_all",
        "h_corr_single",
        "h_corr_type2",
        "top8_anchor_recall",
        "top8_anchor_recall_type2",
        "effective_genes",
        "loading_gini",
        "neg_weight_frac",
        "pi_rmse",
        "pi_corr",
        "hw_rel_err",
        "hw_rel_err_dblcentered",
        "hw_corr_dblcentered",
        "final_elbo_common",
        "actual_steps",
        "elapsed_seconds",
        "initial_hw_max_diff",
        "initial_elbo_rel_diff",
    ]
    w_sum = summarize_group(w_df, ["regime", "arm"], w_metrics) if len(w_df) else pd.DataFrame()
    w_diff = (
        paired_diffs(
            w_df,
            "regime",
            "arm",
            [
                ("MMF-Simplex", "MMF-SignedL2-MatchedInit"),
                ("MMF-Simplex", "MMF-SignedL2-WarmStart"),
                ("MMF-SignedL2-WarmStart", "MMF-SignedL2-MatchedInit"),
            ],
            [
                "w_abs_cos_type2",
                "h_corr_type2",
                "top8_anchor_recall_type2",
                "pi_rmse",
                "hw_rel_err",
                "hw_rel_err_dblcentered",
                "final_elbo_common",
            ],
        )
        if len(w_df)
        else pd.DataFrame()
    )
    w_df.to_csv(out_dir / "item4_w_replicates.csv", index=False)
    w_sum.to_csv(out_dir / "item4_w_summary.csv", index=False)
    w_diff.to_csv(out_dir / "item4_w_paired_diffs.csv", index=False)

    overview = dict(
        item5_total_runs=int(len(gp_df)),
        item5_expected_runs=240,
        item5_summary=gp_sum.to_dict(orient="records") if len(gp_sum) else [],
        item5_paired_diffs=gp_diff.to_dict(orient="records") if len(gp_diff) else [],
        item4_total_runs=int(len(w_df)),
        item4_expected_runs=120,
        item4_max_init_hw_diff=float(w_df["initial_hw_max_diff"].max()) if len(w_df) else None,
        item4_max_init_elbo_rel_diff=float(w_df["initial_elbo_rel_diff"].max()) if len(w_df) else None,
        item4_summary=w_sum.to_dict(orient="records") if len(w_sum) else [],
        item4_paired_diffs=w_diff.to_dict(orient="records") if len(w_diff) else [],
    )
    (out_dir / "audit_overview.json").write_text(json.dumps(overview, indent=2) + "\n")
    print(
        f"Audit evaluation complete: Item5={len(gp_df)}/240 runs, Item4={len(w_df)}/120 runs -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
