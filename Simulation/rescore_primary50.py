#!/usr/bin/env python3
"""Deterministic unified rescoring of all 6 methods across the 50 primary simulation replicates.

Unified program matching rule (applied identically to MMF, MacSGP, STAMP, SpiceMix, NMF):
  - Gene-centered Pearson correlation matrix R_W[i, j] = pearson(W_true[i], W_est[j]).
  - Exact one-to-one optimal assignment via Hungarian algorithm maximizing sum |R_W[i, j]|
    (within each cell type for cell-type-specific methods MMF & MacSGP; across all 5 true
    programs vs all 10 candidate factors for global methods STAMP, SpiceMix, NMF).
  - Loading similarity = |R_W[i, j]|; unmatched true programs score 0.0.
  - Oriented activity correlation = sign(R_W[i, j]) * pearson(H_true[i], H_est[j])
    with sign = +1 if R_W >= 0 else -1; unmatched true programs score 0.0.

Composition pattern matching:
  - Direct cell-type-to-cell-type Pearson correlation & RMSE for MMF, MacSGP, RCTD.
  - Exact one-to-one Hungarian assignment maximizing sum signed Pearson r(pi_true[:, c], H_est[:, j])
    for global methods STAMP, SpiceMix, NMF (matching nonnegative spatial factors to proportions).

Optional strict (<1e-12) cross-checks (skipped cleanly if omitted):
  - `--paired4-csv`: cross-check MMF and MacSGP against `per_dataset_metrics.csv`.
  - `--sha256-manifest`: cross-check MMF final.npz SHA-256 against `--paired4-csv`.
  - `--archive-zip`: cross-check RCTD RMSE, composition matching, and archived signed
    program matching against `MMF_Supplement_Trimmed_SourceData_20261101.zip`.
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SEEDS = list(range(2026102901, 2026102951))
TRUE_PROG_TYPES = [0, 1, 1, 3, 4]
TRUE_PROG_LABELS = ["T1 P1", "T2 P1", "T2 P2", "T4 P1", "T5 P1"]


def linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Kuhn-Munkres (Hungarian) algorithm for rectangular cost matrices (pure NumPy)."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    transposed = False
    if cost.shape[0] > cost.shape[1]:
        cost = cost.T
        transposed = True
    n, m = cost.shape
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    row_ind = np.arange(n, dtype=np.int64)
    col_ind = np.empty(n, dtype=np.int64)
    for j in range(1, m + 1):
        if p[j] > 0:
            col_ind[p[j] - 1] = j - 1
    if transposed:
        order = np.argsort(col_ind)
        return col_ind[order], row_ind[order]
    return row_ind, col_ind


def pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    xm = x - x.mean()
    ym = y - y.mean()
    den = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    if den <= 1e-15:
        return 0.0
    return float(np.dot(xm, ym) / den)


def corr_matrix_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise Pearson correlation between rows of A (m, d) and rows of B (n, d)."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    Ac = A - A.mean(axis=1, keepdims=True)
    Bc = B - B.mean(axis=1, keepdims=True)
    An = np.linalg.norm(Ac, axis=1, keepdims=True)
    Bn = np.linalg.norm(Bc, axis=1, keepdims=True)
    den = An @ Bn.T
    out = np.zeros((A.shape[0], B.shape[0]), dtype=np.float64)
    np.divide(Ac @ Bc.T, den, out=out, where=den > 1e-15)
    return out


def _resolve_npz(base_dir: Path, seed: int, patterns: tuple[str, ...]) -> Path:
    for pat in patterns:
        cand = base_dir / pat.format(seed=seed)
        if cand.is_file():
            return cand
    tried = [str(base_dir / pat.format(seed=seed)) for pat in patterns]
    raise FileNotFoundError(f"Could not find NPZ for seed {seed}. Tried: {tried}")


def extract_truth_and_macsgp(backup_zip: Path, truth_macsgp_dir: Path, seeds: list[int]) -> None:
    """Extract compact truth & MacSGP cap=8 arrays from a computational supplement zip if missing."""
    truth_macsgp_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(backup_zip) as z:
        for seed in seeds:
            out_p = truth_macsgp_dir / f"{seed}.npz"
            if out_p.exists():
                continue
            member = f"MMF_computational_supplement/primary_simulations/fits/{seed}.npz"
            with np.load(io.BytesIO(z.read(member)), allow_pickle=False) as d:
                keep = {k: d[k] for k in d.files if k.startswith("truth_") or k.startswith("MacSGP_")}
                np.savez_compressed(out_p, **keep)
            extracted += 1
    if extracted:
        print(f"[OK] Extracted {extracted} compact truth+MacSGP npz files into {truth_macsgp_dir}")


def load_truth_and_macsgp(
    seed: int,
    truth_macsgp_dir: Path | None,
    truth_dir: Path | None,
    macsgp_dir: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load ground truth and MacSGP fit arrays from either combined or separate directories."""
    if truth_macsgp_dir is not None:
        p = _resolve_npz(truth_macsgp_dir, seed, ("{seed}.npz",))
        with np.load(p, allow_pickle=False) as tm:
            return (
                tm["truth_pi_true"].astype(np.float64),
                tm["truth_loadings_true"].astype(np.float64),
                tm["truth_h_true"].astype(np.float64),
                tm["truth_program_cell_type"].astype(int),
                tm["MacSGP_pi"].astype(np.float64),
                tm["MacSGP_loadings"].astype(np.float64),
                tm["MacSGP_h_mean"].astype(np.float64),
                tm["MacSGP_program_cell_type"].astype(int),
            )
    if truth_dir is None or macsgp_dir is None:
        raise ValueError("Provide either --truth-macsgp-dir OR both --truth-dir and --macsgp-dir.")
    tp = _resolve_npz(truth_dir, seed, ("input_{seed}/evaluation_only.npz", "{seed}/evaluation_only.npz", "{seed}.npz"))
    mp = _resolve_npz(macsgp_dir, seed, ("{seed}/final.npz", "sim_{seed}_MacSGP/final.npz", "{seed}.npz"))
    with np.load(tp, allow_pickle=False) as t, np.load(mp, allow_pickle=False) as m:
        return (
            t["pi_true"].astype(np.float64),
            t["loadings_true"].astype(np.float64),
            t["h_true"].astype(np.float64),
            t["program_cell_type"].astype(int),
            m["pi"].astype(np.float64),
            m["loadings"].astype(np.float64),
            m["h_mean"].astype(np.float64),
            m["program_cell_type"].astype(int),
        )


def match_celltype_programs(t_w, t_h, t_c, f_w, f_h, f_c):
    """Within-cell-type Hungarian matching maximizing |r_W| with sign(r_W) orienting H."""
    res = []
    for i in range(len(t_c)):
        res.append(
            {
                "true_program": i,
                "cell_type": int(t_c[i]),
                "matched_factor": -1,
                "loading_signed_r": 0.0,
                "loading_abs_r": 0.0,
                "sign": 1,
                "raw_activity_r": 0.0,
                "oriented_activity_r": 0.0,
            }
        )
    for c in range(5):
        ti = [i for i, tc in enumerate(t_c) if int(tc) == c]
        fj = [j for j, fc in enumerate(f_c) if int(fc) == c]
        if not ti or not fj:
            continue
        R = corr_matrix_rows(t_w[ti], f_w[fj])
        ri, ci = linear_sum_assignment(-np.abs(R))
        for i_loc, j_loc in zip(ri, ci):
            p = ti[int(i_loc)]
            q = fj[int(j_loc)]
            rw = float(R[i_loc, j_loc])
            sgn = 1 if rw >= 0.0 else -1
            rh_raw = pearson_1d(t_h[p], f_h[q])
            res[p] = {
                "true_program": p,
                "cell_type": c,
                "matched_factor": q,
                "loading_signed_r": rw,
                "loading_abs_r": abs(rw),
                "sign": sgn,
                "raw_activity_r": rh_raw,
                "oriented_activity_r": float(sgn * rh_raw),
            }
    return res


def match_global_programs(t_w, t_h, f_w, f_h_T, mode: str = "unified_abs"):
    """Global 5-vs-10 Hungarian matching.

    f_w: (10, G), f_h_T: (10, N)
    mode == 'unified_abs': maximize |r_W|, orient H by sign(r_W).
    mode == 'archived_signed': maximize signed r_W, raw H (for forensic verification only).
    """
    R = corr_matrix_rows(t_w, f_w)  # (5, 10)
    if mode == "unified_abs":
        cost = -np.abs(R)
    elif mode == "archived_signed":
        cost = -R
    else:
        raise ValueError(mode)
    ri, ci = linear_sum_assignment(cost)
    res = []
    for p, q in zip(ri, ci):
        p, q = int(p), int(q)
        rw = float(R[p, q])
        sgn = 1 if rw >= 0.0 else -1
        rh_raw = pearson_1d(t_h[p], f_h_T[q])
        res.append(
            {
                "true_program": p,
                "cell_type": TRUE_PROG_TYPES[p],
                "matched_factor": q,
                "loading_signed_r": rw,
                "loading_abs_r": abs(rw),
                "sign": sgn,
                "raw_activity_r": rh_raw,
                "oriented_activity_r": float(sgn * rh_raw),
            }
        )
    res.sort(key=lambda d: d["true_program"])
    return res


def match_global_composition(t_pi, f_act, use_abs: bool = False):
    """Match 5 true cell-type proportions (N, 5) to 10 global factor activities (N, 10)."""
    R = corr_matrix_rows(t_pi.T, f_act.T)  # (5, 10)
    cost = -np.abs(R) if use_abs else -R
    ri, ci = linear_sum_assignment(cost)
    out = []
    for c, q in zip(ri, ci):
        c, q = int(c), int(q)
        r = float(R[c, q])
        out.append({"cell_type": c, "matched_factor": q, "composition_r": abs(r) if use_abs else r})
    out.sort(key=lambda d: d["cell_type"])
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mmf-dir", type=Path, required=True, help="Directory with MMF primary-50 fits (<seed>.npz or sim_<seed>_MMF/final.npz).")
    p.add_argument("--baselines-dir", type=Path, required=True, help="Directory with RCTD/, STAMP/, SpiceMix/, NMF/ subdirectories.")
    p.add_argument("--truth-macsgp-dir", type=Path, default=None, help="Directory with combined truth+MacSGP <seed>.npz files.")
    p.add_argument("--truth-dir", type=Path, default=None, help="Alternative to --truth-macsgp-dir: directory with input_<seed>/evaluation_only.npz.")
    p.add_argument("--macsgp-dir", type=Path, default=None, help="Alternative to --truth-macsgp-dir: directory with MacSGP <seed>/final.npz.")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for rescore CSVs and representative seed JSON.")
    p.add_argument("--paired4-csv", type=Path, default=None, help="Optional per_dataset_metrics.csv for strict (<1e-12) MMF/MacSGP cross-check.")
    p.add_argument("--sha256-manifest", type=Path, default=None, help="Optional remote_sha256_manifest.json for MMF SHA-256 verification against --paired4-csv.")
    p.add_argument("--backup-zip", type=Path, default=None, help="Optional supplement zip from which missing truth_and_macsgp/<seed>.npz files are extracted.")
    p.add_argument("--archive-zip", type=Path, default=None, help="Optional MMF_Supplement_Trimmed_SourceData_20261101.zip for archived baseline cross-check.")
    p.add_argument("--representative-seed", type=int, default=2026102901, help="Seed exported to seed_<seed>_details.json (default: 2026102901).")
    p.add_argument("--seed-start", type=int, default=2026102901, help="First primary simulation seed (default: 2026102901).")
    p.add_argument("--n-seeds", type=int, default=50, help="Number of consecutive primary seeds (default: 50).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.truth_macsgp_dir is None and (args.truth_dir is None or args.macsgp_dir is None):
        raise ValueError("Specify --truth-macsgp-dir OR both --truth-dir and --macsgp-dir.")

    if args.backup_zip is not None and args.truth_macsgp_dir is not None:
        if args.backup_zip.is_file():
            extract_truth_and_macsgp(args.backup_zip, args.truth_macsgp_dir, seeds)
        else:
            print(f"[WARN] --backup-zip not found ({args.backup_zip}); skipping extraction.")

    # Optional cross-check tables
    paired4_prim = None
    if args.paired4_csv is not None:
        if args.paired4_csv.is_file():
            paired4 = pd.read_csv(args.paired4_csv)
            paired4_prim = paired4[paired4["regime"] == "primary_gradient"].set_index(["method", "seed"])
        else:
            print(f"[WARN] --paired4-csv not found ({args.paired4_csv}); skipping paired4 cross-check.")

    manifest = None
    if args.sha256_manifest is not None:
        if args.sha256_manifest.is_file():
            manifest = json.loads(args.sha256_manifest.read_text())
        else:
            print(f"[WARN] --sha256-manifest not found ({args.sha256_manifest}); skipping SHA-256 check.")

    arch_rctd = arch_comp = arch_prog = None
    if args.archive_zip is not None:
        if args.archive_zip.is_file():
            with zipfile.ZipFile(args.archive_zip) as z:
                arch_rctd = pd.read_csv(
                    io.BytesIO(z.read("MMF_supplement_trimmed_20261101/source_data/FigS1_RCTD_SourceData.csv"))
                ).set_index("seed")
                arch_comp = pd.read_csv(
                    io.BytesIO(z.read("MMF_supplement_trimmed_20261101/source_data/simulation_complete/composition_matching.csv"))
                )
                arch_comp = arch_comp[arch_comp["study"] == "primary50"].set_index(["method", "seed", "type"])
                arch_prog = pd.read_csv(
                    io.BytesIO(z.read("MMF_supplement_trimmed_20261101/source_data/simulation_complete/program_matching.csv"))
                )
                arch_prog = arch_prog[arch_prog["study"] == "primary50"].set_index(["method", "seed", "true_program"])
        else:
            print(f"[WARN] --archive-zip not found ({args.archive_zip}); skipping archived baseline cross-check.")

    per_seed_rows = []
    per_type_rows = []
    per_prog_rows = []
    seed1_details = {"seed": args.representative_seed, "composition": {}, "programs": {}}

    max_err_mmf_mac = 0.0
    max_err_rctd = 0.0
    max_err_arch_comp = 0.0
    max_err_arch_prog = 0.0
    alt_comp_abs = {m: [] for m in ("STAMP", "SpiceMix", "NMF")}

    for seed in seeds:
        t_pi, t_w, t_h, t_c, mac_pi, mac_w, mac_h, mac_c = load_truth_and_macsgp(
            seed, args.truth_macsgp_dir, args.truth_dir, args.macsgp_dir
        )
        assert list(t_c) == TRUE_PROG_TYPES

        if manifest is not None and paired4_prim is not None:
            assert (
                manifest["mmf_tau009"][str(seed)]["final_npz_sha256"]
                == str(paired4_prim.loc[("MMF", seed), "fit_sha256"])
            ), f"MMF SHA mismatch on seed {seed}"

        # 1. MMF & MacSGP
        mmf_path = _resolve_npz(args.mmf_dir, seed, ("{seed}.npz", "sim_{seed}_MMF/final.npz", "{seed}/final.npz"))
        with np.load(mmf_path, allow_pickle=False) as mmf_npz:
            mmf_pi = mmf_npz["pi"]
            mmf_w = mmf_npz["loadings"]
            mmf_h = mmf_npz["h_mean"]
            mmf_c = mmf_npz["program_cell_type"]

        for method, f_pi, f_w, f_h, f_c in [
            ("MMF", mmf_pi, mmf_w, mmf_h, mmf_c),
            ("MacSGP", mac_pi, mac_w, mac_h, mac_c),
        ]:
            pi_rs = [pearson_1d(t_pi[:, c], f_pi[:, c]) for c in range(5)]
            rmse = float(np.sqrt(np.mean((f_pi - t_pi) ** 2)))
            pm = match_celltype_programs(t_w, t_h, t_c, f_w, f_h, f_c)

            mean_pi_r = float(np.mean(pi_rs))
            mean_w = float(np.mean([d["loading_abs_r"] for d in pm]))
            mean_h = float(np.mean([d["oriented_activity_r"] for d in pm]))

            if paired4_prim is not None:
                ref = paired4_prim.loc[(method, seed)]
                max_err_mmf_mac = max(
                    max_err_mmf_mac,
                    abs(mean_pi_r - float(ref["proportion_r"])),
                    abs(rmse - float(ref["proportion_rmse"])),
                    abs(mean_w - float(ref["matched_loading_corr"])),
                    abs(mean_h - float(ref["matched_activity_corr"])),
                )

            per_seed_rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "composition_r": mean_pi_r,
                    "composition_rmse": rmse,
                    "loading_abs_r": mean_w,
                    "oriented_activity_r": mean_h,
                    "archived_loading_signed_r": np.nan,
                    "archived_activity_raw_r": np.nan,
                }
            )
            for c in range(5):
                per_type_rows.append(
                    {"seed": seed, "method": method, "cell_type": c, "matched_factor": c, "composition_r": pi_rs[c]}
                )
            for d in pm:
                per_prog_rows.append({"seed": seed, "method": method, **d})

            if seed == args.representative_seed:
                seed1_details["composition"][method] = [
                    {"cell_type": c, "matched_factor": c, "composition_r": pi_rs[c]} for c in range(5)
                ]
                seed1_details["programs"][method] = pm

        # 2. RCTD (composition only)
        try:
            rctd_path = _resolve_npz(
                args.baselines_dir,
                seed,
                (
                    "RCTD/{seed}.npz",
                    "RCTD/{seed}/final.npz",
                    "RCTD/{seed}/factors.npz",
                    "sim_{seed}_RCTD/factors.npz",
                    "sim_{seed}_RCTD/final.npz",
                    "results/sim_{seed}_RCTD/factors.npz",
                    "results/sim_{seed}_RCTD/final.npz",
                ),
            )
            with np.load(rctd_path, allow_pickle=False) as rctd:
                r_pi = rctd["pi"].astype(np.float64)
        except FileNotFoundError:
            csv_path = _resolve_npz(
                args.baselines_dir,
                seed,
                (
                    "sim_{seed}_RCTD/proportions.csv",
                    "results/sim_{seed}_RCTD/proportions.csv",
                    "RCTD/{seed}/proportions.csv",
                ),
            )
            r_pi = pd.read_csv(csv_path, index_col=0).to_numpy(dtype=np.float64)
        pi_rs = [pearson_1d(t_pi[:, c], r_pi[:, c]) for c in range(5)]
        rmse = float(np.sqrt(np.mean((r_pi - t_pi) ** 2)))
        if arch_rctd is not None:
            max_err_rctd = max(max_err_rctd, abs(rmse - float(arch_rctd.loc[seed, "composition_RMSE"])))
        for c in range(5):
            if arch_comp is not None:
                max_err_arch_comp = max(
                    max_err_arch_comp,
                    abs(pi_rs[c] - float(arch_comp.loc[("RCTD", seed, c + 1), "correlation"])),
                )
            per_type_rows.append(
                {"seed": seed, "method": "RCTD", "cell_type": c, "matched_factor": c, "composition_r": pi_rs[c]}
            )
        per_seed_rows.append(
            {
                "seed": seed,
                "method": "RCTD",
                "composition_r": float(np.mean(pi_rs)),
                "composition_rmse": rmse,
                "loading_abs_r": np.nan,
                "oriented_activity_r": np.nan,
                "archived_loading_signed_r": np.nan,
                "archived_activity_raw_r": np.nan,
            }
        )
        if seed == args.representative_seed:
            seed1_details["composition"]["RCTD"] = [
                {"cell_type": c, "matched_factor": c, "composition_r": pi_rs[c]} for c in range(5)
            ]

        # 3. Global baselines: STAMP, SpiceMix, NMF
        for method in ("STAMP", "SpiceMix", "NMF"):
            bf_path = _resolve_npz(
                args.baselines_dir,
                seed,
                (
                    f"{method}/{{seed}}.npz",
                    f"{method}/{{seed}}/final.npz",
                    f"{method}/{{seed}}/factors.npz",
                    f"sim_{{seed}}_{method}/factors.npz",
                    f"sim_{{seed}}_{method}/final.npz",
                    f"results/sim_{{seed}}_{method}/factors.npz",
                    f"results/sim_{{seed}}_{method}/final.npz",
                ),
            )
            with np.load(bf_path, allow_pickle=False) as bf:
                f_w = bf["loadings"].astype(np.float64)    # (10, G)
                f_act = bf["activity"].astype(np.float64)  # (N, 10)

            cm = match_global_composition(t_pi, f_act, use_abs=False)
            cm_abs = match_global_composition(t_pi, f_act, use_abs=True)
            alt_comp_abs[method].append(float(np.mean([d["composition_r"] for d in cm_abs])))

            for d in cm:
                c = d["cell_type"]
                if arch_comp is not None:
                    max_err_arch_comp = max(
                        max_err_arch_comp,
                        abs(d["composition_r"] - float(arch_comp.loc[(method, seed, c + 1), "correlation"])),
                    )
                per_type_rows.append({"seed": seed, "method": method, **d})

            pm_arch = match_global_programs(t_w, t_h, f_w, f_act.T, mode="archived_signed")
            if arch_prog is not None:
                for d in pm_arch:
                    p = d["true_program"]
                    ref_p = arch_prog.loc[(method, seed, p)]
                    max_err_arch_prog = max(
                        max_err_arch_prog,
                        abs(d["loading_signed_r"] - float(ref_p["loading_cosine"])),
                        abs(d["raw_activity_r"] - float(ref_p["activity_correlation"])),
                    )

            pm_uni = match_global_programs(t_w, t_h, f_w, f_act.T, mode="unified_abs")
            for d in pm_uni:
                per_prog_rows.append({"seed": seed, "method": method, **d})

            per_seed_rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "composition_r": float(np.mean([d["composition_r"] for d in cm])),
                    "composition_rmse": np.nan,
                    "loading_abs_r": float(np.mean([d["loading_abs_r"] for d in pm_uni])),
                    "oriented_activity_r": float(np.mean([d["oriented_activity_r"] for d in pm_uni])),
                    "archived_loading_signed_r": float(np.mean([d["loading_signed_r"] for d in pm_arch])),
                    "archived_activity_raw_r": float(np.mean([d["raw_activity_r"] for d in pm_arch])),
                }
            )
            if seed == args.representative_seed:
                seed1_details["composition"][method] = cm
                seed1_details["programs"][method] = pm_uni
                seed1_details.setdefault("programs_archived", {})[method] = pm_arch

    if paired4_prim is not None:
        assert max_err_mmf_mac < 1e-12, f"MMF/MacSGP mismatch vs paired4 CSV: {max_err_mmf_mac}"
        print(f"[OK] MMF & MacSGP vs paired4 CSV: max_err = {max_err_mmf_mac:.2e}")
    else:
        print("[INFO] --paired4-csv not provided; skipped MMF/MacSGP paired4 cross-check.")

    if arch_rctd is not None:
        assert max_err_rctd < 1e-12, f"RCTD RMSE mismatch vs archived CSV: {max_err_rctd}"
        assert max_err_arch_comp < 1e-12, f"Composition mismatch vs archived CSV: {max_err_arch_comp}"
        assert max_err_arch_prog < 1e-12, f"Archived signed program match mismatch: {max_err_arch_prog}"
        print(
            f"[OK] Archive zip cross-checks PASSED: "
            f"RCTD={max_err_rctd:.2e}, comp={max_err_arch_comp:.2e}, prog={max_err_arch_prog:.2e}"
        )
    else:
        print("[INFO] --archive-zip not provided; skipped archived baseline cross-check.")

    df_seed = pd.DataFrame(per_seed_rows)
    df_type = pd.DataFrame(per_type_rows)
    df_prog = pd.DataFrame(per_prog_rows)

    df_seed.to_csv(args.output_dir / "primary50_per_seed_metrics.csv", index=False)
    df_type.to_csv(args.output_dir / "primary50_per_type_composition.csv", index=False)
    df_prog.to_csv(args.output_dir / "primary50_per_program_recovery.csv", index=False)

    summary_rows = []
    method_order = ["MMF", "MacSGP", "RCTD", "STAMP", "SpiceMix", "NMF"]
    metrics = [
        "composition_r",
        "composition_rmse",
        "loading_abs_r",
        "oriented_activity_r",
        "archived_loading_signed_r",
        "archived_activity_raw_r",
    ]
    for m in method_order:
        sub = df_seed[df_seed["method"] == m]
        for col in metrics:
            vals = sub[col].dropna().to_numpy(dtype=np.float64)
            if len(vals) == 0:
                continue
            summary_rows.append(
                {
                    "method": m,
                    "metric": col,
                    "n": len(vals),
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)),
                    "mcse": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
                    "median": float(np.median(vals)),
                    "q25": float(np.percentile(vals, 25)),
                    "q75": float(np.percentile(vals, 75)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
            )
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(args.output_dir / "primary50_method_summary.csv", index=False)
    details_path = args.output_dir / f"seed_{args.representative_seed}_details.json"
    details_path.write_text(json.dumps(seed1_details, indent=2))

    print(f"\n=== PRIMARY-{len(seeds)} UNIFIED SUMMARY ({len(seeds)} replicates) ===")
    for m in method_order:
        sub = df_seed[df_seed["method"] == m]
        pi_r = sub["composition_r"].mean()
        rmse = sub["composition_rmse"].mean()
        w_r = sub["loading_abs_r"].mean()
        h_r = sub["oriented_activity_r"].mean()
        w_old = sub["archived_loading_signed_r"].mean()
        h_old = sub["archived_activity_raw_r"].mean()
        rmse_s = f"{rmse:.4f}" if np.isfinite(rmse) else "  N/A "
        w_s = f"{w_r:.4f}" if np.isfinite(w_r) else "  N/A "
        h_s = f"{h_r:.4f}" if np.isfinite(h_r) else "  N/A "
        old_s = f" (old signed: W={w_old:.4f}, H={h_old:.4f})" if np.isfinite(w_old) else ""
        print(f"  {m:<9s}: pi_r={pi_r:.4f}, rmse={rmse_s}, W_abs={w_s}, H_ori={h_s}{old_s}")

    print(f"[SAVED] Outputs written to {args.output_dir}")


if __name__ == "__main__":
    main()
