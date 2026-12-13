#!/usr/bin/env python3
"""Evaluate matched MMF vs MacSGP fits on the two mouse brain Visium sections.

Produces Table 1 and Supplement Tables S2-S3 metrics:
  - runtime_comparison.csv
  - rank_comparison.csv
  - cross_section_matching_all.csv
  - common_types_summary.csv  (equal-type-weighted mean |r| across types matched by both methods)
  - covariance_overlap.csv    (Appendix C.1 Frobenius cosine of Q_c without program matching)
  - deconv_pi_agreement.csv
  - summary_overview.csv / summary_overview.json

Optional: pass --marker-csv to also compute exploratory external-signature AUROC audits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "outputs" / "mouse_brain" / "summary"

DESCRIPTIVE_MMF_MARKERS = {
    "Oligodendrocyte": ["Ptprd", "Malat1", "Fgfr2", "Plp1", "Mal", "Apod"],
    "Astrocyte": ["Agt", "Sparc", "Itih3", "Mdk", "Timp3"],
    "HippocampalExc": ["Spink8", "Rnf220", "Neurod6", "Fgf13", "Hpca"],
    "Ext_L23": ["Vip", "Rnf220", "Npy", "Fgf13", "Calb1"],
    "Inhibitory": ["Npy", "Vip", "Cck", "Calb2", "Nnat", "Dlk1", "Ahi1", "Ttr", "Zic1", "Tcf7l2"],
}


def load_optional_signatures(marker_csv: Optional[Path]) -> List[Dict]:
    if marker_csv is None or not marker_csv.is_file():
        return []
    membership = pd.read_csv(marker_csv)
    signatures = []
    for (cell_type, marker_set), group in membership.groupby(["cell_type", "marker_set"], sort=False):
        astro = cell_type == "Astrocyte"
        signatures.append({
            "signature_id": ("Batiuk2020_" if astro else "Marques2016_") + marker_set,
            "target_cell_type": cell_type,
            "role": "within_type_state",
            "source": "Batiuk et al. (2020), Supplementary Data 2, AstroSeuratMarkers"
            if astro
            else "Marques et al. (2016), six MFOL genes named in the main text",
            "original_contrast": marker_set,
            "genes": group["gene"].drop_duplicates().tolist(),
        })
    signatures.extend([
        {
            "signature_id": "CrossType_Astro_in_Oligo",
            "target_cell_type": "Oligodendrocyte",
            "role": "cross_type_contamination",
            "source": "Canonical pan-astrocyte markers (negative control for Oligodendrocyte)",
            "genes": ["Aqp4", "Gfap", "Atp1a2", "Apoe", "Aldh1l1", "Slc1a2", "Slc1a3", "Sox9", "Gja1", "Aldoc"],
        },
        {
            "signature_id": "CrossType_Neuron_in_Astro",
            "target_cell_type": "Astrocyte",
            "role": "cross_type_contamination",
            "source": "Canonical pan-neuronal markers (negative control for Astrocyte)",
            "genes": ["Camk2a", "Slc17a7", "Snap25", "Syt1", "Nrgn", "Gad1", "Gad2", "Npy", "Sst", "Cplx2"],
        },
    ])
    return signatures


def _decode(arr) -> List[str]:
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in np.asarray(arr).ravel().tolist()]


def _pearson_mat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A0 = A - A.mean(axis=1, keepdims=True)
    B0 = B - B.mean(axis=1, keepdims=True)
    An = np.linalg.norm(A0, axis=1, keepdims=True)
    Bn = np.linalg.norm(B0, axis=1, keepdims=True)
    return (A0 @ B0.T) / np.maximum(An * Bn.T, 1e-12)


def _cosine_mat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    An = np.linalg.norm(A, axis=1, keepdims=True)
    Bn = np.linalg.norm(B, axis=1, keepdims=True)
    return (A @ B.T) / np.maximum(An * Bn.T, 1e-12)


def _topk_overlap(v1: np.ndarray, v2: np.ndarray, k: int, mode: str = "abs") -> float:
    if mode == "abs":
        s1 = set(np.argsort(-np.abs(v1))[:k].tolist())
        s2 = set(np.argsort(-np.abs(v2))[:k].tolist())
    elif mode == "pos":
        s1 = set(np.argsort(-v1)[:k].tolist())
        s2 = set(np.argsort(-v2)[:k].tolist())
    elif mode == "neg":
        s1 = set(np.argsort(v1)[:k].tolist())
        s2 = set(np.argsort(v2)[:k].tolist())
    else:
        raise ValueError(mode)
    return len(s1 & s2) / float(k)


def _mwu_auroc(scores: np.ndarray, in_mask: np.ndarray):
    pos = scores[in_mask]
    neg = scores[~in_mask]
    res = mannwhitneyu(pos, neg, alternative="greater")
    auroc = float(res.statistic) / float(len(pos) * len(neg))
    return auroc, float(res.pvalue)


def _cov_frobenius_cosine(W1: np.ndarray, var1: np.ndarray, W2: np.ndarray, var2: np.ndarray) -> float:
    Q1 = (W1 * var1[:, None]).T @ W1
    Q2 = (W2 * var2[:, None]).T @ W2
    denom = float(np.linalg.norm(Q1, "fro") * np.linalg.norm(Q2, "fro"))
    return float(np.sum(Q1 * Q2) / denom) if denom > 0 else np.nan


def load_fit(npz_path: Path, manifest_path: Optional[Path] = None) -> Dict:
    with np.load(npz_path, allow_pickle=True) as d:
        genes = _decode(d["genes"])
        cell_types = _decode(d["cell_types"])
        pi = np.asarray(d["pi"], dtype=np.float64)
        loadings = np.asarray(d["loadings"], dtype=np.float64)
        h_mean = np.asarray(d["h_mean"], dtype=np.float64)
        pct = np.asarray(d["program_cell_type"], dtype=np.int64)
        pidx = np.asarray(d["program_index"], dtype=np.int64)
        v = np.asarray(d["prior_variance"], dtype=np.float64) if "prior_variance" in d.files else (np.asarray(d["v"], dtype=np.float64) if "v" in d.files else np.var(h_mean, axis=1))
        if "selected_ranks" in d.files:
            ranks = [int(x) for x in np.asarray(d["selected_ranks"]).ravel().tolist()]
        else:
            ranks = [int(np.sum(pct == c)) for c in range(len(cell_types))]
    manifest = {}
    if manifest_path and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "npz_path": str(npz_path),
        "genes": genes,
        "cell_types": cell_types,
        "pi": pi,
        "loadings": loadings,
        "h_mean": h_mean,
        "v": v,
        "program_cell_type": pct,
        "program_index": pidx,
        "selected_ranks": ranks,
        "manifest": manifest,
    }


def _find_manifest(fit_dir: Path, manifest_dir: Optional[Path], section: str) -> Optional[Path]:
    cands = [fit_dir / section / "run_manifest.json"]
    if manifest_dir is not None:
        cands.extend([
            manifest_dir / f"{section}_run_manifest.json",
            manifest_dir / section / "run_manifest.json",
        ])
    for p in cands:
        if p.is_file():
            return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmf-dir", type=Path, required=True, help="Directory with MMF Visium_1/final.npz & Visium_2/final.npz")
    parser.add_argument("--mmf-manifest-dir", type=Path, default=None, help="Optional directory containing Visium_{1,2}_run_manifest.json")
    parser.add_argument("--macsgp-dir", type=Path, required=True, help="Directory with MacSGP Visium_1/final.npz & Visium_2/final.npz")
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional directory containing Visium_1.npz & Visium_2.npz (needed for --marker-csv)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mmf-k-max", type=int, default=3)
    parser.add_argument("--macsgp-k-max", type=int, default=8)
    parser.add_argument("--marker-csv", type=Path, default=None, help="Optional published_panel_membership.csv for exploratory AUROC audit")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    method_specs = [
        (
            "MMF",
            args.mmf_k_max,
            args.mmf_dir / "Visium_1/final.npz",
            _find_manifest(args.mmf_dir, args.mmf_manifest_dir, "Visium_1"),
            args.mmf_dir / "Visium_2/final.npz",
            _find_manifest(args.mmf_dir, args.mmf_manifest_dir, "Visium_2"),
        ),
        (
            "MacSGP",
            args.macsgp_k_max,
            args.macsgp_dir / "Visium_1/final.npz",
            _find_manifest(args.macsgp_dir, None, "Visium_1"),
            args.macsgp_dir / "Visium_2/final.npz",
            _find_manifest(args.macsgp_dir, None, "Visium_2"),
        ),
    ]

    methods: Dict[str, Dict] = {}
    kmax_map: Dict[str, int] = {}
    for mname, kmax, f1p, m1p, f2p, m2p in method_specs:
        if f1p.is_file() and f2p.is_file():
            methods[mname] = {
                "Visium_1": load_fit(f1p, m1p),
                "Visium_2": load_fit(f2p, m2p),
            }
            kmax_map[mname] = kmax
        else:
            print(f"[WARN] Skipping {mname}: missing {f1p} or {f2p}")

    if "MMF" not in methods:
        raise FileNotFoundError(f"MMF fits not found under {args.mmf_dir}")

    cell_types = methods["MMF"]["Visium_1"]["cell_types"]
    genes = methods["MMF"]["Visium_1"]["genes"]
    G = len(genes)
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    for mname, secs in methods.items():
        for sec, fit in secs.items():
            assert fit["cell_types"] == cell_types, f"Cell type mismatch in {mname} {sec}"
            assert fit["genes"] == genes, f"Gene mismatch in {mname} {sec}"

    # 1. Runtime comparison
    rt_rows = []
    for mname, secs in methods.items():
        for sec in ["Visium_1", "Visium_2"]:
            man = secs[sec]["manifest"]
            ranks_bio = [r for ct, r in zip(cell_types, secs[sec]["selected_ranks"]) if ct != "UnknownLowQ"]
            n_hit = sum(1 for r in ranks_bio if r >= kmax_map[mname])
            if mname == "MMF":
                t_tot = float(man.get("elapsed_seconds", np.nan))
                t_dec = t_ksel = t_sgp = vram = np.nan
            else:
                t_dec = float(man.get("elapsed_seconds_deconv", np.nan))
                t_ksel = float(man.get("elapsed_seconds_kselect", np.nan))
                t_sgp = float(man.get("elapsed_seconds_sgp", np.nan))
                t_tot = float(man.get("elapsed_seconds_total", np.nan))
                vram = float(man.get("peak_gpu_memory_mb", np.nan))
            rt_rows.append({
                "method": mname,
                "section": sec,
                "k_max": kmax_map[mname],
                "n_spots": int(secs[sec]["pi"].shape[0]),
                "n_genes": G,
                "n_programs": int(sum(ranks_bio)),
                "n_hit_k_max_16types": int(n_hit),
                "elapsed_seconds_deconv": t_dec,
                "elapsed_seconds_kselect": t_ksel,
                "elapsed_seconds_sgp": t_sgp,
                "elapsed_seconds_total": t_tot,
                "elapsed_minutes_total": t_tot / 60.0 if np.isfinite(t_tot) else np.nan,
                "elapsed_hours_total": t_tot / 3600.0 if np.isfinite(t_tot) else np.nan,
                "peak_gpu_memory_mb": vram,
                "concurrency": int(man.get("concurrency", 1)),
                "input_sha256": man.get("input_sha256", ""),
            })
    df_rt = pd.DataFrame(rt_rows)
    df_rt.to_csv(out_dir / "runtime_comparison.csv", index=False)

    # 2. Rank comparison (Table S2)
    rank_rows = []
    for c, ct in enumerate(cell_types):
        row = {"cell_type_idx": c, "cell_type": ct, "is_nuisance": ct == "UnknownLowQ"}
        for mname in methods:
            row[f"{mname}_S1"] = methods[mname]["Visium_1"]["selected_ranks"][c]
            row[f"{mname}_S2"] = methods[mname]["Visium_2"]["selected_ranks"][c]
        rank_rows.append(row)
    df_ranks = pd.DataFrame(rank_rows)
    df_ranks.to_csv(out_dir / "rank_comparison.csv", index=False)

    # 3. Cross-section Hungarian matching (Table 1, Table S3, Fig S12)
    match_rows = []
    for mname, secs in methods.items():
        f1, f2 = secs["Visium_1"], secs["Visium_2"]
        for c, ct in enumerate(cell_types):
            idx1 = np.flatnonzero(f1["program_cell_type"] == c)
            idx2 = np.flatnonzero(f2["program_cell_type"] == c)
            if len(idx1) == 0 or len(idx2) == 0:
                continue
            W1, W2 = f1["loadings"][idx1], f2["loadings"][idx2]
            rmat = _pearson_mat(W1, W2)
            cmat = _cosine_mat(W1, W2)
            rr, cc = linear_sum_assignment(-np.abs(rmat))
            for i, j in zip(rr, cc):
                signed_r = float(rmat[i, j])
                abs_r = abs(signed_r)
                signed_c = float(cmat[i, j])
                abs_c = abs(signed_c)
                sgn = 1.0 if signed_r >= 0 else -1.0
                w1, w2_aligned = W1[i], sgn * W2[j]
                match_rows.append({
                    "method": mname,
                    "cell_type": ct,
                    "s1_prog_idx": int(f1["program_index"][idx1[i]]),
                    "s2_prog_idx": int(f2["program_index"][idx2[j]]),
                    "s1_flat_idx": int(idx1[i]),
                    "s2_flat_idx": int(idx2[j]),
                    "abs_pearson_r": abs_r,
                    "signed_pearson_r": signed_r,
                    "abs_cosine": abs_c,
                    "signed_cosine": signed_c,
                    "top20_abs_overlap": _topk_overlap(w1, w2_aligned, 20, "abs"),
                    "top50_abs_overlap": _topk_overlap(w1, w2_aligned, 50, "abs"),
                    "top20_pos_overlap": _topk_overlap(w1, w2_aligned, 20, "pos"),
                    "top20_neg_overlap": _topk_overlap(w1, w2_aligned, 20, "neg") if mname != "MMF" else np.nan,
                })
    df_match = pd.DataFrame(match_rows)
    df_match.to_csv(out_dir / "cross_section_matching_all.csv", index=False)

    # 3b. Common-types equal-type-weighted mean |r| (Appendix C.2)
    if "MacSGP" in methods and len(df_match):
        mmf_types = set(df_match[df_match["method"] == "MMF"]["cell_type"])
        mac_types = set(df_match[df_match["method"] == "MacSGP"]["cell_type"])
        common_types = sorted(mmf_types & mac_types)
        ct_rows = []
        for ct in common_types:
            r_mmf = float(df_match[(df_match["method"] == "MMF") & (df_match["cell_type"] == ct)]["abs_pearson_r"].mean())
            r_mac = float(df_match[(df_match["method"] == "MacSGP") & (df_match["cell_type"] == ct)]["abs_pearson_r"].mean())
            ct_rows.append({"cell_type": ct, "MMF_mean_abs_r": r_mmf, "MacSGP_mean_abs_r": r_mac})
        df_ct = pd.DataFrame(ct_rows)
        df_ct.to_csv(out_dir / "common_types.csv", index=False)
        pd.DataFrame([{
            "n_common_types": len(common_types),
            "MMF_equal_type_mean_abs_r": float(df_ct["MMF_mean_abs_r"].mean()) if len(df_ct) else np.nan,
            "MacSGP_equal_type_mean_abs_r": float(df_ct["MacSGP_mean_abs_r"].mean()) if len(df_ct) else np.nan,
        }]).to_csv(out_dir / "common_types_summary.csv", index=False)

    # 3c. Appendix C.1 gene covariance Frobenius cosine for MMF
    cov_rows = []
    f1_mmf, f2_mmf = methods["MMF"]["Visium_1"], methods["MMF"]["Visium_2"]
    for c, ct in enumerate(cell_types):
        idx1 = np.flatnonzero(f1_mmf["program_cell_type"] == c)
        idx2 = np.flatnonzero(f2_mmf["program_cell_type"] == c)
        if len(idx1) == 0 or len(idx2) == 0:
            continue
        sc = _cov_frobenius_cosine(
            f1_mmf["loadings"][idx1], f1_mmf["v"][idx1],
            f2_mmf["loadings"][idx2], f2_mmf["v"][idx2],
        )
        cov_rows.append({"cell_type": ct, "K_S1": int(len(idx1)), "K_S2": int(len(idx2)), "frobenius_cosine": sc})
    df_cov = pd.DataFrame(cov_rows)
    df_cov.to_csv(out_dir / "covariance_overlap.csv", index=False)

    # 4. Deconvolution pi agreement (Appendix C.2)
    pi_rows = []
    if "MacSGP" in methods:
        for sec in ["Visium_1", "Visium_2"]:
            pi_mmf = methods["MMF"][sec]["pi"]
            pi_mac = methods["MacSGP"][sec]["pi"]
            for c, ct in enumerate(cell_types):
                pi_rows.append({
                    "section": sec,
                    "cell_type": ct,
                    "is_nuisance": ct == "UnknownLowQ",
                    "mmf_joint_final_mean_pi": float(pi_mmf[:, c].mean()),
                    "macsgp_stage1_mean_pi": float(pi_mac[:, c].mean()),
                    "pearson_r": float(pearsonr(pi_mmf[:, c], pi_mac[:, c]).statistic),
                    "spearman_rho": float(spearmanr(pi_mmf[:, c], pi_mac[:, c]).statistic),
                    "mae": float(np.mean(np.abs(pi_mmf[:, c] - pi_mac[:, c]))),
                })
    df_pi = pd.DataFrame(pi_rows)
    if len(df_pi):
        df_pi.to_csv(out_dir / "deconv_pi_agreement.csv", index=False)

    # 5. Optional exploratory external-signature audit (only when --marker-csv is provided)
    ext_sigs = load_optional_signatures(args.marker_csv)
    sig_registry = []
    if ext_sigs and args.data_dir is not None:
        raw_lognorm = {}
        for sec in ["Visium_1", "Visium_2"]:
            with np.load(args.data_dir / f"{sec}.npz", allow_pickle=True) as rd:
                Y = np.asarray(rd["Y"], dtype=np.float64)
                lib = np.asarray(rd["library_size"], dtype=np.float64).reshape(-1) if "library_size" in rd.files else Y.sum(axis=1)
                raw_lognorm[sec] = np.log1p(1e4 * Y / np.maximum(lib[:, None], 1.0))

        for sig in ext_sigs:
            present = [g for g in sig["genes"] if g in gene_to_idx]
            sig_registry.append({**sig, "n_total": len(sig["genes"]), "n_in_panel": len(present), "panel_genes": present})

        sig_rows = []
        for mname, secs in methods.items():
            for sec in ["Visium_1", "Visium_2"]:
                fit = secs[sec]
                for srec in sig_registry:
                    if not srec["panel_genes"]:
                        continue
                    ct = srec["target_cell_type"]
                    c = cell_types.index(ct)
                    in_mask = np.zeros(G, dtype=bool)
                    for g in srec["panel_genes"]:
                        in_mask[gene_to_idx[g]] = True
                    for flat_i in np.flatnonzero(fit["program_cell_type"] == c):
                        w = fit["loadings"][flat_i]
                        auroc, pval = _mwu_auroc(np.abs(w), in_mask)
                        sig_rows.append({
                            "method": mname, "section": sec, "cell_type": ct,
                            "signature_id": srec["signature_id"],
                            "program_index": int(fit["program_index"][flat_i]),
                            "auroc_abs": auroc, "pval_abs": pval,
                        })
        pd.DataFrame(sig_rows).to_csv(out_dir / "external_signature_audit_published.csv", index=False)

    # 6. Summary overview (Table 1 & Table S3)
    bio_ranks = df_ranks[~df_ranks["is_nuisance"]]
    summary_rows = []
    for mname in methods:
        rt_m = df_rt[df_rt["method"] == mname]
        mt_m = df_match[df_match["method"] == mname]
        s1_progs = int(bio_ranks[f"{mname}_S1"].sum())
        s2_progs = int(bio_ranks[f"{mname}_S2"].sum())
        n_matched = int(len(mt_m))
        summary_rows.append({
            "method": mname,
            "k_max": kmax_map[mname],
            "runtime_S1_min": float(rt_m[rt_m["section"] == "Visium_1"]["elapsed_minutes_total"].iloc[0]),
            "runtime_S2_min": float(rt_m[rt_m["section"] == "Visium_2"]["elapsed_minutes_total"].iloc[0]),
            "programs_S1": s1_progs,
            "programs_S2": s2_progs,
            "rank_exact_agree_16types": int((bio_ranks[f"{mname}_S1"] == bio_ranks[f"{mname}_S2"]).sum()),
            "n_matched_pairs": n_matched,
            "n_unmatched_programs": s1_progs + s2_progs - 2 * n_matched,
            "mean_cross_sec_abs_r": float(mt_m["abs_pearson_r"].mean()) if n_matched else np.nan,
            "median_cross_sec_abs_r": float(mt_m["abs_pearson_r"].median()) if n_matched else np.nan,
            "median_top20_abs_overlap": float(mt_m["top20_abs_overlap"].median()) if n_matched else np.nan,
            "median_top50_abs_overlap": float(mt_m["top50_abs_overlap"].median()) if n_matched else np.nan,
        })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "summary_overview.csv", index=False)

    overview = {
        "summary_table": summary_rows,
        "covariance_median_frobenius_cosine": float(df_cov["frobenius_cosine"].median()) if len(df_cov) else None,
        "deconv_pi_bio_median_pearson_r_S1": (
            float(df_pi[(df_pi["section"] == "Visium_1") & (~df_pi["is_nuisance"])]["pearson_r"].median())
            if len(df_pi)
            else None
        ),
        "deconv_pi_bio_median_pearson_r_S2": (
            float(df_pi[(df_pi["section"] == "Visium_2") & (~df_pi["is_nuisance"])]["pearson_r"].median())
            if len(df_pi)
            else None
        ),
    }
    (out_dir / "summary_overview.json").write_text(json.dumps(overview, indent=2) + "\n", encoding="utf-8")

    print("=== SUMMARY OVERVIEW ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
