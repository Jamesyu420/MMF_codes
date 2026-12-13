#!/usr/bin/env python3
"""Rebuild paired mouse-brain tables and aligned glial activity maps from two inputs and four fits.

Exports:
  - summary_overview.csv, cross_section_matching_all.csv, rank_comparison.csv,
    runtime_comparison.csv, deconv_pi_agreement.csv, input_overlap.csv,
    covariance_overlap.csv, spatial_source.csv
  - Visium_1_maps.npz, Visium_2_maps.npz (aligned Oligodendrocyte/Astrocyte maps for Fig S11)

Optional: pass --marker-csv to also export published_panel_scores.csv,
all_program_panel_scores.csv, and negative_controls.csv.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

METHODS = ("MMF", "MacSGP")
SECTIONS = ("Visium_1", "Visium_2")
FOCUS = {"Oligodendrocyte": "Oligo", "Astrocyte": "Astro"}
CONTROL = {
    "Oligodendrocyte": (
        "CrossType_Astro_in_Oligo",
        "Aqp4 Gfap Atp1a2 Apoe Aldh1l1 Slc1a2 Slc1a3 Sox9 Gja1 Aldoc".split(),
    ),
    "Astrocyte": (
        "CrossType_Neuron_in_Astro",
        "Camk2a Slc17a7 Snap25 Syt1 Nrgn Gad1 Gad2 Npy Sst Cplx2".split(),
    ),
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def corr(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def ranks(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average").to_numpy()


def rho(x: np.ndarray, y: np.ndarray) -> float:
    return corr(ranks(x), ranks(y))


def auc(values: np.ndarray, keep: np.ndarray) -> float:
    a = int(keep.sum())
    b = len(keep) - a
    return float((ranks(values)[keep].sum() - a * (a + 1) / 2) / (a * b))


def match(w1: np.ndarray, w2: np.ndarray):
    if len(w1) > len(w2):
        return [(j, i) for i, j in match(w2, w1)]
    if not len(w1):
        return []
    cor = np.array([[abs(corr(x, y)) for y in w2] for x in w1])
    best = max(permutations(range(len(w2)), len(w1)), key=lambda j: sum(cor[i, k] for i, k in enumerate(j)))
    return list(enumerate(best))


def top(v: np.ndarray, k: int):
    return set(np.argsort(-np.abs(v), kind="stable")[:k])


def cov_cosine(w1: np.ndarray, v1: np.ndarray, w2: np.ndarray, v2: np.ndarray) -> float:
    q1 = (w1 * v1[:, None]).T @ w1
    q2 = (w2 * v2[:, None]).T @ w2
    denom = float(np.linalg.norm(q1, "fro") * np.linalg.norm(q2, "fro"))
    return float(np.sum(q1 * q2) / denom) if denom > 0 else np.nan


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, type=Path, help="Directory with Visium_1.npz and Visium_2.npz")
    p.add_argument("--mmf", required=True, type=Path, help="Directory with MMF Visium_1/ and Visium_2/ fits")
    p.add_argument("--macsgp", required=True, type=Path, help="Directory with MacSGP Visium_1/ and Visium_2/ fits")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--macsgp-k-max", type=int, default=8)
    p.add_argument("--marker-csv", type=Path, default=None, help="Optional published_panel_membership.csv")
    args = p.parse_args()

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    membership: Optional[pd.DataFrame] = pd.read_csv(args.marker_csv) if (args.marker_csv and args.marker_csv.is_file()) else None

    fit, src, arrays = {}, {}, {}
    rtime, pirows, matchrows, spatial, rankrows, covrows = [], [], [], [], [], []
    published, allsc, controls = [], [], []
    track = {}

    for sec in SECTIONS:
        ip = args.inputs / f"{sec}.npz"
        ih = sha(ip)
        with np.load(ip, allow_pickle=True) as z:
            src[sec] = {k: z[k] for k in ("Y", "coords", "genes", "cell_types") if k in z.files}
            for opt_k in ("spot_names", "total_counts"):
                if opt_k in z.files:
                    src[sec][opt_k] = z[opt_k]
        d = src[sec]
        n, g = d["Y"].shape
        ct = d["cell_types"]
        arrays[sec] = {"coords": d["coords"], "genes": d["genes"].astype(str)}

        for m, path in zip(METHODS, (args.mmf, args.macsgp)):
            fp = path / sec / "final.npz"
            mp = fp.parent / "run_manifest.json"
            man = json.loads(mp.read_text()) if mp.is_file() else {}
            if "input_sha256" in man:
                assert man["input_sha256"] == ih, f"Input SHA mismatch for {m} {sec}"
            if m == "MacSGP" and man:
                assert man["k_max"] == args.macsgp_k_max
                assert man["stab_thresh"] == 0.8 and man["rel_gain_thresh"] == 0.001
                assert man["n_repeats"] == 5 and man["alpha"] == 0.05
                assert man["exclude_types"] == ["UnknownLowQ"]
            with np.load(fp, allow_pickle=True) as z:
                f = {k: z[k] for k in ("loadings", "h_mean", "program_index", "program_cell_type", "pi")}
                f["v"] = z["prior_variance"] if "prior_variance" in z.files else (z["v"] if "v" in z.files else np.var(f["h_mean"], axis=1))
                assert np.array_equal(z["genes"], d["genes"]) and np.array_equal(z["cell_types"], ct)
            f["ranks"] = np.bincount(f["program_cell_type"], minlength=len(ct))
            if man:
                exp_ranks = man.get("final_ranks") if m == "MMF" else man.get("selected_ranks")
                if exp_ranks is not None:
                    assert np.array_equal(f["ranks"], exp_ranks)
            f["input_sha256"] = ih
            f["fit_sha256"] = sha(fp)
            fit[m, sec] = f
            nsec = float(man.get("elapsed_seconds", np.nan)) if m == "MMF" else float(man.get("elapsed_seconds_total", np.nan))
            rtime.append(dict(
                method=m, section=sec, n_spots=n, n_genes=g, n_programs=len(f["loadings"]),
                elapsed_seconds_total=nsec, elapsed_minutes_total=nsec / 60.0 if np.isfinite(nsec) else np.nan,
                gpu=man.get("gpu", man.get("gpu_name")), concurrency=man.get("concurrency"),
                input_sha256=ih, fit_sha256=f["fit_sha256"],
            ))
        for j, t in enumerate(ct):
            a_pi, b_pi = [fit[m, sec]["pi"][:, j] for m in METHODS]
            pirows.append(dict(
                section=sec, cell_type=str(t),
                mmf_joint_final_mean_pi=float(a_pi.mean()), macsgp_stage1_mean_pi=float(b_pi.mean()),
                pearson_r=corr(a_pi, b_pi), spearman_rho=rho(a_pi, b_pi), mae=float(np.abs(a_pi - b_pi).mean()),
            ))

    # Prepared-input overlap check (3,607 shared barcodes in Main Sec. 4.1)
    a, b = (src[s] for s in SECTIONS)
    assert np.array_equal(a["genes"], b["genes"])
    if "spot_names" in a and "spot_names" in b:
        ids = [pd.Index(z["spot_names"].astype(str)) for z in (a, b)]
        assert all(idx.is_unique for idx in ids)
        common = ids[0].intersection(ids[1])
        ix, iy = [idx.get_indexer(common) for idx in ids]
        equal_rows = (a["Y"][ix] == b["Y"][iy]).all(axis=1)
        overlap_rec = dict(
            input1_spots=len(ids[0]), input2_spots=len(ids[1]), common_barcodes=len(common),
            genes=len(a["genes"]), identical_gene_count_rows=int(equal_rows.sum()),
            input1_only=len(ids[0]) - len(common), input2_only=len(ids[1]) - len(common),
        )
        if "total_counts" in a and "total_counts" in b:
            overlap_rec["identical_total_counts"] = int((a["total_counts"][ix] == b["total_counts"][iy]).sum())
        pd.DataFrame([overlap_rec]).to_csv(out / "input_overlap.csv", index=False)

    ct = src[SECTIONS[0]]["cell_types"]
    for j, t in enumerate(ct):
        t_str = str(t)
        rankrows.append(dict(
            cell_type=t_str,
            is_nuisance=(t_str == "UnknownLowQ"),
            **{f"{m}_S{i}": int(fit[m, s]["ranks"][j]) for m in METHODS for i, s in enumerate(SECTIONS, 1)},
        ))
        for m in METHODS:
            fa, fb = [fit[m, s] for s in SECTIONS]
            ii, jj = [np.flatnonzero(z["program_cell_type"] == j) for z in (fa, fb)]
            if m == "MMF" and len(ii) and len(jj):
                covrows.append(dict(
                    cell_type=t_str, K_S1=int(len(ii)), K_S2=int(len(jj)),
                    frobenius_cosine=cov_cosine(fa["loadings"][ii], fa["v"][ii], fb["loadings"][jj], fb["v"][jj]),
                ))
            for k, l in match(fa["loadings"][ii], fb["loadings"][jj]):
                u, v = ii[k], jj[l]
                w1, w2 = fa["loadings"][u], fb["loadings"][v]
                r = corr(w1, w2)
                matchrows.append(dict(
                    method=m, cell_type=t_str,
                    s1_prog_idx=int(fa["program_index"][u]), s2_prog_idx=int(fb["program_index"][v]),
                    s1_flat_idx=int(u), s2_flat_idx=int(v),
                    signed_pearson_r=r, abs_pearson_r=abs(r),
                    top20_abs_overlap=len(top(w1, 20) & top(w2, 20)) / 20.0,
                    top50_abs_overlap=len(top(w1, 50) & top(w2, 50)) / 50.0,
                ))
                if t_str in FOCUS and int(fa["program_index"][u]) == 0:
                    track[m, t_str] = (u, v, r)

    rm = pd.DataFrame(matchrows)
    rr = pd.DataFrame(rankrows)
    rt = pd.DataFrame(rtime)
    overview = []
    for m in METHODS:
        k = rr[~rr.is_nuisance]
        f = rm[rm.method == m]
        a_sum = int(k[f"{m}_S1"].sum())
        b_sum = int(k[f"{m}_S2"].sum())
        overview.append(dict(
            method=m, programs_S1=a_sum, programs_S2=b_sum,
            n_matched_pairs=len(f), n_unmatched_programs=a_sum + b_sum - 2 * len(f),
            rank_exact_agree_16types=int((k[f"{m}_S1"] == k[f"{m}_S2"]).sum()),
            mean_cross_sec_abs_r=float(f.abs_pearson_r.mean()) if len(f) else np.nan,
            median_cross_sec_abs_r=float(f.abs_pearson_r.median()) if len(f) else np.nan,
            median_top20_abs_overlap=float(f.top20_abs_overlap.median()) if len(f) else np.nan,
            median_top50_abs_overlap=float(f.top50_abs_overlap.median()) if len(f) else np.nan,
        ))

    ct_list = [str(x) for x in ct]
    for i, sec in enumerate(SECTIONS):
        d = src[sec]
        genes = d["genes"].astype(str)
        for t, short in FOCUS.items():
            if ("MMF", t) not in track or ("MacSGP", t) not in track:
                continue
            j = ct_list.index(t)
            masks = [fit[m, sec]["pi"][:, j] > 0.05 for m in METHODS]
            mask = masks[0] & masks[1]
            primary = [(fit[m, sec], track[m, t][i]) for m in METHODS]
            w = [f["loadings"][u] for f, u in primary]
            h = [f["h_mean"][u] for f, u in primary]
            rawr = corr(*w)
            crosssign = 1 if rawr >= 0 else -1
            rh = rho(h[0][mask], crosssign * h[1][mask])
            arrays[sec][f"{short}_mask"] = mask
            for m, (f, u), sign in zip(METHODS, primary, (1, crosssign)):
                arrays[sec][f"{short}_{m}_h"] = sign * f["h_mean"][u]
                arrays[sec][f"{short}_{m}_w"] = sign * f["loadings"][u]
                spatial.append(dict(
                    section=sec, cell_type=t, method=m, source_program_index=int(f["program_index"][u]),
                    sign=sign, active_spots=int(mask.sum()), mmf_visible=int(masks[0].sum()),
                    macsgp_visible=int(masks[1].sum()), total_spots=len(mask),
                    input_sha256=f["input_sha256"], fit_sha256=f["fit_sha256"],
                    raw_cross_loading_r=rawr, oriented_cross_activity_rho=rh,
                ))
                if membership is not None:
                    sets = {name: df.gene.tolist() for name, df in membership[membership.cell_type == t].groupby("marker_set")}
                    cname, cl = CONTROL[t]
                    sets[cname] = cl
                    for name, gl in sets.items():
                        mk = np.isin(genes, gl)
                        n_in = int(mk.sum())
                        if n_in == 0:
                            continue
                        if name.startswith("CrossType"):
                            controls.append(dict(
                                method=m, section=sec, cell_type=t, signature_id=name,
                                n_in_panel=n_in, program_index=int(f["program_index"][u]),
                                auroc_abs=auc(np.abs(f["loadings"][u]), mk),
                                in_top20_abs=sum(int(mk[idx]) for idx in top(f["loadings"][u], 20)),
                            ))
                            continue
                        for e in np.flatnonzero(f["program_cell_type"] == j):
                            allsc.append(dict(
                                method=m, section=sec, cell_type=t, marker_set=name,
                                n_in_panel=n_in, n_source=len(gl), n_background=len(genes),
                                program_index=int(f["program_index"][e]), is_tracked=(e == u),
                                auc_abs=auc(np.abs(f["loadings"][e]), mk),
                            ))
                        first = fit[m, SECTIONS[0]]["loadings"][track[m, t][0]]
                        orient = 1 if (m == "MMF" or auc(first, mk) >= 0.5) else -1
                        if i and m == "MacSGP" and track[m, t][2] < 0:
                            orient *= -1
                        total = d["Y"].sum(axis=1)
                        score = np.log1p(10000.0 * d["Y"][:, mk] / total[:, None]).mean(axis=1)
                        published.append(dict(
                            marker_set=name, cell_type=t, method=m, section=sec,
                            n_in_panel=n_in, n_source=len(gl), n_background=len(genes),
                            program_index=int(f["program_index"][u]), s1_to_s2_r=track[m, t][2],
                            direction=orient, auc_abs=auc(np.abs(f["loadings"][u]), mk),
                            auc_directional=auc(orient * f["loadings"][u], mk),
                            spatial_rho=rho(orient * f["h_mean"][u][mask], score[mask]),
                            n_active=int(mask.sum()),
                        ))
        np.savez_compressed(out / f"{sec}_maps.npz", **arrays[sec])

    tables = [
        ("summary_overview", overview),
        ("cross_section_matching_all", rm),
        ("rank_comparison", rr),
        ("runtime_comparison", rt),
        ("deconv_pi_agreement", pirows),
        ("covariance_overlap", covrows),
        ("spatial_source", spatial),
    ]
    if membership is not None:
        tables.extend([
            ("published_panel_scores", published),
            ("all_program_panel_scores", allsc),
            ("negative_controls", controls),
        ])
    for name, rows in tables:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
