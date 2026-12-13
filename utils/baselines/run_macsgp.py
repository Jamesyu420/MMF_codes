#!/usr/bin/env python3
"""Reproducible CLI adapter for running MacSGP on MMF-format .npz inputs.

Builds matched AnnData objects directly from the MMF .npz arrays without
running MacSGP.utils.preprocess(), so gene sets, cell-type ordering, and
reference expression profiles (eta0) match MMF bit-for-bit.

Supports MacSGP's published Supplementary Note 13 / Algorithm 1 synchronized
greedy K-selection rule round-by-round (one-sided t-test p < alpha,
cross-replicate loading stability >= stab_thresh, and relative gain
mean_dLL[c, k] >= rel_gain_thresh * mean_dLL[c, 1] for k >= 2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd
import torch

DEFAULT_MACSGP_REPO = os.environ.get("MACSGP_REPO", "").strip()


def _import_macsgp(macsgp_repo: Optional[str] = None) -> dict:
    """Lazily import MacSGP after CLI parsing so --help works in any environment."""
    repo = (macsgp_repo if macsgp_repo is not None else os.environ.get("MACSGP_REPO", "")).strip()
    if repo:
        repo_path = str(Path(repo).expanduser().resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
    try:
        import MacSGP
        from MacSGP.k_selection import (
            _build_rep_model,
            _keep_decision,
            _mean_pairwise_abscos,
            _round_outputs,
            select_K_by_heldout_likelihood,
        )
        from MacSGP.model import Model, Model_deconv
    except ImportError as exc:
        raise ImportError(
            "Could not import MacSGP (or its dependencies such as torch_geometric). "
            "Run with the Python interpreter from your MacSGP environment and either "
            "install MacSGP or set MACSGP_REPO=/path/to/MacSGP (or pass --macsgp-repo)."
        ) from exc
    resolved_repo = repo or str(Path(MacSGP.__file__).resolve().parent)
    return {
        "MacSGP": MacSGP,
        "Model": Model,
        "Model_deconv": Model_deconv,
        "_build_rep_model": _build_rep_model,
        "_keep_decision": _keep_decision,
        "_mean_pairwise_abscos": _mean_pairwise_abscos,
        "_round_outputs": _round_outputs,
        "select_K_by_heldout_likelihood": select_K_by_heldout_likelihood,
        "macsgp_repo": resolved_repo,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


def _decode_str_array(arr: np.ndarray) -> List[str]:
    out = []
    for x in np.asarray(arr).ravel().tolist():
        if isinstance(x, bytes):
            out.append(x.decode("utf-8"))
        else:
            out.append(str(x))
    return out


def _parse_fixed_kc(spec: str, n_types: int) -> List[int]:
    parts = [p.strip() for p in spec.split(",") if p.strip() != ""]
    vals = [int(p) for p in parts]
    if len(vals) == 1:
        return vals * n_types
    if len(vals) != n_types:
        raise ValueError(
            f"--fixed-kc has {len(vals)} entries, expected 1 or {n_types}"
        )
    return vals


def _resolve_excluded_indices(
    exclude_spec: Optional[str], cell_types: Sequence[str]
) -> List[int]:
    if not exclude_spec:
        return []
    name_to_idx = {name: i for i, name in enumerate(cell_types)}
    excluded = []
    for raw in exclude_spec.split(","):
        token = raw.strip()
        if not token:
            continue
        if token in name_to_idx:
            excluded.append(name_to_idx[token])
        elif token.isdigit() and int(token) < len(cell_types):
            excluded.append(int(token))
        else:
            raise ValueError(
                f"--exclude-types entry {token!r} not found in cell_types={list(cell_types)}"
            )
    return sorted(set(excluded))


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def build_matched_adatas(
    npz_path: Path, k_cutoff: int = 6, macsgp_repo: Optional[str] = None
):
    import anndata as ad

    mods = _import_macsgp(macsgp_repo)
    MacSGP = mods["MacSGP"]
    data = np.load(npz_path, allow_pickle=True)
    Y = np.asarray(data["Y"], dtype=np.float32)
    eta0 = np.asarray(data["eta0"], dtype=np.float32)
    coords = np.asarray(data["coords"], dtype=np.float32)
    N, G = Y.shape
    C, G_ref = eta0.shape
    if G != G_ref:
        raise ValueError(f"Gene count mismatch: Y has {G}, eta0 has {G_ref}")

    if "library_size" in data.files:
        library_size = np.asarray(data["library_size"], dtype=np.float32).reshape(-1)
    else:
        library_size = Y.sum(axis=1).astype(np.float32)

    if "genes" in data.files:
        genes = _decode_str_array(data["genes"])
    else:
        genes = [f"G{g}" for g in range(G)]

    if "cell_types" in data.files:
        cell_types = _decode_str_array(data["cell_types"])
    else:
        cell_types = [f"Type_{c}" for c in range(C)]

    if len(genes) != G:
        raise ValueError(f"len(genes)={len(genes)} != G={G}")
    if len(cell_types) != C:
        raise ValueError(f"len(cell_types)={len(cell_types)} != C={C}")

    X_lognorm = np.log1p(1e4 * Y / np.maximum(library_size[:, None], 1.0)).astype(
        np.float32
    )
    adata_st = ad.AnnData(X=X_lognorm)
    adata_st.obs_names = pd.Index([f"spot_{i}" for i in range(N)])
    adata_st.var_names = pd.Index(genes)
    adata_st.obsm["count"] = Y.astype(np.float32)
    adata_st.obs["library_size"] = library_size.astype(np.float32)
    adata_st.obsm["spatial"] = coords.astype(np.float32)

    MacSGP.utils.Cal_Spatial_Net(
        adata_st, mode="KNN", k_cutoff=k_cutoff, verbose=False
    )

    adata_basis = ad.AnnData(X=eta0.astype(np.float32))
    adata_basis.obs = pd.DataFrame(index=pd.Index(cell_types, name="celltype"))
    adata_basis.var = pd.DataFrame(index=pd.Index(genes, name="gene"))

    return adata_st, adata_basis, eta0, genes, cell_types


def select_K_synchronized_published(
    adata_st,
    adata_basis,
    *,
    K_max: int = 3,
    holdout_ratio: float = 0.10,
    n_repeats: int = 5,
    seeds: Optional[Sequence[int]] = None,
    impute: str = "row_mean",
    training_steps_per_K: int = 3000,
    alpha: float = 0.05,
    stab_thresh: float = 0.8,
    rel_gain_thresh: float = 0.001,
    excluded_indices: Optional[Sequence[int]] = None,
    exclude_policy: str = "forbidden_from_start",
    gene_patch: bool = False,
    patch_size: int = 800,
    use_amp: bool = False,
    verbose: bool = False,
    macsgp_repo: Optional[str] = None,
) -> dict:
    """Round-by-round synchronized greedy K-selection implementing MacSGP's
    published Supplementary Note 13 / Algorithm 1 rule:
      - Round r=0 (k=1): keep iff one-sided t-test p < alpha (mean_dLL > 0)
        AND cross-replicate loading stability >= stab_thresh (allows K_c = 0).
      - Round r>=1 (k>=2): additionally require
        mean_dLL[c, k] >= rel_gain_thresh * mean_dLL[c, 1].
      - Stopped cell types are frozen immediately via model.freeze_from(c, r)
        before round r+1 so active-set dynamics match Algorithm 1 exactly.
    """
    mods = _import_macsgp(macsgp_repo)
    _build_rep_model = mods["_build_rep_model"]
    _keep_decision = mods["_keep_decision"]
    _mean_pairwise_abscos = mods["_mean_pairwise_abscos"]
    _round_outputs = mods["_round_outputs"]
    if exclude_policy not in {"forbidden_from_start", "zeroed_post_search"}:
        raise ValueError(f"Unsupported exclude_policy: {exclude_policy}")

    celltypes = list(adata_basis.obs.index)
    C = len(celltypes)
    excluded_set: Set[int] = set(int(i) for i in (excluded_indices or []))

    if seeds is None:
        seeds = [1000 + i for i in range(n_repeats)]
    else:
        seeds = [int(s) for s in seeds]
        if len(seeds) != n_repeats:
            raise ValueError("len(seeds) must equal n_repeats.")

    cfg = dict(
        K_max=int(K_max),
        holdout_ratio=float(holdout_ratio),
        impute=impute,
        model_kwargs={"training_steps": int(training_steps_per_K)},
        fix_gamma_k=True,
        gene_patch=bool(gene_patch),
        patch_size=int(patch_size),
        use_amp=bool(use_amp),
    )

    reps = [
        _build_rep_model(i, int(seeds[i]), adata_st, adata_basis, cfg, None)
        for i in range(n_repeats)
    ]

    active = [True] * C
    K_c = [0] * C
    stop_reason_by_idx: Dict[int, str] = {}
    if exclude_policy == "forbidden_from_start":
        for c in excluded_set:
            active[c] = False
            stop_reason_by_idx[c] = "excluded_forbidden_from_start"
            for model, _, _ in reps:
                model.freeze_from(c, 0)

    dLL_round0: Dict[int, float] = {}
    curve_rows: List[dict] = []
    ps = patch_size if gene_patch else None

    for r in range(int(K_max)):
        if not any(active):
            break
        router = []
        for model, tmt, temt in reps:
            model.train_round(
                r,
                active,
                entry_mask=tmt,
                fix_gamma_k=True,
                gene_patch=gene_patch,
                patch_size=patch_size,
                use_amp=use_amp,
            )
            router.append(_round_outputs(model, temt, active, r, patch_size=ps))

        stopped = []
        for c in range(C):
            if not active[c]:
                continue
            vals = [router[rep]["totals"].get(c, np.nan) for rep in range(n_repeats)]
            keep_sig, st = _keep_decision(
                vals, alpha=alpha, min_effect=0.0, method="ttest"
            )
            vecs = [
                router[rep]["loading"][c]
                for rep in range(n_repeats)
                if c in router[rep]["loading"]
            ]
            stab = _mean_pairwise_abscos(vecs)
            keep_stable = bool(stab >= stab_thresh)

            mean_dll = float(st["mean"])
            if r == 0:
                dLL_round0[c] = mean_dll
                rel_gain_ratio = 1.0 if mean_dll > 0 else 0.0
                keep_rel_gain = True
            else:
                base_dll = dLL_round0.get(c, 0.0)
                if rel_gain_thresh <= 0.0:
                    rel_gain_ratio = (mean_dll / base_dll) if base_dll > 0 else np.nan
                    keep_rel_gain = True
                elif base_dll > 0.0:
                    rel_gain_ratio = float(mean_dll / base_dll)
                    keep_rel_gain = bool(mean_dll >= rel_gain_thresh * base_dll)
                else:
                    rel_gain_ratio = 0.0
                    keep_rel_gain = False

            keep = bool(keep_sig and keep_stable and keep_rel_gain)
            fail_reasons = []
            if not keep_sig:
                fail_reasons.append("failed_sig")
            if not keep_stable:
                fail_reasons.append("failed_stability")
            if not keep_rel_gain:
                fail_reasons.append("failed_rel_gain")
            row_reason = "kept" if keep else "+".join(fail_reasons)

            curve_rows.append(
                {
                    "round": int(r),
                    "k": int(r + 1),
                    "celltype_idx": int(c),
                    "celltype": celltypes[c],
                    "mean_dLL": mean_dll,
                    "se_dLL": float(st["se"]),
                    "p_value": float(st["p"]),
                    "stability": float(stab),
                    "rel_gain_ratio": None if np.isnan(rel_gain_ratio) else float(rel_gain_ratio),
                    "keep_sig": bool(keep_sig),
                    "keep_stable": bool(keep_stable),
                    "keep_rel_gain": bool(keep_rel_gain),
                    "keep": bool(keep),
                    "decision": row_reason,
                    "n_repeats": int(st["n"]),
                }
            )
            if verbose:
                print(
                    f"  [sync r={r} k={r+1}] {celltypes[c]}: dLL={mean_dll:.2f}±{st['se']:.2f} "
                    f"p={st['p']:.3g} stab={stab:.3f} rel={rel_gain_ratio:.4f} -> {row_reason}",
                    flush=True,
                )

            if keep:
                K_c[c] = r + 1
                if r + 1 >= int(K_max):
                    active[c] = False
                    stop_reason_by_idx[c] = "hit_k_max"
            else:
                K_c[c] = r
                stopped.append(c)
                active[c] = False
                stop_reason_by_idx[c] = row_reason

        if stopped:
            for model, _, _ in reps:
                for c in stopped:
                    model.freeze_from(c, r)

    if exclude_policy == "zeroed_post_search":
        for c in excluded_set:
            K_c[c] = 0
            stop_reason_by_idx[c] = "excluded_zeroed_post_search"

    # Free replicate models cleanly
    del reps
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    hit_k_max_by_type = {
        celltypes[c]: bool(K_c[c] >= int(K_max) and int(K_max) > 0)
        for c in range(C)
    }
    stop_reason_by_type = {
        celltypes[c]: stop_reason_by_idx.get(c, "stopped")
        for c in range(C)
    }
    return {
        "recommended_K_per_celltype": {celltypes[c]: int(K_c[c]) for c in range(C)},
        "selected_ranks": [int(k) for k in K_c],
        "curve": curve_rows,
        "stop_reason_by_type": stop_reason_by_type,
        "hit_k_max_by_type": hit_k_max_by_type,
        "n_hit_k_max": int(sum(hit_k_max_by_type.values())),
        "hit_k_max_types": [ct for ct, hit in hit_k_max_by_type.items() if hit],
        "seeds": list(seeds),
        "K_max": int(K_max),
        "alpha": float(alpha),
        "stab_thresh": float(stab_thresh),
        "rel_gain_thresh": float(rel_gain_thresh),
        "exclude_policy": exclude_policy,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run MacSGP on an MMF-format .npz input and export final.npz + run_manifest.json."
    )
    parser.add_argument("--input", required=True, help="Path to MMF .npz input file")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--mode",
        choices=["fixed_k", "auto_k_sync", "auto_k_heldout"],
        default="auto_k_sync",
        help="Rank selection mode",
    )
    parser.add_argument("--k-max", type=int, default=8, help="Maximum K per cell type (default: 8)")
    parser.add_argument(
        "--fixed-kc",
        type=str,
        default=None,
        help="Comma-separated per-cell-type ranks (or single int), required for --mode fixed_k",
    )
    parser.add_argument(
        "--deconv-steps", type=int, default=10000, help="Stage-1 deconvolution steps"
    )
    parser.add_argument(
        "--sgp-steps", type=int, default=3000, help="SGP training steps per K"
    )
    parser.add_argument(
        "--n-repeats", type=int, default=5, help="Number of holdout repeats for auto-K"
    )
    parser.add_argument(
        "--holdout-ratio", type=float, default=0.10, help="Entry holdout ratio for auto-K"
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="One-sided t-test significance threshold"
    )
    parser.add_argument(
        "--stab-thresh",
        type=float,
        default=0.8,
        help="Cross-replicate loading stability threshold (MacSGP paper default: 0.8)",
    )
    parser.add_argument(
        "--rel-gain-thresh",
        type=float,
        default=0.001,
        help="Relative dLL gain threshold for k>=2 vs k=1 (MacSGP paper default: 0.001; <=0 disables)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0", help="Torch device (e.g. cuda:0, cpu)"
    )
    parser.add_argument(
        "--exclude-types",
        type=str,
        default=None,
        help="Comma-separated cell type names or indices forced to K=0",
    )
    parser.add_argument(
        "--exclude-policy",
        choices=["forbidden_from_start", "zeroed_post_search"],
        default="forbidden_from_start",
        help="How excluded types (e.g. UnknownLowQ) are handled during auto-K selection",
    )
    parser.add_argument("--seed", type=int, default=1234, help="Random seed")
    parser.add_argument("--k-cutoff", type=int, default=6, help="Spatial KNN k_cutoff")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent workers sharing this GPU (logged in run_manifest.json)",
    )
    parser.add_argument(
        "--gene-patch",
        action="store_true",
        help="Enable gene patching for large gene/spot datasets",
    )
    parser.add_argument("--patch-size", type=int, default=800, help="Gene patch size")
    parser.add_argument(
        "--macsgp-repo",
        type=str,
        default=DEFAULT_MACSGP_REPO,
        help="Optional path to a local MacSGP checkout (defaults to MACSGP_REPO env var if set).",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print MacSGP training/selection logs"
    )
    args = parser.parse_args(argv)

    mods = _import_macsgp(args.macsgp_repo)
    Model = mods["Model"]
    Model_deconv = mods["Model_deconv"]
    select_K_by_heldout_likelihood = mods["select_K_by_heldout_likelihood"]
    resolved_macsgp_repo = mods["macsgp_repo"]

    input_path = Path(args.input).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    input_sha256 = _sha256_file(input_path)

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested {args.device} but CUDA is not available")
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    adata_st, adata_basis, eta0, genes, cell_types = build_matched_adatas(
        input_path, k_cutoff=args.k_cutoff, macsgp_repo=args.macsgp_repo
    )
    ref_sha256 = _sha256_array(eta0)
    N, G = adata_st.shape
    C = adata_basis.shape[0]
    excluded_idx = _resolve_excluded_indices(args.exclude_types, cell_types)

    # ---- Stage 1: Deconvolution ----
    _sync_cuda(device)
    t0 = time.perf_counter()
    deconv = Model_deconv(
        adata_st,
        adata_basis,
        training_steps=args.deconv_steps,
        seed=args.seed,
    )
    deconv.train(
        report_loss=args.verbose,
        gene_patch=args.gene_patch,
        patch_size=args.patch_size,
    )
    adata_st = deconv.eval()
    _sync_cuda(device)
    elapsed_deconv = time.perf_counter() - t0

    pi = np.asarray(adata_st.obsm["proportion"].to_numpy(), dtype=np.float64)
    alpha_deconv = np.asarray(adata_st.obs["alpha"].to_numpy(), dtype=np.float64)
    gamma_deconv = np.asarray(adata_st.var["gamma"].to_numpy(), dtype=np.float64)

    # ---- Stage 2: K-selection ----
    _sync_cuda(device)
    t1 = time.perf_counter()
    kselect_summary = {}
    kselect_seeds = [int(args.seed + i) for i in range(args.n_repeats)]
    stop_reason_by_type = {ct: "fixed_k" for ct in cell_types}
    hit_k_max_by_type = {ct: False for ct in cell_types}

    if args.mode == "fixed_k":
        if args.fixed_kc is None:
            raise ValueError("--fixed-kc is required when --mode fixed_k")
        selected_ranks = _parse_fixed_kc(args.fixed_kc, C)
        for idx_ex in excluded_idx:
            selected_ranks[idx_ex] = 0
            stop_reason_by_type[cell_types[idx_ex]] = f"excluded_{args.exclude_policy}"
        kselect_summary = {"mode": "fixed_k", "raw_ranks": list(selected_ranks)}
    elif args.mode == "auto_k_sync":
        kres = select_K_synchronized_published(
            adata_st,
            adata_basis,
            K_max=args.k_max,
            holdout_ratio=args.holdout_ratio,
            n_repeats=args.n_repeats,
            seeds=kselect_seeds,
            training_steps_per_K=args.sgp_steps,
            alpha=args.alpha,
            stab_thresh=args.stab_thresh,
            rel_gain_thresh=args.rel_gain_thresh,
            excluded_indices=excluded_idx,
            exclude_policy=args.exclude_policy,
            gene_patch=args.gene_patch,
            patch_size=args.patch_size,
            verbose=args.verbose,
            macsgp_repo=args.macsgp_repo,
        )
        selected_ranks = list(kres["selected_ranks"])
        stop_reason_by_type = kres["stop_reason_by_type"]
        hit_k_max_by_type = kres["hit_k_max_by_type"]
        kselect_summary = {
            "mode": "auto_k_sync",
            "rule": "MacSGP SuppNote13/Alg1 (one-sided t-test + stability + rel_gain for k>=2)",
            "alpha": float(args.alpha),
            "stab_thresh": float(args.stab_thresh),
            "rel_gain_thresh": float(args.rel_gain_thresh),
            "raw_ranks": list(selected_ranks),
            "seeds": list(kselect_seeds),
            "n_hit_k_max": int(kres["n_hit_k_max"]),
            "hit_k_max_types": list(kres["hit_k_max_types"]),
            "curve": kres["curve"],
        }
    elif args.mode == "auto_k_heldout":
        kres = select_K_by_heldout_likelihood(
            adata_st,
            adata_basis,
            model_kwargs={"device": str(device)},
            K_max=args.k_max,
            holdout_ratio=args.holdout_ratio,
            n_repeats=args.n_repeats,
            seeds=kselect_seeds,
            training_steps_per_K=args.sgp_steps,
            train_kwargs={"gene_patch": args.gene_patch, "patch_size": args.patch_size},
            verbose=args.verbose,
        )
        raw_rec = kres["recommended_K_per_celltype_primary"]
        selected_ranks = [int(raw_rec[c]) for c in cell_types]
        for idx_ex in excluded_idx:
            selected_ranks[idx_ex] = 0
        stop_reason_by_type = {ct: "auto_k_heldout_1se" for ct in cell_types}
        hit_k_max_by_type = {cell_types[c]: bool(selected_ranks[c] >= args.k_max) for c in range(C)}
        kselect_summary = {
            "mode": "auto_k_heldout",
            "raw_ranks": list(selected_ranks),
            "seeds": list(kselect_seeds),
            "recommended_K_global": int(kres.get("recommended_K_global", -1)),
        }
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    _sync_cuda(device)
    elapsed_kselect = time.perf_counter() - t1

    # ---- Stage 3: Final full-data SGP fit at selected_ranks ----
    _sync_cuda(device)
    t2 = time.perf_counter()
    max_k = max(selected_ranks) if selected_ranks else 0
    if max_k == 0:
        loadings = np.zeros((0, G), dtype=np.float64)
        h_mean = np.zeros((0, N), dtype=np.float64)
        program_cell_type = np.zeros((0,), dtype=np.int64)
        program_index = np.zeros((0,), dtype=np.int64)
    else:
        sgp = Model(
            adata_st,
            adata_basis,
            n_SGPs=max_k,
            training_steps=args.sgp_steps,
            seed=args.seed,
            device=str(device),
        )
        sgp.train_greedy(
            fixed_Kc=selected_ranks,
            report_loss=args.verbose,
            gene_patch=args.gene_patch,
            patch_size=args.patch_size,
        )
        sgp.eval(sort_sgps=False)
        factor_np = sgp.factor.detach().cpu().numpy()   # [C, N, max_k]
        loading_np = sgp.loading.detach().cpu().numpy() # [C, max_k, G]

        loadings_list = []
        h_list = []
        pct_list = []
        pidx_list = []
        for c in range(C):
            for k in range(selected_ranks[c]):
                loadings_list.append(loading_np[c, k, :].astype(np.float64))
                h_list.append(factor_np[c, :, k].astype(np.float64))
                pct_list.append(c)
                pidx_list.append(k)
        loadings = np.stack(loadings_list, axis=0)
        h_mean = np.stack(h_list, axis=0)
        program_cell_type = np.asarray(pct_list, dtype=np.int64)
        program_index = np.asarray(pidx_list, dtype=np.int64)

    _sync_cuda(device)
    elapsed_sgp = time.perf_counter() - t2
    elapsed_total = elapsed_deconv + elapsed_kselect + elapsed_sgp

    peak_alloc_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    peak_reserved_mb = (
        float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    final_npz = out_dir / "final.npz"
    np.savez_compressed(
        final_npz,
        pi=pi,
        loadings=loadings,
        h_mean=h_mean,
        program_cell_type=program_cell_type,
        program_index=program_index,
        selected_ranks=np.asarray(selected_ranks, dtype=np.int64),
        eta0=eta0.astype(np.float64),
        genes=np.asarray(genes),
        cell_types=np.asarray(cell_types),
        alpha=alpha_deconv,
        gamma=gamma_deconv,
    )

    manifest = {
        "method": "MacSGP",
        "macsgp_repo": resolved_macsgp_repo,
        "input_path": str(input_path),
        "input_sha256": input_sha256,
        "ref_sha256": ref_sha256,
        "output_npz": str(final_npz),
        "mode": args.mode,
        "k_max": int(args.k_max),
        "fixed_kc": args.fixed_kc,
        "alpha": float(args.alpha),
        "stab_thresh": float(args.stab_thresh),
        "rel_gain_thresh": float(args.rel_gain_thresh),
        "selected_ranks": [int(k) for k in selected_ranks],
        "selected_ranks_by_type": {
            cell_types[c]: int(selected_ranks[c]) for c in range(C)
        },
        "stop_reason_by_type": stop_reason_by_type,
        "hit_k_max": hit_k_max_by_type,
        "n_hit_k_max": int(sum(hit_k_max_by_type.values())),
        "exclude_types": [cell_types[i] for i in excluded_idx],
        "unknown_lowq_policy": args.exclude_policy if excluded_idx else "none",
        "deconv_steps": int(args.deconv_steps),
        "sgp_steps": int(args.sgp_steps),
        "n_repeats": int(args.n_repeats),
        "holdout_ratio": float(args.holdout_ratio),
        "k_cutoff": int(args.k_cutoff),
        "gene_patch": bool(args.gene_patch),
        "patch_size": int(args.patch_size),
        "seed": int(args.seed),
        "seeds": kselect_seeds if args.mode != "fixed_k" else [int(args.seed)],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "concurrency": int(args.concurrency),
        "host": socket.gethostname(),
        "n_spots": int(N),
        "n_genes": int(G),
        "n_cell_types": int(C),
        "n_programs": int(len(program_cell_type)),
        "elapsed_seconds_deconv": float(elapsed_deconv),
        "elapsed_seconds_kselect": float(elapsed_kselect),
        "elapsed_seconds_sgp": float(elapsed_sgp),
        "elapsed_seconds_total": float(elapsed_total),
        "peak_gpu_memory_mb": peak_alloc_mb,
        "peak_gpu_reserved_mb": peak_reserved_mb,
        "kselect_summary": kselect_summary,
    }
    manifest_path = out_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"[run_macsgp] done mode={args.mode} k_max={args.k_max} stab={args.stab_thresh} "
        f"rel_gain={args.rel_gain_thresh} ranks={selected_ranks} hit_k_max={manifest['n_hit_k_max']} "
        f"total={elapsed_total:.2f}s (deconv={elapsed_deconv:.2f}s, "
        f"ksel={elapsed_kselect:.2f}s, sgp={elapsed_sgp:.2f}s) "
        f"peak_vram={peak_alloc_mb:.1f}MB -> {final_npz}"
    )


if __name__ == "__main__":
    main()
