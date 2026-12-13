"""Sign-invariant matching and evaluation utilities for the MMF Stat revision.

Provides fair up-to-sign-flip evaluation for signed methods (MacSGP,
MMF-UnconstrainedW) alongside nonnegative methods (MMF, MMF-Identity):
  - Raw and gene-centered cosine similarity (signed or |cos|)
  - Within-cell-type or global Hungarian matching maximizing |cos| (or cos)
  - Type-2 (multi-program) combined surface relative Frobenius error
    ||H_c^T W_c - H_c_true^T W_c_true||_F / ||H_c_true^T W_c_true||_F
  - Anchor-gene top-k precision (unsigned |w| and positive/negative tails)
  - Cross-section Hungarian matching (e.g., mouse brain anterior vs posterior)
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def cosine_sim(a, b, *, centered: bool = False, abs_val: bool = False) -> float:
    """Cosine similarity (raw if centered=False, Pearson r if centered=True)."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if centered:
        x = x - x.mean()
        y = y - y.mean()
    den = float(np.linalg.norm(x) * np.linalg.norm(y))
    val = float(x @ y / den) if den > 0.0 else 0.0
    return abs(val) if abs_val else val


def pearson_r(a, b, *, abs_val: bool = False) -> float:
    """Pearson correlation (optionally |r|)."""
    return cosine_sim(a, b, centered=True, abs_val=abs_val)


def match_programs(
    w_true: np.ndarray,
    w_est: np.ndarray,
    ct_true: Optional[np.ndarray] = None,
    ct_est: Optional[np.ndarray] = None,
    *,
    signed: bool = True,
    centered: bool = True,
) -> Tuple[Dict[int, int], Dict[int, float], Dict[int, int]]:
    """Hungarian matching of true to estimated programs.

    Parameters
    ----------
    w_true : (P_true, G)
    w_est : (P_est, G)
    ct_true, ct_est : optional (P_true,), (P_est,) integer cell-type arrays.
        When both are provided, matching is restricted within each cell type.
    signed : bool
        If True, maximize |cos| (sign-invariant). If False, maximize raw/centered cos.
    centered : bool
        If True, use gene-centered cosine (Pearson r); else raw cosine.

    Returns
    -------
    pairs : dict[true_idx -> est_idx]
    scores : dict[true_idx -> matched similarity (|cos| if signed else cos)]
    signs : dict[true_idx -> +1 or -1] sign of un-abs similarity
    """
    w_true = np.asarray(w_true, dtype=np.float64)
    w_est = np.asarray(w_est, dtype=np.float64)
    if len(w_true) == 0 or len(w_est) == 0:
        return {}, {}, {}

    if ct_true is None or ct_est is None:
        groups = [(np.arange(len(w_true)), np.arange(len(w_est)))]
    else:
        ct_true_arr = np.asarray(ct_true, dtype=int)
        ct_est_arr = np.asarray(ct_est, dtype=int)
        groups = [
            (np.flatnonzero(ct_true_arr == t), np.flatnonzero(ct_est_arr == t))
            for t in sorted(set(ct_true_arr.tolist()))
        ]

    pairs: Dict[int, int] = {}
    scores: Dict[int, float] = {}
    signs: Dict[int, int] = {}
    for ti, fi in groups:
        if len(ti) == 0 or len(fi) == 0:
            continue
        raw_sim = np.array(
            [[cosine_sim(w_true[i], w_est[j], centered=centered, abs_val=False) for j in fi] for i in ti],
            dtype=np.float64,
        )
        cost_sim = np.abs(raw_sim) if signed else raw_sim
        rr, cc = linear_sum_assignment(-cost_sim)
        for r, c in zip(rr, cc):
            t_idx = int(ti[r])
            e_idx = int(fi[c])
            raw_val = float(raw_sim[r, c])
            pairs[t_idx] = e_idx
            scores[t_idx] = abs(raw_val) if signed else raw_val
            signs[t_idx] = 1 if raw_val >= 0.0 else -1
    return pairs, scores, signs


def combined_surface_error(
    h_true: np.ndarray,
    w_true: np.ndarray,
    h_est: np.ndarray,
    w_est: np.ndarray,
    ct_true: np.ndarray,
    ct_est: np.ndarray,
    cell_type: int = 1,
) -> float:
    """Relative Frobenius error on a cell type's combined log-expression surface.

    Computes ||H_c_est^T W_c_est - H_c_true^T W_c_true||_F / ||H_c_true^T W_c_true||_F
    where H_c has shape (K_c, N) and W_c has shape (K_c, G).
    Invariant to sign flips and linear/orthogonal rotations within the K_c subspace,
    and well-defined even when estimated K_c != true K_c (including K_c_est == 0).
    """
    ct_true = np.asarray(ct_true, dtype=int)
    ct_est = np.asarray(ct_est, dtype=int)
    ti = np.flatnonzero(ct_true == cell_type)
    ei = np.flatnonzero(ct_est == cell_type)

    h_true = np.asarray(h_true, dtype=np.float64)
    w_true = np.asarray(w_true, dtype=np.float64)
    h_est = np.asarray(h_est, dtype=np.float64)
    w_est = np.asarray(w_est, dtype=np.float64)

    if len(ti) == 0:
        return float("nan")
    surf_true = h_true[ti].T @ w_true[ti]  # (N, G)
    denom = float(np.linalg.norm(surf_true, ord="fro"))
    if denom == 0.0:
        return 0.0
    if len(ei) == 0:
        return 1.0
    surf_est = h_est[ei].T @ w_est[ei]  # (N, G)
    return float(np.linalg.norm(surf_est - surf_true, ord="fro") / denom)


def _ranks_from_program_types(ct: np.ndarray, n_types: int) -> List[int]:
    ct = np.asarray(ct, dtype=int)
    return [int(np.sum(ct == c)) for c in range(n_types)]


def evaluate_simulation_fit(
    truth: dict,
    fit: dict,
    method: str,
    *,
    signed: bool = True,
    centered: bool = True,
    seed: Optional[int] = None,
    type2_index: int = 1,
    null_type_index: int = 2,
) -> Tuple[dict, List[dict]]:
    """Evaluate a cell-type-attributed fit (MMF, MacSGP, ablations) against simulation truth.

    Returns (summary_row, per_program_rows).
    """
    pi_true = np.asarray(truth["pi_true"], dtype=np.float64)
    C = pi_true.shape[1]
    w_true = np.asarray(truth["loadings_true"], dtype=np.float64)
    h_true = np.asarray(truth["h_true"], dtype=np.float64)
    ct_true = np.asarray(truth["program_cell_type"], dtype=int)
    pidx_true = np.asarray(truth["program_index"], dtype=int)
    true_ranks = _ranks_from_program_types(ct_true, C)

    pi_est = np.asarray(fit["pi"], dtype=np.float64)
    w_est = np.asarray(fit["loadings"], dtype=np.float64)
    h_est = np.asarray(fit["h_mean"], dtype=np.float64)
    ct_est = np.asarray(fit["program_cell_type"], dtype=int)
    if "selected_ranks" in fit:
        est_ranks = [int(x) for x in np.asarray(fit["selected_ranks"]).ravel().tolist()]
    else:
        est_ranks = _ranks_from_program_types(ct_est, C)

    comp_corrs = [pearson_r(pi_true[:, c], pi_est[:, c], abs_val=False) for c in range(C)]
    comp_rmse = float(np.sqrt(np.mean((pi_est - pi_true) ** 2)))

    pairs, _, signs = match_programs(
        w_true, w_est, ct_true, ct_est, signed=signed, centered=centered
    )

    per_program: List[dict] = []
    for p in range(len(w_true)):
        q = pairs.get(p)
        sgn = signs.get(p, 1)
        if q is None:
            l_cos_c = 0.0
            l_cos_r = 0.0
            h_corr = 0.0
            h_corr_aligned = 0.0
        else:
            l_cos_c = cosine_sim(w_true[p], w_est[q], centered=True, abs_val=signed)
            l_cos_r = cosine_sim(w_true[p], w_est[q], centered=False, abs_val=signed)
            h_corr = pearson_r(h_true[p], h_est[q], abs_val=signed)
            h_corr_aligned = pearson_r(h_true[p], sgn * h_est[q], abs_val=False)
        per_program.append(
            {
                "seed": seed,
                "method": method,
                "true_program": p,
                "type": int(ct_true[p]) + 1,
                "within_type": int(pidx_true[p]) + 1,
                "matched_factor": q,
                "matched": q is not None,
                "sign": sgn if q is not None else 0,
                "loading_abs_cos_centered": float(l_cos_c),
                "loading_abs_cos_raw": float(l_cos_r),
                "activity_abs_r": float(h_corr),
                "activity_r_sign_aligned": float(h_corr_aligned),
            }
        )

    type2_err = combined_surface_error(
        h_true, w_true, h_est, w_est, ct_true, ct_est, cell_type=type2_index
    )

    summary = {
        "seed": seed,
        "method": method,
        "signed_eval": bool(signed),
        "true_ranks": true_ranks,
        "selected_ranks": est_ranks,
        "exact_rank_match": bool(est_ranks == true_ranks),
        "rank_l1_error": int(sum(abs(a - b) for a, b in zip(est_ranks, true_ranks))),
        "null_type_fp": bool(est_ranks[null_type_index] > 0)
        if 0 <= null_type_index < C
        else False,
        "null_type_rank": int(est_ranks[null_type_index])
        if 0 <= null_type_index < C
        else 0,
        "composition_correlation": float(np.mean(comp_corrs)),
        "composition_RMSE": comp_rmse,
        "loading_abs_cos_centered": float(
            np.mean([r["loading_abs_cos_centered"] for r in per_program])
        ),
        "loading_abs_cos_raw": float(
            np.mean([r["loading_abs_cos_raw"] for r in per_program])
        ),
        "activity_abs_r": float(np.mean([r["activity_abs_r"] for r in per_program])),
        "activity_r_sign_aligned": float(
            np.mean([r["activity_r_sign_aligned"] for r in per_program])
        ),
        "matched_programs": int(len(pairs)),
        "total_true_programs": int(len(w_true)),
        "total_est_programs": int(len(w_est)),
        "type2_combined_surface_error": float(type2_err),
    }
    return summary, per_program


def anchor_gene_precision(
    loading: np.ndarray,
    genes: Sequence[str],
    anchor_genes: Iterable[str],
    *,
    top_k: int = 8,
    signed: bool = True,
) -> dict:
    """Compute top-k anchor-gene precision for a 1D loading vector.

    Reports:
      - ``precision``: fraction of top-k genes (by |w| if signed else w) in anchor_genes
      - ``hits``: count of anchor genes in top-k
      - ``top_genes``: list of top-k gene names
      - ``positive_tail_precision`` / ``negative_tail_precision``: precision of
        the top-k most positive and top-k most negative genes separately.
    """
    w = np.asarray(loading, dtype=np.float64).ravel()
    genes_list = [str(g) for g in genes]
    if len(w) != len(genes_list):
        raise ValueError(f"len(loading)={len(w)} != len(genes)={len(genes_list)}")
    anchors = set(str(g) for g in anchor_genes)
    k = min(int(top_k), len(w))
    if k == 0:
        return {
            "precision": 0.0,
            "hits": 0,
            "top_k": 0,
            "top_genes": [],
            "positive_tail_precision": 0.0,
            "negative_tail_precision": 0.0,
        }

    score = np.abs(w) if signed else w
    top_idx = np.argsort(-score)[:k]
    top_genes = [genes_list[i] for i in top_idx]
    hits = sum(1 for g in top_genes if g in anchors)

    pos_idx = np.argsort(-w)[:k]
    neg_idx = np.argsort(w)[:k]
    pos_hits = sum(1 for i in pos_idx if genes_list[i] in anchors)
    neg_hits = sum(1 for i in neg_idx if genes_list[i] in anchors)

    return {
        "precision": float(hits / k),
        "hits": int(hits),
        "top_k": int(k),
        "top_genes": top_genes,
        "positive_tail_precision": float(pos_hits / k),
        "negative_tail_precision": float(neg_hits / k),
    }


def cross_section_hungarian_match(
    loadings_a: np.ndarray,
    ct_a: np.ndarray,
    loadings_b: np.ndarray,
    ct_b: np.ndarray,
    *,
    centered: bool = False,
    signed: bool = True,
    cell_types: Optional[Sequence[str]] = None,
) -> dict:
    """Match programs between two tissue sections within each cell type via Hungarian assignment."""
    la = np.asarray(loadings_a, dtype=np.float64)
    lb = np.asarray(loadings_b, dtype=np.float64)
    cta = np.asarray(ct_a, dtype=int)
    ctb = np.asarray(ct_b, dtype=int)

    pairs, scores, signs = match_programs(
        la, lb, cta, ctb, signed=signed, centered=centered
    )

    matches = []
    for ia, ib in sorted(pairs.items()):
        c = int(cta[ia])
        raw_c = cosine_sim(la[ia], lb[ib], centered=centered, abs_val=False)
        matches.append(
            {
                "idx_a": int(ia),
                "idx_b": int(ib),
                "cell_type_idx": c,
                "cell_type": str(cell_types[c]) if cell_types is not None else str(c),
                "score": float(scores[ia]),
                "raw_cosine": float(raw_c),
                "sign": int(signs[ia]),
            }
        )

    score_vals = [m["score"] for m in matches]
    return {
        "n_a": int(len(la)),
        "n_b": int(len(lb)),
        "n_matched": int(len(matches)),
        "mean_score": float(np.mean(score_vals)) if score_vals else 0.0,
        "median_score": float(np.median(score_vals)) if score_vals else 0.0,
        "frac_ge_05": float(np.mean([s >= 0.5 for s in score_vals]))
        if score_vals
        else 0.0,
        "frac_ge_07": float(np.mean([s >= 0.7 for s in score_vals]))
        if score_vals
        else 0.0,
        "matches": matches,
    }
