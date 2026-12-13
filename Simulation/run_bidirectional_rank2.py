#!/usr/bin/env python3
"""GPU verification experiment: MMF adaptive rank selection & K1=2 on balanced
opposing-sign gene programs (v = v_+ - v_-, four positive + four negative genes).

Tests the exact rank-2 nonnegative decomposition:
    h * (v_+ - v_-)^T = (||v_+||_1 * h) * (v_+ / ||v_+||_1)^T
                      + (-||v_-||_1 * h) * (v_- / ||v_-||_1)^T

Using 20 paired `balanced` seeds (2026120401..2026120420) from
`loading_truth/generate_inputs.py` (N=100, G=80, C=2, K_true=[1, 0] signed),
this script runs four paired arms per seed:
  1. `fixed_k1_simplex` : MMF-Simplex forced to K=[1, 0] (shows 1/sqrt(2) ceiling)
  2. `fixed_k1_signed`  : MMF-SignedL2 with K=[1, 0] (rank-1 signed reference)
  3. `fixed_k2_simplex` : MMF-Simplex with K=[2, 0] (rank-2 nonnegative split)
  4. `adaptive_simplex` : Standard unmodified MMF adaptive backfitting
                          (`MMF.fit.fit`, k_max=3, tau=0.065)

Usage (on GPU server from ~/MMF_codes):
    python3 Simulation/run_bidirectional_rank2.py --output outputs/bidirectional_rank2 --gpus 0,1,2,3,4,5,6,7
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import poisson

SEEDS = tuple(range(2026120401, 2026120421))
ALL_ARMS = ("fixed_k1_simplex", "fixed_k1_signed", "fixed_k2_simplex", "adaptive_simplex")


def generate_balanced_case(dest: Path, seed: int) -> Path:
    """Reproduce the exact `balanced` opposing-sign dataset from loading_truth."""
    case = dest / "inputs" / str(seed)
    case.mkdir(parents=True, exist_ok=True)
    if (case / "fit_input.npz").is_file() and (case / "evaluation_only.npz").is_file():
        return case

    axis = np.linspace(0.0, 1.0, 10)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    coords = np.column_stack((xx.ravel(), yy.ravel()))
    n, g = 100, 80

    rng = np.random.default_rng(seed)
    eta = rng.lognormal(0.0, 0.35, (2, g))
    eta[0, :4] = 0.0
    eta[1, 4:8] = 0.0
    eta /= eta.sum(axis=1, keepdims=True)

    pi_a = 0.2 + 0.6 * coords[:, 0]
    pi = np.column_stack((pi_a, 1.0 - pi_a))
    genes = rng.choice(np.arange(8, g), size=8, replace=False)
    h = 3.4 * (2.0 * coords[:, 1] - 1.0)

    alpha = rng.normal(0.0, 0.04, n)
    gamma = rng.normal(0.0, 0.04, g)
    epsilon = rng.normal(0.0, 0.10, (n, g))
    unif = rng.uniform(size=(n, g))

    # Balanced opposing-sign loading: 4 positive, 4 negative
    w = np.zeros(g, dtype=np.float64)
    w[genes] = 1.0 / np.sqrt(8.0)
    w[genes[4:]] *= -1.0

    rate = (
        8000.0
        * np.exp(alpha[:, None] + gamma + epsilon)
        * (pi[:, :1] * eta[0] * np.exp(np.outer(h, w)) + pi[:, 1:] * eta[1])
    )
    y = poisson.ppf(unif, rate).astype(np.int32)
    assert np.all(y.sum(axis=1) > 0)

    gene_names = np.array([f"gene_{j:03d}" for j in range(g)])
    ct_names = np.array(["Type1", "Type2"])

    np.savez_compressed(
        case / "fit_input.npz",
        Y=y,
        eta0=eta,
        pi=np.full((n, 2), 0.5),
        coords=coords,
        library_size=y.sum(axis=1),
        genes=gene_names,
        cell_types=ct_names,
    )
    np.savez_compressed(
        case / "evaluation_only.npz",
        H=h,
        W=w,
        pi=pi,
        genes=genes,
        pos_genes=genes[:4],
        neg_genes=genes[4:],
    )
    return case


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def evaluate_fit(
    eval_npz: Path,
    h_mean: np.ndarray,
    loadings: np.ndarray,
    prog_ct: np.ndarray,
    pi_hat: np.ndarray,
) -> dict:
    """Score surface reconstruction, pos/neg module recovery, and activity anti-correlation."""
    with np.load(eval_npz) as t:
        h_true = t["H"].astype(np.float64)
        w_true = t["W"].astype(np.float64)
        pi_true = t["pi"].astype(np.float64)

    w_pos = np.maximum(w_true, 0.0)
    w_neg = np.maximum(-w_true, 0.0)
    effect_true = np.outer(h_true, w_true)

    idx_ct0 = [i for i, c in enumerate(prog_ct) if int(c) == 0]
    k0 = len(idx_ct0)
    k1 = int(sum(int(c) == 1 for c in prog_ct))

    if k0 == 0:
        hw_hat = np.zeros_like(effect_true)
    else:
        hw_hat = sum(
            np.outer(h_mean[i].astype(np.float64), loadings[i].astype(np.float64))
            for i in idx_ct0
        )

    surface_rel_err = float(
        np.linalg.norm(hw_hat - effect_true) / np.linalg.norm(effect_true)
    )
    surface_corr = float(
        np.corrcoef(hw_hat.ravel(), effect_true.ravel())[0, 1]
        if k0 > 0 and np.std(hw_hat) > 0
        else 0.0
    )
    pi_rmse = float(np.sqrt(np.mean((pi_true - pi_hat) ** 2)))

    # Match recovered Type-1 programs to v_+ and v_- (one-to-one when k0 >= 2)
    single_signed_cos = float("nan")
    pos_cos = float("nan")
    neg_cos = float("nan")
    h_pos_corr = float("nan")
    h_neg_corr = float("nan")
    h_pair_corr = float("nan")

    if k0 == 1:
        i0 = idx_ct0[0]
        single_signed_cos = abs(cosine_sim(loadings[i0], w_true))
        c_pos = abs(cosine_sim(loadings[i0], w_pos))
        c_neg = abs(cosine_sim(loadings[i0], w_neg))
        if c_pos >= c_neg:
            pos_cos = c_pos
            h_pos_corr = float(np.sign(cosine_sim(loadings[i0], w_pos)) * np.corrcoef(h_true, h_mean[i0])[0, 1])
        else:
            neg_cos = c_neg
            h_neg_corr = float(np.sign(cosine_sim(loadings[i0], w_neg)) * np.corrcoef(-h_true, h_mean[i0])[0, 1])
    elif k0 >= 2:
        best_sum = -1.0
        best_pair = (idx_ct0[0], idx_ct0[1])
        for ip in idx_ct0:
            for ineg in idx_ct0:
                if ip == ineg:
                    continue
                s = cosine_sim(loadings[ip], w_pos) + cosine_sim(loadings[ineg], w_neg)
                if s > best_sum:
                    best_sum = s
                    best_pair = (ip, ineg)
        ip, ineg = best_pair
        pos_cos = cosine_sim(loadings[ip], w_pos)
        neg_cos = cosine_sim(loadings[ineg], w_neg)
        h_pos_corr = float(np.corrcoef(h_true, h_mean[ip])[0, 1])
        h_neg_corr = float(np.corrcoef(-h_true, h_mean[ineg])[0, 1])
        h_pair_corr = float(np.corrcoef(h_mean[ip], h_mean[ineg])[0, 1])

    return dict(
        k_type1=k0,
        k_type2=k1,
        surface_rel_error=surface_rel_err,
        surface_corr=surface_corr,
        single_signed_cos=single_signed_cos,
        pos_loading_cos=pos_cos,
        neg_loading_cos=neg_cos,
        h_pos_corr=h_pos_corr,
        h_neg_corr=h_neg_corr,
        h_pair_corr=h_pair_corr,
        pi_rmse=pi_rmse,
    )


def run_adaptive_arm(case: Path, out_dir: Path, seed: int, device: str, tau: float) -> dict:
    from MMF.fit import fit as mmf_fit

    out_dir.mkdir(parents=True, exist_ok=True)
    final_npz = out_dir / "final.npz"
    if final_npz.is_file():
        elapsed = 0.0
    else:
        t0 = time.perf_counter()
        mmf_fit(
            case / "fit_input.npz",
            out_dir,
            device=device,
            seed=seed,
            particles=8,
            lengthscale=0.2,
            landmarks=48,
            dtype="float32",
            epsilon_variance=0.1,
            epsilon_floor=1e-8,
            threshold=tau,
            k_max=3,
            k0_cycles=3000,
            forward_cycles=150,
            backfit_cycles=500,
        )
        elapsed = time.perf_counter() - t0

    with np.load(final_npz) as f:
        h_mean = f["h_mean"]
        loadings = f["loadings"]
        prog_ct = f["program_cell_type"]
        pi_hat = f["pi"]

    res = evaluate_fit(case / "evaluation_only.npz", h_mean, loadings, prog_ct, pi_hat)
    res["elapsed_sec"] = round(elapsed, 2)
    return res


def run_fixed_arm(
    case: Path,
    out_dir: Path,
    seed: int,
    device: str,
    k_target: int,
    w_constraint: str,
) -> dict:
    import torch
    from MMF.backfit import PyroBackfitMMF, add_program
    from MMF.mmf import FitConfig
    from MMF.real import Callbacks

    out_dir.mkdir(parents=True, exist_ok=True)
    final_npz = out_dir / "final.npz"
    if final_npz.is_file():
        elapsed = 0.0
    else:
        with np.load(case / "fit_input.npz", allow_pickle=False) as z:
            data = {k: z[k] for k in ["Y", "eta0", "pi", "library_size", "coords"]}
            genes, types = z["genes"], z["cell_types"]
        n = len(data["Y"])

        config = FitConfig(
            kernel="nystrom",
            lengthscale=0.2,
            n_landmarks=48,
            dtype="float32",
            device=device,
            batch_size=n,
            chunk_size=n,
            num_particles=8,
            lr=0.02,
            seed=seed,
            w_constraint=w_constraint,
        )

        t0 = time.perf_counter()
        model = PyroBackfitMMF(
            **data,
            programs_per_type=[0] * len(types),
            config=config,
            epsilon_variance_mode="shared",
            epsilon_variance=0.1,
            epsilon_variance_floor=1e-8,
        )
        callbacks = Callbacks(particles=8, genes=genes, types=types)
        callbacks.fit(model, "k0", out_dir / "k0", cycles=3000)

        idx = torch.arange(n, device=model.device)
        for k in range(k_target):
            model = add_program(model, 0, idx, seed + 100003 + k * 7919)
            callbacks.fit(
                model, f"cond_k{k+1}", out_dir / f"cond_k{k+1}", cycles=150, conditional_program=(0, k)
            )
            if k < k_target - 1:
                # Deflate residual before initializing the next program
                callbacks.fit(model, f"mid_k{k+1}", out_dir / f"mid_k{k+1}", cycles=500)
        callbacks.fit(model, f"joint_k{k_target}", out_dir / f"joint_k{k_target}", cycles=4000)
        elapsed = time.perf_counter() - t0

        callbacks.export(model, out_dir / "final")

    with np.load(final_npz) as f:
        h_mean = f["h_mean"]
        loadings = f["loadings"]
        prog_ct = f["program_cell_type"]
        pi_hat = f["pi"]

    res = evaluate_fit(case / "evaluation_only.npz", h_mean, loadings, prog_ct, pi_hat)
    res["elapsed_sec"] = round(elapsed, 2)
    return res


def run_single_seed(args, seed: int) -> None:
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(args.repo.resolve()))
    case = generate_balanced_case(args.output, seed)
    seed_rows = []
    for arm in args.arms:
        out_dir = args.output / arm / str(seed)
        if arm == "adaptive_simplex":
            r = run_adaptive_arm(case, out_dir, seed, args.device, args.tau)
        elif arm == "fixed_k2_simplex":
            r = run_fixed_arm(case, out_dir, seed, args.device, k_target=2, w_constraint="simplex")
        elif arm == "fixed_k1_simplex":
            r = run_fixed_arm(case, out_dir, seed, args.device, k_target=1, w_constraint="simplex")
        elif arm == "fixed_k1_signed":
            r = run_fixed_arm(case, out_dir, seed, args.device, k_target=1, w_constraint="unconstrained_l2")
        else:
            raise ValueError(arm)
        r.update(seed=seed, arm=arm)
        seed_rows.append(r)
        print(f"[{arm} seed={seed}] k=({r['k_type1']},{r['k_type2']}) surf_err={r['surface_rel_error']:.4f} "
              f"pos_cos={r['pos_loading_cos']:.4f} neg_cos={r['neg_loading_cos']:.4f} "
              f"h_pair={r['h_pair_corr']:.4f} pi_rmse={r['pi_rmse']:.4f} ({r['elapsed_sec']}s)", flush=True)
    seed_json = args.output / f"seed_{seed}.json"
    seed_json.write_text(json.dumps(seed_rows, indent=2) + "\n")


def summarize_rows(rows: list[dict]) -> list[dict]:
    metrics = [
        "k_type1",
        "k_type2",
        "surface_rel_error",
        "surface_corr",
        "single_signed_cos",
        "pos_loading_cos",
        "neg_loading_cos",
        "h_pos_corr",
        "h_neg_corr",
        "h_pair_corr",
        "pi_rmse",
    ]
    summary = []
    for arm in ALL_ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        rec = {
            "arm": arm,
            "n": len(sub),
            "frac_k2_0": sum(r["k_type1"] == 2 and r["k_type2"] == 0 for r in sub) / len(sub),
        }
        for m in metrics:
            vals = np.array([r[m] for r in sub], dtype=float)
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                rec[f"{m}_mean"] = float("nan")
                rec[f"{m}_mcse"] = float("nan")
                rec[f"{m}_median"] = float("nan")
            else:
                rec[f"{m}_mean"] = float(vals.mean())
                rec[f"{m}_mcse"] = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
                rec[f"{m}_median"] = float(np.median(vals))
        summary.append(rec)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "bidirectional_rank2")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU ids for parallel seeds")
    parser.add_argument("--seed", type=int, default=None, help="Run a single seed (worker mode)")
    parser.add_argument("--tau", type=float, default=0.065)
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    if args.seed is not None:
        run_single_seed(args, args.seed)
        return

    pending_seeds = [
        s for s in SEEDS
        if not (
            (args.output / f"seed_{s}.json").is_file()
            and all((args.output / arm / str(s) / "final.npz").is_file() for arm in args.arms)
        )
    ]
    print(f"Total seeds: {len(SEEDS)}, complete: {len(SEEDS) - len(pending_seeds)}, pending: {len(pending_seeds)}", flush=True)

    if pending_seeds:
        if args.gpus:
            gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]

            def launch_seed(idx_seed):
                idx, seed = idx_seed
                gpu = gpu_list[idx % len(gpu_list)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--repo", str(args.repo.resolve()),
                    "--output", str(args.output.resolve()),
                    "--device", "cuda:0",
                    "--seed", str(seed),
                    "--tau", str(args.tau),
                    "--arms", *args.arms,
                ]
                log_path = args.output / f"seed_{seed}.log"
                with log_path.open("w") as lf:
                    proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
                if proc.returncode != 0:
                    raise RuntimeError(f"Seed {seed} failed on GPU {gpu}; see {log_path}")
                print(f"[DONE] seed={seed} on GPU {gpu}", flush=True)

            with ThreadPoolExecutor(max_workers=len(gpu_list)) as pool:
                list(pool.map(launch_seed, enumerate(pending_seeds)))
        else:
            for seed in pending_seeds:
                run_single_seed(args, seed)

    rows = []
    for seed in SEEDS:
        rows.extend(json.loads((args.output / f"seed_{seed}.json").read_text()))

    per_fit_csv = args.output / "per_fit_bidirectional_k2.csv"
    with per_fit_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = summarize_rows(rows)
    summary_csv = args.output / "summary_bidirectional_k2.csv"
    with summary_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("\n=== SUMMARY ===")
    for s in summary:
        print(
            f"{s['arm']:18s} | frac_K=(2,0): {s['frac_k2_0']:.2f} | "
            f"surf_err: {s['surface_rel_error_mean']:.4f}±{s['surface_rel_error_mcse']:.4f} (med {s['surface_rel_error_median']:.4f}) | "
            f"pos_cos: {s['pos_loading_cos_mean']:.4f} | neg_cos: {s['neg_loading_cos_mean']:.4f} | "
            f"h_pair: {s['h_pair_corr_mean']:.4f} | pi_rmse: {s['pi_rmse_mean']:.4f}±{s['pi_rmse_mcse']:.4f}"
        )


if __name__ == "__main__":
    main()
