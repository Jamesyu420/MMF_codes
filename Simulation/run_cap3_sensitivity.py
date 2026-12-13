#!/usr/bin/env python3
"""Common-ceiling (K_max = 3) sensitivity check on the first 12 primary-gradient datasets.

Reproduces the Main Section 3.2 cap-3 sensitivity comparison between MMF (tau=0.09, K_max=3)
and MacSGP (auto_k_sync, K_max=3, stab_thresh=0.8, rel_gain_thresh=0.001, alpha=0.05) on
paired primary-gradient seeds 2026102901..2026102912.

Subcommands:
  prepare   Generate any missing primary-gradient inputs.
  run       Run missing MMF and/or MacSGP (K_max=3) fits.
  score     Compute per-seed and paired summary tables (paired_summary.csv, seed_results.csv).
  all       Run prepare -> run -> score end-to-end.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta, norm, t as student_t

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORK = REPO_ROOT / "outputs" / "cap3_sensitivity"
DEFAULT_MACSGP_SCRIPT = REPO_ROOT / "utils" / "baselines" / "run_macsgp.py"
TRUE_K = np.array([1, 2, 0, 1, 1], dtype=np.int64)
DEFAULT_SEEDS = list(range(2026102901, 2026102913))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(fit: Dict[str, np.ndarray], truth: Dict[str, np.ndarray]) -> Dict[str, object]:
    fw, fh, fc = (fit[k].astype(float) for k in ("loadings", "h_mean", "program_cell_type"))
    tw, th, tc = (truth[k].astype(float) for k in ("loadings_true", "h_true", "program_cell_type"))
    pi = fit["pi"].astype(float)
    true_pi = truth["pi_true"].astype(float)
    C = true_pi.shape[1]
    np.testing.assert_array_equal(np.bincount(tc.astype(int), minlength=C), TRUE_K)
    count = np.bincount(fc.astype(int), minlength=C)
    s = np.zeros(len(tc))
    h = np.zeros(len(tc))
    for c in np.unique(tc):
        ti = np.flatnonzero(tc == c)
        fj = np.flatnonzero(fc == c)
        if not len(fj):
            continue
        cor = np.corrcoef(tw[ti], fw[fj])[: len(ti), len(ti) :]
        assert np.all(np.isfinite(cor))
        ii, jj = linear_sum_assignment(-np.abs(cor))
        for i, j in zip(ii, jj):
            s[ti[i]] = abs(cor[i, j])
            h[ti[i]] = np.sign(cor[i, j]) * np.corrcoef(th[ti[i]], fh[fj[j]])[0, 1]
    return dict(
        ranks="/".join(map(str, count)),
        exact=int(np.array_equal(count, TRUE_K)),
        null_type_fp=int(count[2] > 0),
        selected_total=int(count.sum()),
        rank_l1=int(np.abs(count - TRUE_K).sum()),
        n_extra=int(np.maximum(count - TRUE_K, 0).sum()),
        n_missed=int(np.maximum(TRUE_K - count, 0).sum()),
        composition_r=float(np.mean([np.corrcoef(pi[:, c], true_pi[:, c])[0, 1] for c in range(C)])),
        composition_rmse=float(np.mean((pi - true_pi) ** 2) ** 0.5),
        loading_r=float(s.mean()),
        oriented_h_r=float(h.mean()),
        cap_reached=int(int(count.max()) >= 3),
    )


def wilson(count: int, n: int, alpha: float = 0.05):
    z = norm.ppf(1.0 - alpha / 2.0)
    prop = count / n
    center = (prop + z * z / (2.0 * n)) / (1.0 + z * z / n)
    radius = z * np.sqrt(prop * (1.0 - prop) / n + z * z / (4.0 * n * n)) / (1.0 + z * z / n)
    return max(0.0, float(center - radius)), min(1.0, float(center + radius))


def exact_binomial(count: int, n: int, alpha: float):
    lo = 0.0 if count == 0 else float(beta.ppf(alpha / 2.0, count, n - count + 1))
    hi = 1.0 if count == n else float(beta.ppf(1.0 - alpha / 2.0, count + 1, n - count))
    return lo, hi


def paired_binary(a: np.ndarray, b: np.ndarray):
    n = len(a)
    d10 = int(((a == 1) & (b == 0)).sum())
    d01 = int(((a == 0) & (b == 1)).sum())
    l1, u1 = exact_binomial(d10, n, 0.025)
    l0, u0 = exact_binomial(d01, n, 0.025)
    return max(-1.0, l1 - u0), min(1.0, u1 - l0), d10, d01


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    values = [
        "exact", "null_type_fp", "selected_total", "rank_l1", "n_extra", "n_missed",
        "composition_r", "composition_rmse", "loading_r", "oriented_h_r", "cap_reached",
    ]
    stats = []
    for name in values:
        wide = df.pivot(index="seed", columns="method", values=name)
        delta = wide["MMF"] - wide["MacSGP"]
        mcse = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        rec = dict(
            metric=name,
            n_pairs=len(wide),
            MMF_mean=float(wide["MMF"].mean()),
            MacSGP_mean=float(wide["MacSGP"].mean()),
            MMF_sum=float(wide["MMF"].sum()),
            MacSGP_sum=float(wide["MacSGP"].sum()),
            MMF_sd=float(wide["MMF"].std(ddof=1)),
            MacSGP_sd=float(wide["MacSGP"].std(ddof=1)),
            paired_diff=float(delta.mean()),
            paired_mcse=mcse,
        )
        if name in {"exact", "null_type_fp", "cap_reached"}:
            rec["MMF_lo"], rec["MMF_hi"] = wilson(int(wide["MMF"].sum()), len(wide))
            rec["MacSGP_lo"], rec["MacSGP_hi"] = wilson(int(wide["MacSGP"].sum()), len(wide))
            rec["paired_ci95_lo"], rec["paired_ci95_hi"], rec["discordant_10"], rec["discordant_01"] = paired_binary(
                wide["MMF"].to_numpy(), wide["MacSGP"].to_numpy()
            )
            rec["paired_interval"] = "Conservative exact binomial discordance bounds (Bonferroni)"
        else:
            half = float(student_t.ppf(0.975, len(delta) - 1) * mcse)
            rec["paired_ci95_lo"] = float(delta.mean()) - half
            rec["paired_ci95_hi"] = float(delta.mean()) + half
            rec["paired_interval"] = "Paired t interval across simulation datasets"
        stats.append(rec)
    return pd.DataFrame(stats)


def resolve_input_dir(work: Path, seed: int, inputs_dir: Optional[Path]) -> Path:
    if inputs_dir is not None:
        cand = inputs_dir / f"input_{seed}"
        if (cand / "fit_input.npz").is_file():
            return cand
    return work / "inputs" / f"input_{seed}"


def resolve_mmf_dir(work: Path, seed: int, mmf_dir: Optional[Path]) -> Path:
    if mmf_dir is not None:
        cand = mmf_dir / f"sim_{seed}_MMF"
        if (cand / "final.npz").is_file():
            return cand
    return work / "mmf" / f"sim_{seed}_MMF"


def cmd_prepare(work: Path, seeds: List[int], inputs_dir: Optional[Path]) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from Simulation.generate import simulate

    for seed in seeds:
        dest = resolve_input_dir(work, seed, inputs_dir)
        if (dest / "fit_input.npz").is_file() and (dest / "evaluation_only.npz").is_file():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        fit, truth = simulate(seed, "gradient", side=20, genes=250, depth=24000, signal=2.4, epsilon_sd=0.15)
        np.savez_compressed(dest / "fit_input.npz", **fit)
        ref_cells = truth.pop("reference_cells")
        np.savez_compressed(
            dest / "reference_input.npz",
            X=ref_cells.reshape(-1, 250),
            cell_type=np.repeat(np.arange(5), ref_cells.shape[1]),
            genes=np.array([f"g{j}" for j in range(250)]),
        )
        np.savez_compressed(dest / "evaluation_only.npz", **truth)
    print(f"[prepare] Ready {len(seeds)} primary-gradient inputs.", flush=True)


def cmd_run(
    work: Path,
    seeds: List[int],
    inputs_dir: Optional[Path],
    mmf_dir: Optional[Path],
    mmf_python: Path,
    macsgp_python: Path,
    macsgp_script: Path,
    mmf_tau: float,
    gpus: List[int],
    workers_per_gpu: int,
    methods: List[str],
) -> None:
    tmp_dir = work / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    slots = [g for g in gpus for _ in range(workers_per_gpu)]

    def run_queue(gpu: int, q_seeds: List[int]) -> None:
        base_env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=str(REPO_ROOT),
            TMPDIR=str(tmp_dir),
        )
        for seed in q_seeds:
            inp = resolve_input_dir(work, seed, inputs_dir) / "fit_input.npz"
            assert inp.is_file(), f"Missing input {inp}; run prepare first"

            if "MMF" in methods:
                m_out = resolve_mmf_dir(work, seed, mmf_dir)
                if not ((m_out / "final.npz").is_file() and (m_out / "selection.json").is_file()):
                    m_out.mkdir(parents=True, exist_ok=True)
                    cmd = [
                        str(mmf_python), "-m", "Simulation.fit_paper",
                        "--input", str(inp), "--output", str(m_out),
                        "--seed", str(seed), "--device", "cuda:0",
                        "--threshold", str(mmf_tau), "--k-max", "3",
                        "--landmarks", "48", "--particles", "8", "--lengthscale", "0.2",
                    ]
                    with (m_out / "fit.log").open("a") as log:
                        res = subprocess.run(cmd, env=base_env, cwd=str(REPO_ROOT), stdout=log, stderr=subprocess.STDOUT)
                    print(f"[MMF] {seed} GPU {gpu} exit={res.returncode}", flush=True)
                    if res.returncode:
                        raise RuntimeError(f"MMF failed for {seed}; see {m_out}/fit.log")

            if "MacSGP" in methods:
                c_out = work / "macsgp_cap3" / str(seed)
                if not ((c_out / "run_manifest.json").is_file() and (c_out / "final.npz").is_file()):
                    c_out.mkdir(parents=True, exist_ok=True)
                    cmd = [
                        str(macsgp_python), str(macsgp_script),
                        "--input", str(inp), "--output", str(c_out), "--mode", "auto_k_sync",
                        "--k-max", "3", "--deconv-steps", "10000", "--sgp-steps", "3000",
                        "--n-repeats", "5", "--holdout-ratio", "0.10", "--alpha", "0.05",
                        "--stab-thresh", "0.8", "--rel-gain-thresh", "0.001",
                        "--exclude-policy", "forbidden_from_start", "--seed", str(seed),
                        "--concurrency", str(workers_per_gpu), "--device", "cuda:0",
                    ]
                    with (c_out / "fit.log").open("a") as log:
                        res = subprocess.run(cmd, env=base_env, cwd=str(REPO_ROOT), stdout=log, stderr=subprocess.STDOUT)
                    print(f"[MacSGP cap3] {seed} GPU {gpu} exit={res.returncode}", flush=True)
                    if res.returncode:
                        raise RuntimeError(f"MacSGP failed for {seed}; see {c_out}/fit.log")

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        jobs = [pool.submit(run_queue, gpu, seeds[i :: len(slots)]) for i, gpu in enumerate(slots)]
        for job in jobs:
            job.result()


def cmd_score(
    work: Path,
    seeds: List[int],
    inputs_dir: Optional[Path],
    mmf_dir: Optional[Path],
    mmf_tau: float,
) -> None:
    out_dir = work / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        idir = resolve_input_dir(work, seed, inputs_dir)
        ihash = sha256_file(idir / "fit_input.npz")
        thash = sha256_file(idir / "evaluation_only.npz")
        with np.load(idir / "evaluation_only.npz", allow_pickle=False) as tf:
            truth = {k: tf[k] for k in tf.files}

        m_dir = resolve_mmf_dir(work, seed, mmf_dir)
        c_dir = work / "macsgp_cap3" / str(seed)
        for method, fdir, tau_val in [("MMF", m_dir, mmf_tau), ("MacSGP", c_dir, np.nan)]:
            fp = fdir / "final.npz"
            assert fp.is_file(), f"Missing {method} fit: {fp}"
            with np.load(fp, allow_pickle=False) as ff:
                fit = {k: ff[k] for k in ff.files}
            rec = dict(
                method=method,
                seed=seed,
                **metrics(fit, truth),
                k_max=3,
                tau=tau_val,
                input_sha256=ihash,
                truth_sha256=thash,
                fit_sha256=sha256_file(fp),
            )
            rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "seed_results.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out_dir / "paired_summary.csv", index=False)
    print(f"[score] Wrote {out_dir / 'seed_results.csv'} and {out_dir / 'paired_summary.csv'}", flush=True)
    print(summary[["metric", "n_pairs", "MMF_mean", "MacSGP_mean", "MMF_sum", "MacSGP_sum"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["prepare", "run", "score", "all"])
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--inputs-dir", type=Path, default=None, help="Optional existing primary50 inputs directory")
    parser.add_argument("--mmf-dir", type=Path, default=None, help="Optional existing MMF tau=0.09 fits directory")
    parser.add_argument("--n-seeds", type=int, default=12, help="Number of primary-gradient seeds (default: 12)")
    parser.add_argument("--mmf-tau", type=float, default=0.09)
    parser.add_argument("--methods", nargs="+", choices=["MMF", "MacSGP"], default=["MMF", "MacSGP"])
    parser.add_argument("--mmf-python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--macsgp-python",
        type=Path,
        default=Path(os.environ.get("MACSGP_PYTHON", sys.executable)),
    )
    parser.add_argument("--macsgp-script", type=Path, default=DEFAULT_MACSGP_SCRIPT)
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs")
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    args = parser.parse_args()

    seeds = list(range(2026102901, 2026102901 + args.n_seeds))
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    if args.cmd in ("prepare", "all"):
        cmd_prepare(args.work, seeds, args.inputs_dir)
    if args.cmd in ("run", "all"):
        cmd_run(
            args.work,
            seeds,
            args.inputs_dir,
            args.mmf_dir,
            args.mmf_python,
            args.macsgp_python,
            args.macsgp_script,
            args.mmf_tau,
            gpus,
            args.workers_per_gpu,
            args.methods,
        )
    if args.cmd in ("score", "all"):
        cmd_score(args.work, seeds, args.inputs_dir, args.mmf_dir, args.mmf_tau)


if __name__ == "__main__":
    main()
