#!/usr/bin/env python3
"""Run and score the 4-regime n=50 paired MMF vs MacSGP benchmark.

Regimes (n=50 strictly paired datasets each, 200 datasets total):
  1. primary_gradient  (seeds 2026102901..2026102950, true_k=[1,2,0,1,1], signal=2.4)
  2. weak_signal       (seeds 2026103001..2026103050, true_k=[1,2,0,1,1], signal=1.2)
  3. localized_hotspot (seeds 2026120101..2026120150, true_k=[1,2,0,1,1], signal=2.4)
  4. pure_null         (seeds 2026120201..2026120250, true_k=[0,0,0,0,0], signal=0.0)

Default protocol:
  - MMF: unified threshold tau=0.09, k_max=3, elbo_keep=0.25, landmarks=48, particles=8, lengthscale=0.2
  - MacSGP: auto_k_sync, k_max=8, k_cutoff=6, n_repeats=5, holdout_ratio=0.10, alpha=0.05,
            stab_thresh=0.8, rel_gain_thresh=0.001, deconv_steps=10000, sgp_steps=3000

Subcommands:
  prepare   Generate any missing inputs (resume-safe) and verify existing inputs.
  run       Run all missing MMF + MacSGP fits in parallel across GPUs (resume-safe).
  score     Verify strict SHA-256 pairing across all datasets x 2 methods and export CSV/JSON.
  all       Run prepare -> run -> score end-to-end.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta as beta_dist
from scipy.stats import norm, t as t_dist

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORK = REPO_ROOT / "outputs" / "sim_rank_paired_4regimes"
DEFAULT_MACSGP_SCRIPT = REPO_ROOT / "utils" / "baselines" / "run_macsgp.py"

REGIMES = [
    {
        "name": "primary_gradient",
        "label": "Primary gradient",
        "seeds": list(range(2026102901, 2026102951)),
        "true_k": [1, 2, 0, 1, 1],
        "scenario": "gradient",
        "signal": 2.4,
    },
    {
        "name": "weak_signal",
        "label": "Weak signal",
        "seeds": list(range(2026103001, 2026103051)),
        "true_k": [1, 2, 0, 1, 1],
        "scenario": "gradient",
        "signal": 1.2,
    },
    {
        "name": "localized_hotspot",
        "label": "Localized hotspot",
        "seeds": list(range(2026120101, 2026120151)),
        "true_k": [1, 2, 0, 1, 1],
        "scenario": "hotspot",
        "signal": 2.4,
    },
    {
        "name": "pure_null",
        "label": "Pure null",
        "seeds": list(range(2026120201, 2026120251)),
        "true_k": [0, 0, 0, 0, 0],
        "scenario": "pure_null",
        "signal": 0.0,
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mmf_is_done(out_dir: Path) -> bool:
    st = out_dir / "experiment_status.json"
    if not st.is_file() or not (out_dir / "final.npz").is_file() or not (out_dir / "selection.json").is_file():
        return False
    try:
        return json.loads(st.read_text()).get("phase") == "finished"
    except Exception:
        return False


def macsgp_is_done(out_dir: Path) -> bool:
    mf = out_dir / "run_manifest.json"
    if not mf.is_file() or not (out_dir / "final.npz").is_file():
        return False
    try:
        d = json.loads(mf.read_text())
        return "selected_ranks" in d and "input_sha256" in d
    except Exception:
        return False


def get_input_dir(work: Path, regime: str, seed: int, existing_inputs: Optional[Path] = None) -> Path:
    if existing_inputs is not None:
        for cand in (
            existing_inputs / regime / f"input_{seed}",
            existing_inputs / f"input_{seed}",
        ):
            if (cand / "fit_input.npz").is_file():
                return cand
    return work / "inputs" / regime / f"input_{seed}"


def get_mmf_dir(work: Path, regime: str, seed: int, existing_mmf: Optional[Path] = None) -> Path:
    if existing_mmf is not None:
        for cand in (
            existing_mmf / regime / f"sim_{seed}_MMF",
            existing_mmf / f"sim_{seed}_MMF",
        ):
            if mmf_is_done(cand):
                return cand
    return work / "mmf" / regime / f"sim_{seed}_MMF"


def get_macsgp_dir(work: Path, regime: str, seed: int, existing_macsgp: Optional[Path] = None) -> Path:
    if existing_macsgp is not None:
        for cand in (
            existing_macsgp / regime / str(seed),
            existing_macsgp / str(seed),
        ):
            if macsgp_is_done(cand):
                return cand
    return work / "macsgp" / regime / str(seed)


def selected_regimes(names: Optional[List[str]], n_seeds: Optional[int]) -> List[Dict[str, Any]]:
    chosen = []
    for reg in REGIMES:
        if names and reg["name"] not in names:
            continue
        r = dict(reg)
        if n_seeds is not None:
            r["seeds"] = r["seeds"][:n_seeds]
        chosen.append(r)
    return chosen


def cmd_prepare(work: Path, regimes: List[Dict[str, Any]], existing_inputs: Optional[Path]) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from Simulation.generate import simulate as sim_generate, simulate_pure_null

    work.mkdir(parents=True, exist_ok=True)
    for reg in regimes:
        name = reg["name"]
        reused, created = 0, 0
        for seed in reg["seeds"]:
            inp_dir = get_input_dir(work, name, seed, existing_inputs)
            if (inp_dir / "fit_input.npz").is_file() and (inp_dir / "evaluation_only.npz").is_file():
                reused += 1
                continue
            inp_dir.mkdir(parents=True, exist_ok=True)
            if name == "pure_null":
                fit, truth = simulate_pure_null(seed, side=20, genes=250, depth=24000, epsilon_sd=0.15)
            else:
                fit, truth = sim_generate(
                    seed, reg["scenario"], side=20, genes=250, depth=24000, signal=reg["signal"], epsilon_sd=0.15
                )
            np.savez_compressed(inp_dir / "fit_input.npz", **fit)
            ref_cells = truth.pop("reference_cells")
            np.savez_compressed(
                inp_dir / "reference_input.npz",
                X=ref_cells.reshape(-1, 250),
                cell_type=np.repeat(np.arange(5), ref_cells.shape[1]),
                genes=np.array([f"g{j}" for j in range(250)]),
            )
            np.savez_compressed(inp_dir / "evaluation_only.npz", **truth)
            (inp_dir / "design.json").write_text(
                json.dumps(
                    dict(
                        scenario=reg["scenario"],
                        seed=seed,
                        spots=400,
                        genes=250,
                        cell_types=5,
                        programs_per_type=reg["true_k"],
                        depth=24000,
                        signal=reg["signal"],
                        epsilon_sd=0.15,
                    ),
                    indent=2,
                )
                + "\n"
            )
            created += 1
        print(f"[prepare] {name}: total={len(reg['seeds'])} (reused={reused}, created={created})", flush=True)


def parse_gpu_slots(spec: str) -> List[int]:
    """Parse GPU slot spec like '0:4,1:4' into flat GPU list."""
    slots: List[int] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            g_s, n_s = item.split(":", 1)
            g, n = int(g_s), int(n_s)
        else:
            g, n = int(item), 1
        slots.extend([g] * n)
    return slots


def query_gpu_mem_mb() -> Dict[int, float]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    res: Dict[int, float] = {}
    for line in out.strip().splitlines():
        idx_s, mem_s = [x.strip() for x in line.split(",")]
        res[int(idx_s)] = float(mem_s)
    return res


def cmd_run(
    work: Path,
    regimes: List[Dict[str, Any]],
    gpu_spec: str,
    max_vram_mb: float,
    mmf_python: Path,
    macsgp_python: Path,
    macsgp_script: Path,
    mmf_tau: float,
    mmf_k_max: int,
    macsgp_k_max: int,
    methods: List[str],
    existing_inputs: Optional[Path],
    existing_mmf: Optional[Path],
    existing_macsgp: Optional[Path],
) -> None:
    slots = parse_gpu_slots(gpu_spec)
    mem_map = query_gpu_mem_mb()
    filtered_slots = [g for g in slots if mem_map.get(g, 999999.0) < max_vram_mb]
    if not filtered_slots:
        raise RuntimeError(f"No GPUs below {max_vram_mb} MiB VRAM! Current: {mem_map}")
    counts_by_gpu: Dict[int, int] = {}
    for g in filtered_slots:
        counts_by_gpu[g] = counts_by_gpu.get(g, 0) + 1
    print(f"[run] GPU memory snapshot (MiB): {mem_map}", flush=True)
    print(f"[run] Active worker allocation per GPU: {counts_by_gpu} (total={len(filtered_slots)})", flush=True)

    mmf_jobs: List[Tuple[str, Any]] = []
    mac_jobs: List[Tuple[str, Any]] = []

    tmp_dir = work / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    log_dir = work / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    order = ["pure_null", "weak_signal", "localized_hotspot", "primary_gradient"]
    reg_by_name = {r["name"]: r for r in regimes}

    for rname in order:
        if rname not in reg_by_name:
            continue
        reg = reg_by_name[rname]
        for seed in reg["seeds"]:
            inp_file = get_input_dir(work, rname, seed, existing_inputs) / "fit_input.npz"
            assert inp_file.is_file(), f"Missing input {inp_file}; run prepare first"

            if "MMF" in methods:
                m_dir = get_mmf_dir(work, rname, seed, existing_mmf)
                if not mmf_is_done(m_dir):
                    def make_mmf(gpu: int, inp_file=inp_file, m_dir=m_dir, seed=seed):
                        env = dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES=str(gpu),
                            OMP_NUM_THREADS="1",
                            OPENBLAS_NUM_THREADS="1",
                            MKL_NUM_THREADS="1",
                            NUMEXPR_NUM_THREADS="1",
                            PYTHONDONTWRITEBYTECODE="1",
                            PYTHONPATH=str(REPO_ROOT),
                            TMPDIR=str(tmp_dir),
                        )
                        cmd = [
                            str(mmf_python), "-m", "Simulation.fit_paper",
                            "--input", str(inp_file),
                            "--output", str(m_dir),
                            "--seed", str(seed),
                            "--device", "cuda:0",
                            "--threshold", str(mmf_tau),
                            "--k-max", str(mmf_k_max),
                            "--landmarks", "48",
                            "--particles", "8",
                            "--lengthscale", "0.2",
                        ]
                        return cmd, env, str(REPO_ROOT)
                    mmf_jobs.append((f"mmf_{rname}_{seed}", make_mmf))

            if "MacSGP" in methods:
                c_dir = get_macsgp_dir(work, rname, seed, existing_macsgp)
                if not macsgp_is_done(c_dir):
                    def make_mac(gpu: int, inp_file=inp_file, c_dir=c_dir, seed=seed, conc=counts_by_gpu):
                        env = dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES=str(gpu),
                            OMP_NUM_THREADS="1",
                            OPENBLAS_NUM_THREADS="1",
                            MKL_NUM_THREADS="1",
                            NUMEXPR_NUM_THREADS="1",
                            PYTHONDONTWRITEBYTECODE="1",
                            TMPDIR=str(tmp_dir),
                        )
                        cmd = [
                            str(macsgp_python), str(macsgp_script),
                            "--input", str(inp_file),
                            "--output", str(c_dir),
                            "--mode", "auto_k_sync",
                            "--k-max", str(macsgp_k_max),
                            "--deconv-steps", "10000",
                            "--sgp-steps", "3000",
                            "--n-repeats", "5",
                            "--holdout-ratio", "0.10",
                            "--alpha", "0.05",
                            "--stab-thresh", "0.8",
                            "--rel-gain-thresh", "0.001",
                            "--exclude-policy", "forbidden_from_start",
                            "--seed", str(seed),
                            "--concurrency", str(conc[gpu]),
                            "--device", "cuda:0",
                        ]
                        return cmd, env, str(REPO_ROOT)
                    mac_jobs.append((f"macsgp_{rname}_{seed}", make_mac))

    hotspot_mmf = [j for j in mmf_jobs if "localized_hotspot" in j[0]]
    other_mmf = [j for j in mmf_jobs if "localized_hotspot" not in j[0]]
    all_jobs = hotspot_mmf + other_mmf + mac_jobs

    print(f"[run] Pending jobs: {len(all_jobs)} total (MMF={len(mmf_jobs)}, MacSGP={len(mac_jobs)})", flush=True)
    if not all_jobs:
        print("[run] Nothing to run; all fits already complete!", flush=True)
        return

    gpu_q: queue.Queue[int] = queue.Queue()
    for g in filtered_slots:
        gpu_q.put(g)

    def run_one(job):
        name, cmd_fn = job
        gpu = gpu_q.get()
        try:
            t0 = time.perf_counter()
            cmd, env, cwd = cmd_fn(gpu)
            lf = log_dir / f"{name}.log"
            with lf.open("w") as f:
                proc = subprocess.run(cmd, env=env, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
            dt = time.perf_counter() - t0
            return name, gpu, proc.returncode, dt, str(lf)
        finally:
            gpu_q.put(gpu)

    t_start = time.perf_counter()
    done = 0
    failed = []
    with ThreadPoolExecutor(max_workers=len(filtered_slots)) as ex:
        futs = [ex.submit(run_one, j) for j in all_jobs]
        for fut in as_completed(futs):
            name, gpu, rc, dt, lf = fut.result()
            done += 1
            status = "OK" if rc == 0 else f"FAIL(rc={rc})"
            if rc != 0:
                failed.append((name, rc, lf))
            if done <= 10 or done % 10 == 0 or rc != 0 or done == len(all_jobs):
                print(
                    f"[run] [{done}/{len(all_jobs)}] {name} gpu={gpu} {status} {dt:.1f}s "
                    f"(elapsed={(time.perf_counter() - t_start) / 60:.1f}m)",
                    flush=True,
                )

    if failed:
        print(f"[ERROR] {len(failed)} jobs failed! First 5: {failed[:5]}", flush=True)
        sys.exit(1)
    print(f"[run] ALL {len(all_jobs)} jobs finished cleanly in {(time.perf_counter() - t_start) / 60:.1f} min.", flush=True)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sx = np.std(x)
    sy = np.std(y)
    if sx <= 0.0 or sy <= 0.0:
        return 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    return r if np.isfinite(r) else 0.0


def wilson_ci(count: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    z = float(norm.ppf(1.0 - alpha / 2.0))
    prop = count / n
    denom = 1.0 + z * z / n
    center = (prop + z * z / (2.0 * n)) / denom
    radius = z * np.sqrt(prop * (1.0 - prop) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, float(center - radius)), min(1.0, float(center + radius))


def exact_binomial_ci(count: int, n: int, alpha: float) -> Tuple[float, float]:
    lo = 0.0 if count == 0 else float(beta_dist.ppf(alpha / 2.0, count, n - count + 1))
    hi = 1.0 if count == n else float(beta_dist.ppf(1.0 - alpha / 2.0, count + 1, n - count))
    return lo, hi


def paired_binary_ci(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, int, int]:
    n = len(a)
    d10 = int(((a == 1) & (b == 0)).sum())
    d01 = int(((a == 0) & (b == 1)).sum())
    l1, u1 = exact_binomial_ci(d10, n, 0.025)
    l0, u0 = exact_binomial_ci(d01, n, 0.025)
    return max(-1.0, l1 - u0), min(1.0, u1 - l0), d10, d01


def evaluate_fit(fit: Dict[str, np.ndarray], truth: Dict[str, np.ndarray], true_k: List[int], is_pure_null: bool) -> Dict[str, Any]:
    fw = fit["loadings"].astype(np.float64)
    fh = fit["h_mean"].astype(np.float64)
    fc = fit["program_cell_type"].astype(np.int64)
    tw = truth["loadings_true"].astype(np.float64)
    th = truth["h_true"].astype(np.float64)
    tc = truth["program_cell_type"].astype(np.int64)
    pi = fit["pi"].astype(np.float64)
    true_pi = truth["pi_true"].astype(np.float64)
    C = true_pi.shape[1]

    true_arr = np.asarray(true_k, dtype=np.int64)
    np.testing.assert_array_equal(np.bincount(tc, minlength=C), true_arr)
    count = np.bincount(fc, minlength=C)

    if is_pure_null:
        null_fp = int(count.sum() > 0)
        loading_r = np.nan
        oriented_h_r = np.nan
    else:
        null_fp = int(count[2] > 0)
        s = np.zeros(len(tc), dtype=np.float64)
        h = np.zeros(len(tc), dtype=np.float64)
        for c in np.unique(tc):
            ti = np.flatnonzero(tc == c)
            fj = np.flatnonzero(fc == c)
            if len(fj) == 0:
                continue
            cor = np.zeros((len(ti), len(fj)), dtype=np.float64)
            for ii_loc, idx_t in enumerate(ti):
                for jj_loc, idx_f in enumerate(fj):
                    cor[ii_loc, jj_loc] = safe_pearson(tw[idx_t], fw[idx_f])
            ii, jj = linear_sum_assignment(-np.abs(cor))
            for i_loc, j_loc in zip(ii, jj):
                r_w = cor[i_loc, j_loc]
                s[ti[i_loc]] = abs(r_w)
                sign_w = 1.0 if r_w >= 0 else -1.0
                h[ti[i_loc]] = sign_w * safe_pearson(th[ti[i_loc]], fh[fj[j_loc]])
        loading_r = float(s.mean())
        oriented_h_r = float(h.mean())

    prop_r = float(np.mean([safe_pearson(pi[:, c], true_pi[:, c]) for c in range(C)]))
    prop_rmse = float(np.sqrt(np.mean((pi - true_pi) ** 2)))

    return {
        "true_ranks": "/".join(map(str, true_arr)),
        "est_ranks": "/".join(map(str, count)),
        "K1": int(count[0]),
        "K2": int(count[1]),
        "K3": int(count[2]),
        "K4": int(count[3]),
        "K5": int(count[4]),
        "selected_total": int(count.sum()),
        "exact_recovery": int(np.array_equal(count, true_arr)),
        "null_fp": int(null_fp),
        "abs_rank_error": int(np.abs(count - true_arr).sum()),
        "n_extra": int(np.maximum(count - true_arr, 0).sum()),
        "n_missed": int(np.maximum(true_arr - count, 0).sum()),
        "proportion_r": prop_r,
        "proportion_rmse": prop_rmse,
        "matched_loading_corr": loading_r,
        "matched_activity_corr": oriented_h_r,
    }


def cmd_score(
    work: Path,
    regimes: List[Dict[str, Any]],
    mmf_tau: float,
    mmf_k_max: int,
    macsgp_k_max: int,
    existing_inputs: Optional[Path],
    existing_mmf: Optional[Path],
    existing_macsgp: Optional[Path],
) -> None:
    out_dir = work / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for reg in regimes:
        rname = reg["name"]
        is_null = rname == "pure_null"
        for seed in reg["seeds"]:
            inp_dir = get_input_dir(work, rname, seed, existing_inputs)
            inp_path = inp_dir / "fit_input.npz"
            truth_path = inp_dir / "evaluation_only.npz"
            assert inp_path.is_file() and truth_path.is_file(), f"Missing input/truth for {rname} {seed}"
            ihash = sha256_file(inp_path)
            thash = sha256_file(truth_path)

            m_dir = get_mmf_dir(work, rname, seed, existing_mmf)
            c_dir = get_macsgp_dir(work, rname, seed, existing_macsgp)
            assert mmf_is_done(m_dir), f"Missing MMF fit: {m_dir}"
            assert macsgp_is_done(c_dir), f"Missing MacSGP fit: {c_dir}"

            status = json.loads((m_dir / "experiment_status.json").read_text())
            select = json.loads((m_dir / "selection.json").read_text())
            mac = json.loads((c_dir / "run_manifest.json").read_text())

            assert status["input_sha256"] == ihash, f"MMF input hash mismatch for {rname} {seed}"
            assert status["seed"] == seed and not status.get("truth_or_heldout_read", False)
            assert abs(float(select["threshold"]) - mmf_tau) < 1e-9, f"MMF tau mismatch: {select['threshold']}"
            assert select["max_passes"] == mmf_k_max and abs(float(select["elbo_keep"]) - 0.25) < 1e-9

            assert mac["input_sha256"] == ihash, f"MacSGP input hash mismatch for {rname} {seed}"
            assert mac["seed"] == seed
            assert (mac["k_max"], mac["alpha"], mac["stab_thresh"], mac["rel_gain_thresh"]) == (macsgp_k_max, 0.05, 0.8, 0.001)
            assert (mac["n_repeats"], mac["holdout_ratio"], mac["deconv_steps"], mac["sgp_steps"]) == (5, 0.1, 10000, 3000)
            assert mac.get("k_cutoff", 6) == 6

            with np.load(truth_path, allow_pickle=False) as tf:
                truth = {k: tf[k] for k in tf.files}

            for method, fdir in [("MMF", m_dir), ("MacSGP", c_dir)]:
                final_npz = fdir / "final.npz"
                with np.load(final_npz, allow_pickle=False) as ff:
                    fit = {k: ff[k] for k in ff.files}
                res = evaluate_fit(fit, truth, reg["true_k"], is_null)
                est_list = [res["K1"], res["K2"], res["K3"], res["K4"], res["K5"]]
                if method == "MMF":
                    assert est_list == list(select["final_ranks"]), f"MMF rank mismatch {rname} {seed}"
                    k_max = mmf_k_max
                    tau = mmf_tau
                    runtime_sec = float(status.get("elapsed_seconds", np.nan))
                    host = status.get("host", "")
                    record_path = str(m_dir / "selection.json")
                else:
                    assert est_list == list(mac["selected_ranks"]), f"MacSGP rank mismatch {rname} {seed}"
                    k_max = macsgp_k_max
                    tau = np.nan
                    runtime_sec = float(mac["elapsed_seconds_total"])
                    host = mac.get("host", "")
                    record_path = str(c_dir / "run_manifest.json")

                rows.append(
                    dict(
                        regime=rname,
                        dataset_id=seed,
                        seed=seed,
                        method=method,
                        tau=tau,
                        k_max=k_max,
                        **res,
                        cap_reached=int(max(est_list) >= k_max),
                        runtime_sec=runtime_sec,
                        host=host,
                        input_sha256=ihash,
                        truth_sha256=thash,
                        fit_sha256=sha256_file(final_npz),
                        fit_path=str(final_npz),
                        record_path=record_path,
                    )
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_dataset_metrics.csv", index=False)

    reg_summary_rows = []
    paired_diff_rows = []
    json_out: Dict[str, Any] = {
        "protocol": {
            "n_per_regime": len(regimes[0]["seeds"]) if regimes else 0,
            "total_paired_datasets": sum(len(r["seeds"]) for r in regimes),
            "mmf": {
                "unified_tau": mmf_tau,
                "k_max": mmf_k_max,
                "elbo_keep": 0.25,
                "landmarks": 48,
                "particles": 8,
                "lengthscale": 0.2,
            },
            "macsgp": {
                "mode": "auto_k_sync",
                "k_cutoff": 6,
                "n_repeats": 5,
                "holdout_ratio": 0.10,
                "alpha": 0.05,
                "stab_thresh": 0.8,
                "rel_gain_thresh": 0.001,
                "k_max": macsgp_k_max,
                "deconv_steps": 10000,
                "sgp_steps": 3000,
            },
        },
        "regimes": {},
    }

    for reg in regimes:
        rname = reg["name"]
        n_exp = len(reg["seeds"])
        sub = df[df["regime"] == rname]
        assert len(sub) == 2 * n_exp, f"Expected {2 * n_exp} rows for {rname}, got {len(sub)}"
        is_null = rname == "pure_null"

        reg_json: Dict[str, Any] = {
            "label": reg["label"],
            "n": n_exp,
            "seeds": [reg["seeds"][0], reg["seeds"][-1]],
            "true_ranks": reg["true_k"],
            "mmf_tau": mmf_tau,
            "methods": {},
            "paired_differences": {},
        }

        for method in ["MMF", "MacSGP"]:
            msub = sub[sub["method"] == method].sort_values("seed")
            n = len(msub)
            ex_k = int(msub["exact_recovery"].sum())
            ex_lo, ex_hi = wilson_ci(ex_k, n)
            fp_k = int(msub["null_fp"].sum())
            fp_lo, fp_hi = wilson_ci(fp_k, n)
            cap_k = int(msub["cap_reached"].sum())
            cap_lo, cap_hi = wilson_ci(cap_k, n)

            l1 = msub["abs_rank_error"].to_numpy(dtype=float)
            l1_mean = float(l1.mean())
            l1_sd = float(l1.std(ddof=1)) if n > 1 else 0.0
            l1_mcse = float(l1_sd / np.sqrt(n))

            rec = dict(
                regime=rname,
                regime_label=reg["label"],
                method=method,
                n=n,
                mmf_tau=mmf_tau if method == "MMF" else np.nan,
                k_max=mmf_k_max if method == "MMF" else macsgp_k_max,
                exact_count=ex_k,
                exact_rate=ex_k / n,
                exact_ci95_lo=ex_lo,
                exact_ci95_hi=ex_hi,
                null_fp_count=fp_k,
                null_fp_rate=fp_k / n,
                null_fp_ci95_lo=fp_lo,
                null_fp_ci95_hi=fp_hi,
                abs_rank_error_mean=l1_mean,
                abs_rank_error_mcse=l1_mcse,
                abs_rank_error_sd=l1_sd,
                abs_rank_error_median=float(np.median(l1)),
                selected_total_mean=float(msub["selected_total"].mean()),
                n_extra_mean=float(msub["n_extra"].mean()),
                n_missed_mean=float(msub["n_missed"].mean()),
                cap_reached_count=cap_k,
                cap_reached_rate=cap_k / n,
                cap_reached_ci95_lo=cap_lo,
                cap_reached_ci95_hi=cap_hi,
                proportion_r_mean=float(msub["proportion_r"].mean()),
                proportion_r_sd=float(msub["proportion_r"].std(ddof=1)) if n > 1 else 0.0,
                proportion_rmse_mean=float(msub["proportion_rmse"].mean()),
                proportion_rmse_sd=float(msub["proportion_rmse"].std(ddof=1)) if n > 1 else 0.0,
                matched_loading_corr_mean=np.nan if is_null else float(msub["matched_loading_corr"].mean()),
                matched_loading_corr_sd=np.nan if is_null else (float(msub["matched_loading_corr"].std(ddof=1)) if n > 1 else 0.0),
                matched_activity_corr_mean=np.nan if is_null else float(msub["matched_activity_corr"].mean()),
                matched_activity_corr_sd=np.nan if is_null else (float(msub["matched_activity_corr"].std(ddof=1)) if n > 1 else 0.0),
                runtime_median_sec=float(msub["runtime_sec"].median()),
            )
            reg_summary_rows.append(rec)
            reg_json["methods"][method] = {
                k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()
            }

        metrics_list = [
            "exact_recovery",
            "null_fp",
            "selected_total",
            "abs_rank_error",
            "n_extra",
            "n_missed",
            "proportion_r",
            "proportion_rmse",
            "cap_reached",
        ]
        if not is_null:
            metrics_list.extend(["matched_loading_corr", "matched_activity_corr"])

        for mname in metrics_list:
            wide = sub.pivot(index="seed", columns="method", values=mname)
            a = wide["MMF"].to_numpy(dtype=float)
            b = wide["MacSGP"].to_numpy(dtype=float)
            delta = a - b
            n = len(delta)
            d_mean = float(delta.mean())
            d_sd = float(delta.std(ddof=1)) if n > 1 else 0.0
            d_mcse = float(d_sd / np.sqrt(n))

            prec: Dict[str, Any] = dict(
                regime=rname,
                metric=mname,
                n_pairs=n,
                MMF_mean=float(a.mean()),
                MacSGP_mean=float(b.mean()),
                MMF_sum=float(a.sum()),
                MacSGP_sum=float(b.sum()),
                MMF_sd=float(a.std(ddof=1)) if n > 1 else 0.0,
                MacSGP_sd=float(b.std(ddof=1)) if n > 1 else 0.0,
                paired_diff=d_mean,
                paired_mcse=d_mcse,
            )
            if mname in {"exact_recovery", "null_fp", "cap_reached"}:
                prec["MMF_lo"], prec["MMF_hi"] = wilson_ci(int(round(a.sum())), n)
                prec["MacSGP_lo"], prec["MacSGP_hi"] = wilson_ci(int(round(b.sum())), n)
                lo, hi, d10, d01 = paired_binary_ci(a.astype(int), b.astype(int))
                prec["paired_ci95_lo"] = lo
                prec["paired_ci95_hi"] = hi
                prec["discordant_10"] = d10
                prec["discordant_01"] = d01
                prec["paired_interval"] = "Conservative exact binomial discordance bounds (Bonferroni)"
            else:
                prec["MMF_lo"] = np.nan
                prec["MMF_hi"] = np.nan
                prec["MacSGP_lo"] = np.nan
                prec["MacSGP_hi"] = np.nan
                half = float(t_dist.ppf(0.975, max(n - 1, 1))) * d_mcse if n > 1 else 0.0
                prec["paired_ci95_lo"] = d_mean - half
                prec["paired_ci95_hi"] = d_mean + half
                prec["discordant_10"] = np.nan
                prec["discordant_01"] = np.nan
                prec["paired_interval"] = "Paired t interval across simulation datasets"
            paired_diff_rows.append(prec)
            reg_json["paired_differences"][mname] = {
                k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in prec.items()
            }

        json_out["regimes"][rname] = reg_json

    pd.DataFrame(reg_summary_rows).to_csv(out_dir / "regime_summary.csv", index=False)
    pd.DataFrame(paired_diff_rows).to_csv(out_dir / "paired_differences.csv", index=False)
    (out_dir / "paired_summary.json").write_text(json.dumps(json_out, indent=2) + "\n")

    print(f"[score] Wrote standardized outputs to {out_dir}", flush=True)
    for r in reg_summary_rows:
        print(
            f"  {r['regime']:18s} | {r['method']:6s} | Exact={r['exact_count']:2d}/{r['n']} "
            f"({100 * r['exact_ci95_lo']:.1f}--{100 * r['exact_ci95_hi']:.1f}%) | "
            f"NullFP={r['null_fp_count']:2d}/{r['n']} ({100 * r['null_fp_ci95_lo']:.1f}--{100 * r['null_fp_ci95_hi']:.1f}%) | "
            f"L1={r['abs_rank_error_mean']:.2f}+/-{r['abs_rank_error_mcse']:.2f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["prepare", "run", "score", "all"])
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--regimes", nargs="+", choices=[r["name"] for r in REGIMES], default=None)
    parser.add_argument("--n-seeds", type=int, default=None, help="Limit seeds per regime (default: all 50)")
    parser.add_argument("--methods", nargs="+", choices=["MMF", "MacSGP"], default=["MMF", "MacSGP"])
    parser.add_argument("--mmf-tau", type=float, default=0.09)
    parser.add_argument("--mmf-k-max", type=int, default=3)
    parser.add_argument("--macsgp-k-max", type=int, default=8)
    parser.add_argument("--mmf-python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--macsgp-python",
        type=Path,
        default=Path(os.environ.get("MACSGP_PYTHON", sys.executable)),
        help="Python executable for the MacSGP environment (or set MACSGP_PYTHON)",
    )
    parser.add_argument("--macsgp-script", type=Path, default=DEFAULT_MACSGP_SCRIPT)
    parser.add_argument("--existing-inputs", type=Path, default=None, help="Optional root directory of pre-generated inputs")
    parser.add_argument("--existing-mmf", type=Path, default=None, help="Optional root directory of pre-computed MMF fits")
    parser.add_argument("--existing-macsgp", type=Path, default=None, help="Optional root directory of pre-computed MacSGP fits")
    parser.add_argument(
        "--gpu-slots",
        type=str,
        default="0:2,1:2,2:2,3:2",
        help="GPU slot allocation, e.g. '0:4,1:4'",
    )
    parser.add_argument(
        "--max-vram-mb",
        type=float,
        default=20000.0,
        help="Skip GPUs whose current VRAM usage >= this threshold (MiB)",
    )
    args = parser.parse_args()
    regimes = selected_regimes(args.regimes, args.n_seeds)

    if args.cmd in ("prepare", "all"):
        cmd_prepare(args.work, regimes, args.existing_inputs)
    if args.cmd in ("run", "all"):
        cmd_run(
            args.work,
            regimes,
            args.gpu_slots,
            args.max_vram_mb,
            args.mmf_python,
            args.macsgp_python,
            args.macsgp_script,
            args.mmf_tau,
            args.mmf_k_max,
            args.macsgp_k_max,
            args.methods,
            args.existing_inputs,
            args.existing_mmf,
            args.existing_macsgp,
        )
    if args.cmd in ("score", "all"):
        cmd_score(
            args.work,
            regimes,
            args.mmf_tau,
            args.mmf_k_max,
            args.macsgp_k_max,
            args.existing_inputs,
            args.existing_mmf,
            args.existing_macsgp,
        )


if __name__ == "__main__":
    main()
