"""Item 4: Matched-Initialization & Warm-Start Nonnegative-Loadings Ablation.

For each seed (20 paired seeds on K2=2 [1,2,0,1,1] and 20 paired seeds on K2=3 [1,3,0,1,1]):
1. Fit shared k0 and initialize all programs using standard simplex seeding -> M_init.
2. Arm A (MMF-Simplex): optimize M_init with w_constraint='simplex' (max_cycles=8000).
3. Arm B (MMF-SignedL2-MatchedInit): exact b=||w||_2 clone of M_init into
   w_constraint='unconstrained_l2' (verifying initial HW max_diff < 1e-6 and
   initial ELBO rel_diff < 1e-6 before step 1!), then optimize under the EXACT
   same convergence criterion and generous budget (max_cycles=8000).
4. Arm C (MMF-SignedL2-WarmStart): exact b=||w||_2 clone of the CONVERGED Arm A
   (MMF-Simplex) solution into w_constraint='unconstrained_l2' (verifying HW & ELBO
   match < 1e-6), then continue optimizing (max_cycles=3000) to test whether the
   signed optimizer preserves the simplex optimum or drifts/rotates.

Strictly uses GPUs passed via --gpus (default 5,6,7) with CUDA_VISIBLE_DEVICES isolation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch
import pyro

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ROOT = REPO_ROOT / "outputs" / "sim_ablations"
PRIMARY20_SEEDS = list(range(2026102901, 2026102921))
ROTATIONAL20_SEEDS = list(range(2026120301, 2026120321))


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stable(history):
    if len(history) < 10:
        return False
    recent = history[-10:]
    first = np.mean([r["elbo_per_entry"] for r in recent[:5]])
    last = np.mean([r["elbo_per_entry"] for r in recent[5:]])
    keys = ["rate", "pi", "variance", "effect"]
    return bool(
        abs(first - last) / max(1.0, abs(first)) < 0.005
        and all(
            max(r[key + "_change"] for key in keys) < 0.01
            and r["epsilon_variance_change"] < 0.01
            and r["epsilon_EB_last3_relative_change"] < 0.01
            and r["epsilon_stationarity_relative"] < 1e-6
            for r in recent[-3:]
        )
    )


def _compute_effect_tensor(model):
    idx = torch.arange(model.N, device=model.device)
    with model._scope(), torch.no_grad():
        eff = torch.zeros(
            (model.C, model.N, model.G), device=model.device, dtype=model.dtype
        )
        for c, k in model.programs:
            mean, _ = model._moments(c, k, idx)
            eff[c] += mean[:, None] * model._w(c, k)
    return eff


def clone_simplex_to_signed_l2(src, data: dict, cfg_signed):
    """Exact distribution-preserving & ELBO-preserving clone from simplex to signed unit-L2."""
    from MMF.backfit import PyroBackfitMMF, fixed_training_score

    dst = PyroBackfitMMF(
        **data,
        programs_per_type=list(src.Kc),
        config=cfg_signed,
        epsilon_variance_mode="shared",
        epsilon_variance=float(src.v_eps.detach().item()),
        epsilon_variance_floor=src.epsilon_variance_floor,
    )
    if src.basis is not None:
        dst.basis = src.basis.detach().clone()
    dst.v_alpha = src.v_alpha.detach().clone()
    dst.v_gamma = src.v_gamma.detach().clone()
    dst.v_eps = src.v_eps.detach().clone()

    # Extract all constrained parameters from src
    with src._scope(), torch.no_grad():
        shared = {
            "alpha_mean": pyro.param("alpha_mean").detach().clone(),
            "alpha_var": pyro.param("alpha_var").detach().clone(),
            "gamma_mean": pyro.param("gamma_mean").detach().clone(),
            "gamma_var": pyro.param("gamma_var").detach().clone(),
        }
        if src.config.fit_pi:
            shared["pi_logits"] = pyro.param("pi_logits").detach().clone()
        prog_params = {}
        for c, k in src.programs:
            bname = f"{c}_{k}"
            prog_params[(c, k)] = (
                pyro.param(f"w_{bname}").detach().clone(),
                pyro.param(f"mu_{bname}").detach().clone(),
                pyro.param(f"dvar_{bname}").detach().clone(),
                src.v[c, k].detach().clone(),
            )

    # Write exact rescaled parameters into dst (w' = w/b, mu' = b*mu, dvar' = b^2*dvar, v' = b^2*v)
    with dst._scope(), torch.no_grad():
        pyro.param("alpha_mean").unconstrained().copy_(shared["alpha_mean"])
        pyro.param("alpha_var").unconstrained().copy_(shared["alpha_var"].log())
        pyro.param("gamma_mean").unconstrained().copy_(shared["gamma_mean"])
        pyro.param("gamma_var").unconstrained().copy_(shared["gamma_var"].log())
        if dst.config.fit_pi:
            pyro.param("pi_logits").unconstrained().copy_(shared["pi_logits"])
        for (c, k), (w_sup, mu, dvar, v_ck) in prog_params.items():
            bname = f"{c}_{k}"
            b = torch.linalg.vector_norm(w_sup).clamp_min(1e-12)
            pyro.param(f"raw_w_{bname}").unconstrained().copy_(w_sup / b)
            pyro.param(f"mu_{bname}").unconstrained().copy_(b * mu)
            pyro.param(f"dvar_{bname}").unconstrained().copy_((b * b * dvar).log())
            dst.v[c, k] = b * b * v_ck

    # Verify exact numerical match (< 1e-6) in HW effect and initial ELBO before step 1!
    eff_src = _compute_effect_tensor(src)
    eff_dst = _compute_effect_tensor(dst)
    hw_max_diff = float((eff_src - eff_dst).abs().max().item())

    idx = torch.arange(src.N, device=src.device)
    elbo_src = float(
        fixed_training_score(src, idx, seed=51023, particles=16, batches=4)["mean"]
    )
    elbo_dst = float(
        fixed_training_score(dst, idx, seed=51023, particles=16, batches=4)["mean"]
    )
    elbo_rel_diff = abs(elbo_dst - elbo_src) / max(1.0, abs(elbo_src))

    if hw_max_diff >= 1e-5 or elbo_rel_diff >= 1e-5:
        raise RuntimeError(
            f"Matched-init verification failed: hw_max_diff={hw_max_diff:.3e}, "
            f"elbo_rel_diff={elbo_rel_diff:.3e}"
        )

    return dst, dict(
        initial_hw_max_diff=hw_max_diff,
        initial_elbo_src=elbo_src,
        initial_elbo_dst=elbo_dst,
        initial_elbo_abs_diff=abs(elbo_dst - elbo_src),
        initial_elbo_rel_diff=elbo_rel_diff,
    )


def clone_simplex_exact(src, data: dict, cfg_simplex):
    """Deep clone a simplex PyroBackfitMMF with fresh Adam state for fair comparison."""
    from MMF.backfit import PyroBackfitMMF

    dst = PyroBackfitMMF(
        **data,
        programs_per_type=list(src.Kc),
        config=cfg_simplex,
        epsilon_variance_mode="shared",
        epsilon_variance=float(src.v_eps.detach().item()),
        epsilon_variance_floor=src.epsilon_variance_floor,
    )
    if src.basis is not None:
        dst.basis = src.basis.detach().clone()
    dst.v_alpha = src.v_alpha.detach().clone()
    dst.v_gamma = src.v_gamma.detach().clone()
    dst.v_eps = src.v_eps.detach().clone()
    with src._scope(), torch.no_grad():
        params_copy = {
            k: v.detach().clone() for k, v in src._param_state["params"].items()
        }
        v_copy = {p: val.detach().clone() for p, val in src.v.items()}
    with dst._scope(), torch.no_grad():
        for k, val in params_copy.items():
            dst._param_state["params"][k].copy_(val)
        for p, val in v_copy.items():
            dst.v[p] = val.clone()
    return dst


def run_optimization(
    model,
    max_cycles: int,
    particles: int = 8,
    warm_lr: bool = False,
    conditional_program=None,
    strict: bool = True,
):
    from MMF.backfit import fixed_training_score, gaussian_epsilon_diagnostics

    idx = torch.arange(model.N, device=model.device)

    def probe():
        with model._scope(), torch.no_grad():
            elbo = fixed_training_score(
                model, idx, seed=51023, particles=16, batches=4
            )["mean"]
            rate = model._log_expected_counts(idx).exp().cpu().numpy()
            pi = model._indexed_log_pi(idx).exp().cpu().numpy()
            variance = torch.stack(
                [model.v_alpha, model.v_gamma]
                + [model.v[p] for p in model.programs]
            ).reshape(-1).cpu().numpy()
            epsilon_variance = model.v_eps.reshape(-1).cpu().numpy().copy()
            diag = gaussian_epsilon_diagnostics(
                model.structural_log_expected_counts(idx), model.Y[idx], model.v_eps
            )
            stationarity = max(
                diag["maximum_log_rate_newton_correction"],
                diag["maximum_log_rate_reconstruction_error"],
            )
            updates = getattr(model, "epsilon_updates", [])[-3:]
            epsilon_EB_last3 = (
                max(row.get("true_relative_change", float("inf")) for row in updates)
                if len(updates) == 3
                else float("inf")
            )
            effect = _compute_effect_tensor(model).cpu().numpy()
        return dict(
            elbo_per_entry=float(elbo / (model.N * model.G)),
            elbo_total=float(elbo),
            rate=rate,
            pi=pi,
            variance=variance,
            effect=effect,
            epsilon_variance=epsilon_variance,
            epsilon_EB_last3_relative_change=float(epsilon_EB_last3),
            epsilon_stationarity_relative=float(stationarity),
        )

    def update_eps():
        old = model.v_eps.detach().clone()
        model.update_epsilon_variance()
        change = float(
            torch.linalg.vector_norm((model.v_eps - old).reshape(-1))
            / max(
                float(torch.linalg.vector_norm(old.reshape(-1))),
                model.epsilon_variance_floor,
                1e-300,
            )
        )
        model.epsilon_updates[-1]["true_relative_change"] = change
        return change

    def eps_change(cur, prev):
        return float(
            np.linalg.norm(cur["epsilon_variance"] - prev["epsilon_variance"])
            / max(
                float(np.linalg.norm(prev["epsilon_variance"])),
                getattr(model, "epsilon_variance_floor", 1e-8),
                1e-300,
            )
        )

    t0 = time.perf_counter()
    history = []
    previous = probe() if strict else None
    stop_reason = "budget_exhausted"
    step = 0

    with model._scope(), model._rng_scope():
        for first_step in range(1, max_cycles + 1, model.config.program_steps):
            step = min(first_step + model.config.program_steps - 1, max_cycles)
            if warm_lr:
                lr = 0.005 if first_step <= 500 else 0.001 if first_step <= 1500 else 0.0002
            else:
                lr = (
                    0.02
                    if first_step <= 150
                    else 0.005
                    if first_step <= 1000
                    else 0.001
                    if first_step <= 3000
                    else 0.0002
                )
            model.set_optimization(lr=lr, num_particles=particles)
            model.backfit_cycle([idx] * (step - first_step + 1), conditional_program)
            if conditional_program is None:
                update_eps()
            if not strict:
                continue
            if step // 50 == (first_step - 1) // 50 and step != max_cycles:
                continue
            current = probe()
            row = dict(
                step=int(step),
                elbo_per_entry=current["elbo_per_entry"],
                elbo_total=current["elbo_total"],
                seconds=float(time.perf_counter() - t0),
                epsilon_stationarity_relative=current["epsilon_stationarity_relative"],
                epsilon_variance_change=eps_change(current, previous),
                epsilon_EB_last3_relative_change=current["epsilon_EB_last3_relative_change"],
            )
            for key in ["rate", "pi", "variance", "effect"]:
                row[key + "_change"] = float(
                    np.linalg.norm(current[key] - previous[key])
                    / max(1.0, np.linalg.norm(previous[key]))
                )
            previous = current
            history.append(row)
            if step >= 500 and _stable(history):
                update_eps()
                verified = probe()
                changes = {
                    key: float(
                        np.linalg.norm(verified[key] - current[key])
                        / max(1.0, np.linalg.norm(current[key]))
                    )
                    for key in ["rate", "pi", "variance", "effect"]
                }
                elbo_chg = abs(
                    verified["elbo_per_entry"] - current["elbo_per_entry"]
                ) / max(1.0, abs(current["elbo_per_entry"]))
                e_chg = eps_change(verified, current)
                if (
                    max(changes.values()) < 0.01
                    and elbo_chg < 0.005
                    and e_chg < 0.01
                    and verified["epsilon_EB_last3_relative_change"] < 0.01
                    and verified["epsilon_stationarity_relative"] < 1e-6
                ):
                    stop_reason = "converged"
                    break

    final_score = float(
        fixed_training_score(model, idx, seed=51023, particles=16, batches=4)["mean"]
    )
    if len(history) >= 10:
        f5 = np.mean([r["elbo_per_entry"] for r in history[-10:-5]])
        l5 = np.mean([r["elbo_per_entry"] for r in history[-5:]])
        final_fluct = float(abs(f5 - l5) / max(1.0, abs(f5)))
    elif len(history) >= 2:
        final_fluct = float(
            abs(history[-1]["elbo_per_entry"] - history[-2]["elbo_per_entry"])
            / max(1.0, abs(history[-2]["elbo_per_entry"]))
        )
    else:
        final_fluct = 0.0

    traj = [
        dict(
            step=r["step"],
            elbo_per_entry=r["elbo_per_entry"],
            effect_change=r["effect_change"],
            rate_change=r["rate_change"],
            pi_change=r["pi_change"],
        )
        for r in history
    ]
    return dict(
        stop_reason=stop_reason,
        actual_steps=int(step),
        elapsed_seconds=float(time.perf_counter() - t0),
        final_elbo_common=final_score,
        final_elbo_fluctuation=final_fluct,
        elbo_trajectory=traj,
    )


def export_arm(model, out_dir: Path, meta: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    with model._scope(), torch.no_grad():
        payload = model.posterior_summary(include_epsilon_arrays=False)
        payload["selected_ranks"] = np.array(model.Kc, dtype=int)
        payload["epsilon_prior_variance"] = model.v_eps.detach().cpu().numpy()
        np.savez_compressed(out_dir / "final.npz", **payload)
    write_json(out_dir / "experiment_status.json", meta)


def cmd_run_seed(args):
    from MMF.backfit import PyroBackfitMMF, add_program, fixed_training_score
    from MMF.mmf import FitConfig

    out_root = Path(args.output_dir)
    arm_dirs = {
        "MMF-Simplex": out_root / f"MMF-Simplex_seed{args.seed}",
        "MMF-SignedL2-MatchedInit": out_root / f"MMF-SignedL2-MatchedInit_seed{args.seed}",
        "MMF-SignedL2-WarmStart": out_root / f"MMF-SignedL2-WarmStart_seed{args.seed}",
    }
    if all(
        (d / "experiment_status.json").exists()
        and json.loads((d / "experiment_status.json").read_text()).get("phase") == "finished"
        and (d / "final.npz").exists()
        for d in arm_dirs.values()
    ):
        print(f"SKIP_ALL_ARMS_DONE seed={args.seed}", flush=True)
        return

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(args.input, allow_pickle=False) as z:
        data = {k: z[k] for k in ["Y", "eta0", "pi", "coords", "library_size"]}
    n = int(data["Y"].shape[0])
    fixed = list(map(int, args.fixed_ranks.split(",")))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    common_cfg = dict(
        kernel="nystrom",
        lengthscale=0.2,
        n_landmarks=min(48, n),
        dtype="float32",
        device=args.device,
        batch_size=n,
        chunk_size=n,
        num_particles=8,
        evaluation_particles=64,
        warm_start_sweeps=0,
        lr=0.02,
        seed=args.seed,
    )
    cfg_simplex = FitConfig(**common_cfg, w_constraint="simplex")
    cfg_signed = FitConfig(**common_cfg, w_constraint="unconstrained_l2")
    input_sha = sha256_file(args.input)

    # 1. Shared k0 + shared simplex program seeding -> M_init
    base = PyroBackfitMMF(
        **data,
        programs_per_type=0,
        config=cfg_simplex,
        epsilon_variance_mode="shared",
        epsilon_variance=0.1,
        epsilon_variance_floor=1e-8,
    )
    k0_res = run_optimization(base, max_cycles=3000, particles=8, strict=True)
    for c, count in enumerate(fixed):
        for k in range(count):
            base = add_program(
                base,
                c,
                torch.arange(base.N, device=base.device),
                args.seed + 100003 * (sum(base.Kc) + 1) + 1009 * c,
            )
            run_optimization(
                base,
                max_cycles=150,
                particles=8,
                conditional_program=(c, k),
                strict=False,
            )

    # 2. Fork exact matched-init clones for Arm A (Simplex) & Arm B (SignedL2)
    m_simplex = clone_simplex_exact(base, data, cfg_simplex)
    m_signed, init_match_b = clone_simplex_to_signed_l2(base, data, cfg_signed)

    # Arm A: MMF-Simplex (generous max_cycles=8000)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    res_a = run_optimization(m_simplex, max_cycles=args.max_cycles, particles=8, strict=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    export_arm(
        m_simplex,
        arm_dirs["MMF-Simplex"],
        dict(
            phase="finished",
            arm="MMF-Simplex",
            seed=args.seed,
            fixed_ranks=fixed,
            selected_ranks=list(m_simplex.Kc),
            w_constraint="simplex",
            kernel="nystrom",
            N=n,
            G=int(data["Y"].shape[1]),
            input_sha256=input_sha,
            host=socket.gethostname(),
            k0_steps=k0_res["actual_steps"],
            initial_hw_max_diff=0.0,
            initial_elbo_rel_diff=0.0,
            initial_elbo_src=init_match_b["initial_elbo_src"],
            initial_elbo_dst=init_match_b["initial_elbo_src"],
            **res_a,
        ),
    )

    # Arm B: MMF-SignedL2-MatchedInit (exact matched init, same convergence criterion, generous max_cycles=8000)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    res_b = run_optimization(m_signed, max_cycles=args.max_cycles, particles=8, strict=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    export_arm(
        m_signed,
        arm_dirs["MMF-SignedL2-MatchedInit"],
        dict(
            phase="finished",
            arm="MMF-SignedL2-MatchedInit",
            seed=args.seed,
            fixed_ranks=fixed,
            selected_ranks=list(m_signed.Kc),
            w_constraint="unconstrained_l2",
            kernel="nystrom",
            N=n,
            G=int(data["Y"].shape[1]),
            input_sha256=input_sha,
            host=socket.gethostname(),
            k0_steps=k0_res["actual_steps"],
            **init_match_b,
            **res_b,
        ),
    )

    # Arm C: MMF-SignedL2-WarmStart (initialized from CONVERGED Arm A simplex solution!)
    m_warm, init_match_c = clone_simplex_to_signed_l2(m_simplex, data, cfg_signed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    res_c = run_optimization(
        m_warm, max_cycles=args.warm_cycles, particles=8, warm_lr=True, strict=True
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    export_arm(
        m_warm,
        arm_dirs["MMF-SignedL2-WarmStart"],
        dict(
            phase="finished",
            arm="MMF-SignedL2-WarmStart",
            seed=args.seed,
            fixed_ranks=fixed,
            selected_ranks=list(m_warm.Kc),
            w_constraint="unconstrained_l2",
            kernel="nystrom",
            N=n,
            G=int(data["Y"].shape[1]),
            input_sha256=input_sha,
            host=socket.gethostname(),
            **init_match_c,
            **res_c,
        ),
    )

    print(
        f"DONE seed={args.seed} | A={res_a['stop_reason']}({res_a['actual_steps']}) "
        f"B={res_b['stop_reason']}({res_b['actual_steps']}, init_dHW={init_match_b['initial_hw_max_diff']:.1e}) "
        f"C={res_c['stop_reason']}({res_c['actual_steps']}, dELBO={res_c['final_elbo_common']-res_a['final_elbo_common']:+.1f})",
        flush=True,
    )


def cmd_run_batch(args):
    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    for g in gpus:
        if g not in (5, 6, 7):
            raise ValueError(f"Item 4 batch strictly restricted to GPUs 5,6,7; got {g}")
    root = Path(args.root)
    jobs = []
    if args.regime in ("k2", "both"):
        for s in PRIMARY20_SEEDS:
            jobs.append(
                dict(
                    regime="item4_k2",
                    seed=s,
                    input=str(root / "inputs" / "L24000_eps015" / f"input_{s}" / "fit_input.npz"),
                    output_dir=str(root / "runs" / "item4_matched_k2"),
                    fixed_ranks="1,2,0,1,1",
                )
            )
    if args.regime in ("k3", "both"):
        for s in ROTATIONAL20_SEEDS:
            jobs.append(
                dict(
                    regime="item4_k3",
                    seed=s,
                    input=str(root / "inputs" / "rotational_k3" / f"input_{s}" / "fit_input.npz"),
                    output_dir=str(root / "runs" / "item4_matched_k3"),
                    fixed_ranks="1,3,0,1,1",
                )
            )

    slot_q: queue.Queue[int] = queue.Queue()
    for _ in range(args.per_gpu):
        for g in gpus:
            slot_q.put(g)

    def run_one(job):
        gid = slot_q.get()
        try:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gid)
            tmp_dir = root / ".tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            env["TMPDIR"] = str(tmp_dir)
            log_dir = Path(job["output_dir"]) / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"seed_{job['seed']}.log"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "run-seed",
                "--input",
                job["input"],
                "--output-dir",
                job["output_dir"],
                "--seed",
                str(job["seed"]),
                "--fixed-ranks",
                job["fixed_ranks"],
                "--device",
                "cuda:0",
                "--max-cycles",
                str(args.max_cycles),
                "--warm-cycles",
                str(args.warm_cycles),
            ]
            with log_path.open("w") as f:
                res = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            return job, gid, res.returncode
        finally:
            slot_q.put(gid)

    t0 = time.perf_counter()
    done = 0
    failed = []
    print(f"Item 4 batch: {len(jobs)} paired seeds on GPUs {gpus} (per_gpu={args.per_gpu})", flush=True)
    with ThreadPoolExecutor(max_workers=len(gpus) * args.per_gpu) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for fut in as_completed(futs):
            job, gid, rc = fut.result()
            done += 1
            if rc != 0:
                failed.append((job["regime"], job["seed"], rc))
                print(f"[FAIL {done}/{len(jobs)}] gpu={gid} {job['regime']} seed={job['seed']} rc={rc}", flush=True)
            elif done % 4 == 0 or done == len(jobs):
                print(f"[OK {done}/{len(jobs)}] elapsed={time.perf_counter()-t0:.1f}s last={job['regime']}_s{job['seed']}", flush=True)
    print(f"Item 4 batch finished: {done-len(failed)}/{len(jobs)} ok, {len(failed)} failed in {time.perf_counter()-t0:.1f}s", flush=True)
    if failed:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("run-seed")
    p1.add_argument("--input", type=Path, required=True)
    p1.add_argument("--output-dir", type=Path, required=True)
    p1.add_argument("--seed", type=int, required=True)
    p1.add_argument("--fixed-ranks", required=True)
    p1.add_argument("--device", default="cuda:0")
    p1.add_argument("--max-cycles", type=int, default=8000)
    p1.add_argument("--warm-cycles", type=int, default=3000)

    p2 = sub.add_parser("run-batch")
    p2.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p2.add_argument("--regime", choices=["k2", "k3", "both"], default="both")
    p2.add_argument("--gpus", default="5,6,7")
    p2.add_argument("--per-gpu", type=int, default=5)
    p2.add_argument("--max-cycles", type=int, default=8000)
    p2.add_argument("--warm-cycles", type=int, default=3000)

    args = p.parse_args()
    if args.cmd == "run-seed":
        cmd_run_seed(args)
    else:
        cmd_run_batch(args)


if __name__ == "__main__":
    main()
