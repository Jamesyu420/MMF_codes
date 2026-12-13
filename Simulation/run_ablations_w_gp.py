"""Component ablation runner for MMF (Nonnegative Loadings & GP Spatial Prior).

Owns:
- Ablation 1 (Nonnegative Loadings): MMF (w_constraint='simplex') vs
  MMF-UnconstrainedW (w_constraint='unconstrained_l2') on:
    - A1a: 20 paired seeds from primary50 (K=(1,2,0,1,1)), fixed-K & auto-K
    - A1b: 20 seeds rotational stress test (K=(1,3,0,1,1), partially overlapping
           Type-2 spatial gradients satisfying anchor condition C3), fixed-K & auto-K
- Ablation 2 (Gaussian-Process Prior): MMF-NystromGP (d=48) vs MMF-NoGP (identity)
  vs MMF-FullGP (full) across:
    - Depth L in {6000, 12000, 24000} at epsilon_sd=0.15 (20 seeds each)
    - High overdispersion epsilon_sd=0.30 at L=24000 (20 seeds)
    - Fixed true ranks K=(1,2,0,1,1) AND automatic rank selection
    - Scalability benchmark: N in {400, 900, 1600, 2500} (exclusive single-GPU timing)

All runs write under --root (default: outputs/sim_ablations).
and use ONLY GPUs specified via --gpus (default: 5,6,7).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import importlib
import json
import os
from pathlib import Path
import queue
import shutil
import socket
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUT_ROOT = REPO_ROOT / "outputs" / "sim_ablations"

PRIMARY20_SEEDS = list(range(2026102901, 2026102921))
ROTATIONAL20_SEEDS = list(range(2026120301, 2026120321))
SCALABILITY_SEEDS = [2026120401, 2026120402, 2026120403]
SCALABILITY_SIDES = [20, 30, 40, 50]  # N = 400, 900, 1600, 2500


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def softmax(logits, axis):
    values = np.exp(logits - logits.max(axis=axis, keepdims=True))
    return values / values.sum(axis=axis, keepdims=True)


def simulate_custom(
    seed: int,
    programs: list[int],
    side: int = 20,
    genes: int = 250,
    depth: float = 24000,
    signal: float = 2.4,
    epsilon_sd: float = 0.15,
    angle_step: float = np.pi / 2,
):
    """Exact Simulation/generate.py generator, parameterized by programs and angle_step."""
    rng = np.random.default_rng(seed)
    axis = np.linspace(0, 1, side)
    coords = np.array(np.meshgrid(axis, axis)).reshape(2, -1).T
    n, cell_types = len(coords), len(programs)
    block = genes // cell_types
    reference_rates = rng.gamma(2, 1, (cell_types, genes))
    for c in range(cell_types):
        reference_rates[c, c * block : (c + 1) * block] *= 10
    reference_rates /= reference_rates.sum(1, keepdims=True)
    reference_cells = rng.poisson(
        5000 * reference_rates[:, None, :], size=(cell_types, 200, genes)
    )
    eta = (reference_cells / reference_cells.sum(2, keepdims=True)).mean(1)
    angles = np.linspace(0, 2 * np.pi, cell_types, endpoint=False)
    x, y = coords.T
    logits = np.array(
        [0.7 * np.sin(2 * np.pi * (np.cos(a) * x + np.sin(a) * y)) for a in angles]
    ).T
    pi = softmax(logits + rng.normal(0, 0.08, (n, cell_types)), axis=1)
    pi_init = np.full((n, cell_types), 1.0 / cell_types)
    weights, activities, types, indices = [], [], [], []
    for c, count in enumerate(programs):
        chosen = rng.permutation(np.arange(c * block, (c + 1) * block))
        for k in range(count):
            w = np.zeros(genes)
            # Disjoint 8-gene anchor supports within cell type c's marker block (satisfies C3)
            w[chosen[8 * k : 8 * (k + 1)]] = rng.dirichlet(np.full(8, 12.0))
            step = angle_step if c == 1 else (np.pi / 2)
            angle = angles[c] + step * k + rng.uniform(-0.1, 0.1)
            raw = np.tanh(
                2.5 * (np.cos(angle) * (x - 0.5) + np.sin(angle) * (y - 0.5))
            )
            raw -= raw.mean()
            h = raw / abs(raw).max() * signal / w.max()
            weights.append(w)
            activities.append(h)
            types.append(c)
            indices.append(k)
    weights, activities = np.array(weights), np.array(activities)
    effect = np.zeros((cell_types, n, genes))
    for c, h, w in zip(types, activities, weights):
        effect[c] += h[:, None] * w
    library = rng.lognormal(np.log(depth), 0.2, n)
    alpha, gamma = rng.normal(0, 0.05, n), rng.normal(0, 0.06, genes)
    rate = (
        library[:, None]
        * np.exp(alpha[:, None] + gamma)
        * (pi.T[:, :, None] * eta[:, None, :] * np.exp(effect)).sum(0)
    )
    epsilon = rng.normal(0, epsilon_sd, rate.shape)
    structural = rate.copy()
    rate *= np.exp(epsilon)
    counts = rng.poisson(rate)
    observed_library = counts.sum(1)
    fit = dict(
        Y=counts,
        eta0=eta,
        pi=pi_init,
        coords=coords,
        library_size=observed_library,
    )
    truth = dict(
        pi_true=pi,
        rate_true=rate,
        loadings_true=weights,
        h_true=activities,
        program_cell_type=np.array(types),
        program_index=np.array(indices),
        alpha_true=alpha + np.log(library / observed_library),
        alpha_generated=alpha,
        exposure_generated=library,
        gamma_true=gamma,
        epsilon_true=epsilon,
        epsilon_sigma_true=np.asarray(epsilon_sd),
        structural_rate_true=structural,
    )
    return fit, truth


def save_case(case_dir: Path, fit: dict, truth: dict, meta: dict):
    case_dir.mkdir(parents=True, exist_ok=True)
    if (case_dir / "fit_input.npz").exists() and (case_dir / "evaluation_only.npz").exists():
        return
    np.savez_compressed(case_dir / "fit_input.npz", **fit)
    np.savez_compressed(case_dir / "evaluation_only.npz", **truth)
    meta = dict(meta)
    meta["input_sha256"] = sha256_file(case_dir / "fit_input.npz")
    write_json(case_dir / "case_meta.json", meta)


def cmd_prepare_data(args):
    root = Path(args.root)
    inputs_root = root / "inputs"
    inputs_root.mkdir(parents=True, exist_ok=True)

    # 1. Standard primary20 (L=24000, eps=0.15, K=(1,2,0,1,1)): reuse --primary50-inputs or generate freshly
    from Simulation.generate import simulate as sim_generate_std
    reg_std = inputs_root / "L24000_eps015"
    reg_std.mkdir(parents=True, exist_ok=True)
    p50_dir = getattr(args, "primary50_inputs", None)
    for seed in PRIMARY20_SEEDS:
        dst = reg_std / f"input_{seed}"
        src = (Path(p50_dir) / f"input_{seed}") if p50_dir else None
        if src is not None and (src / "fit_input.npz").exists() and (src / "evaluation_only.npz").exists():
            dst.mkdir(parents=True, exist_ok=True)
            for fname in ["fit_input.npz", "evaluation_only.npz"]:
                target = dst / fname
                if not target.exists():
                    shutil.copy2(src / fname, target)
            if not (dst / "case_meta.json").exists():
                write_json(
                    dst / "case_meta.json",
                    dict(
                        regime="L24000_eps015",
                        seed=seed,
                        programs=[1, 2, 0, 1, 1],
                        depth=24000,
                        epsilon_sd=0.15,
                        signal=2.4,
                        side=20,
                        genes=250,
                        source=str(src),
                        input_sha256=sha256_file(dst / "fit_input.npz"),
                    ),
                )
        elif not ((dst / "fit_input.npz").exists() and (dst / "evaluation_only.npz").exists()):
            fit, truth = sim_generate_std(seed, "gradient", side=20, genes=250, depth=24000, signal=2.4, epsilon_sd=0.15)
            save_case(
                dst,
                fit,
                truth,
                dict(
                    regime="L24000_eps015",
                    seed=seed,
                    programs=[1, 2, 0, 1, 1],
                    depth=24000,
                    epsilon_sd=0.15,
                    signal=2.4,
                    side=20,
                    genes=250,
                    source="generated",
                ),
            )

    # 2. Ablation 2 additional SNR/depth regimes (20 paired seeds each)
    extra_regimes = [
        ("L12000_eps015", 12000, 0.15),
        ("L6000_eps015", 6000, 0.15),
        ("L24000_eps030", 24000, 0.30),
    ]
    for rname, depth, eps_sd in extra_regimes:
        rdir = inputs_root / rname
        for seed in PRIMARY20_SEEDS:
            case_dir = rdir / f"input_{seed}"
            if (case_dir / "fit_input.npz").exists():
                continue
            fit, truth = simulate_custom(
                seed=seed,
                programs=[1, 2, 0, 1, 1],
                side=20,
                genes=250,
                depth=depth,
                signal=2.4,
                epsilon_sd=eps_sd,
                angle_step=np.pi / 2,
            )
            save_case(
                case_dir,
                fit,
                truth,
                dict(
                    regime=rname,
                    seed=seed,
                    programs=[1, 2, 0, 1, 1],
                    depth=depth,
                    epsilon_sd=eps_sd,
                    signal=2.4,
                    side=20,
                    genes=250,
                ),
            )

    # 3. Ablation 1b: Multi-program rotational stress test (K=(1,3,0,1,1), partially overlapping Type-2 gradients)
    rdir_rot = inputs_root / "rotational_k3"
    for seed in ROTATIONAL20_SEEDS:
        case_dir = rdir_rot / f"input_{seed}"
        if (case_dir / "fit_input.npz").exists():
            continue
        fit, truth = simulate_custom(
            seed=seed,
            programs=[1, 3, 0, 1, 1],
            side=20,
            genes=250,
            depth=24000,
            signal=2.4,
            epsilon_sd=0.15,
            angle_step=np.pi / 3,  # 3 partially overlapping gradients in Type 2
        )
        save_case(
            case_dir,
            fit,
            truth,
            dict(
                regime="rotational_k3",
                seed=seed,
                programs=[1, 3, 0, 1, 1],
                depth=24000,
                epsilon_sd=0.15,
                signal=2.4,
                side=20,
                genes=250,
                angle_step=float(np.pi / 3),
            ),
        )

    # 4. Ablation 2 scalability: N in {400, 900, 1600, 2500}, 3 seeds each
    rdir_scale = inputs_root / "scalability"
    for side in SCALABILITY_SIDES:
        n_spots = side * side
        for seed in SCALABILITY_SEEDS:
            case_dir = rdir_scale / f"N{n_spots}_seed{seed}"
            if (case_dir / "fit_input.npz").exists():
                continue
            fit, truth = simulate_custom(
                seed=seed,
                programs=[1, 2, 0, 1, 1],
                side=side,
                genes=250,
                depth=24000,
                signal=2.4,
                epsilon_sd=0.15,
                angle_step=np.pi / 2,
            )
            save_case(
                case_dir,
                fit,
                truth,
                dict(
                    regime=f"scalability_N{n_spots}",
                    seed=seed,
                    programs=[1, 2, 0, 1, 1],
                    depth=24000,
                    epsilon_sd=0.15,
                    signal=2.4,
                    side=side,
                    N=n_spots,
                    genes=250,
                ),
            )

    print(f"Prepared all ablation datasets under {inputs_root}", flush=True)


# ---------------------------------------------------------------------------
# Single-job runner (exact MMF Pyro backfitting + GPU timing + VRAM tracking)
# ---------------------------------------------------------------------------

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


def cmd_run_one(args):
    from MMF.backfit import (
        PyroBackfitMMF,
        add_program,
        fixed_training_score,
        raw_program_norms,
        epsilon_checkpoint_fields,
        gaussian_epsilon_diagnostics,
    )
    from MMF.MMF_ctback import select_programs_ct
    from MMF.mmf import FitConfig

    out_dir = Path(args.output)
    status_path = out_dir / "experiment_status.json"
    if status_path.exists():
        try:
            prev = json.loads(status_path.read_text())
            if prev.get("phase") == "finished" and (out_dir / "final.npz").exists():
                print(f"SKIP_ALREADY_FINISHED: {out_dir}", flush=True)
                return
            if prev.get("phase") == "running":
                print(f"SKIP_ALREADY_RUNNING: {out_dir}", flush=True)
                return
        except Exception:
            pass

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    with np.load(args.input, allow_pickle=False) as z:
        data = {k: z[k] for k in ["Y", "eta0", "pi", "coords", "library_size"]}
    if not np.array_equal(data["library_size"], data["Y"].sum(1)) or np.any(
        data["library_size"] <= 0
    ):
        raise ValueError("library_size must equal positive observed row sum of Y")

    n = int(data["Y"].shape[0])
    cfg_kwargs = dict(
        kernel=args.kernel,
        lengthscale=args.lengthscale,
        n_landmarks=min(args.landmarks, n),
        dtype="float32",
        device=args.device,
        batch_size=n,
        chunk_size=n,
        num_particles=args.particles,
        evaluation_particles=64,
        warm_start_sweeps=0,
        lr=0.02,
        seed=args.seed,
    )
    if "w_constraint" in FitConfig.__dataclass_fields__:
        cfg_kwargs["w_constraint"] = args.w_constraint
    elif args.w_constraint != "simplex":
        raise RuntimeError(
            "FitConfig.w_constraint not found in MMF/mmf.py yet; wait for @infra."
        )

    cfg = FitConfig(**cfg_kwargs)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    fixed = (
        None
        if args.fixed_ranks is None
        else list(map(int, args.fixed_ranks.split(",")))
    )
    began = time.perf_counter()
    deadline = time.time() + args.budget - 30

    class AblationCallbacks:
        def __init__(self):
            self.score_calls = 0

        def score(self, model):
            idx = torch.arange(model.N, device=model.device)
            row = fixed_training_score(model, idx, seed=91025, particles=16, batches=4)
            self.score_calls += 1
            return row["mean"]

        def probe(self, model):
            with model._scope(), torch.no_grad():
                idx = torch.arange(model.N, device=model.device)
                elbo = fixed_training_score(
                    model, idx, seed=51023, particles=16, batches=4
                )["mean"]
                rate = model._log_expected_counts(idx).exp().cpu().numpy()
                pi = model._indexed_log_pi(idx).exp().cpu().numpy()
                variance = torch.stack(
                    [model.v_alpha, model.v_gamma]
                    + [model.v[p] for p in model.programs]
                ).reshape(-1)
                stationarity = 0.0
                epsilon_variance = np.zeros(1)
                epsilon_EB_last3 = 0.0
                if hasattr(model, "v_eps"):
                    epsilon_variance = (
                        model.v_eps.reshape(-1).cpu().numpy().copy()
                    )
                    diagnostics = gaussian_epsilon_diagnostics(
                        model.structural_log_expected_counts(idx),
                        model.Y[idx],
                        model.v_eps,
                    )
                    stationarity = max(
                        diagnostics["maximum_log_rate_newton_correction"],
                        diagnostics["maximum_log_rate_reconstruction_error"],
                    )
                    updates = getattr(model, "epsilon_updates", [])[-3:]
                    epsilon_EB_last3 = (
                        max(
                            [
                                row.get("true_relative_change", float("inf"))
                                for row in updates
                            ]
                        )
                        if len(updates) == 3
                        else float("inf")
                    )
                variance = variance.cpu().numpy()
                effect = torch.zeros(
                    (model.C, model.N, model.G),
                    device=model.device,
                    dtype=model.dtype,
                )
                for c, k in model.programs:
                    mean, _ = model._moments(c, k, idx)
                    effect[c] += mean[:, None] * model._w(c, k)
                effect = effect.cpu().numpy()
            if not np.isfinite(elbo) or not all(
                np.isfinite(a).all() for a in [rate, pi, variance, effect]
            ):
                raise FloatingPointError("Nonfinite MMF training diagnostic")
            return dict(
                elbo_per_entry=elbo / (model.N * model.G),
                rate=rate,
                pi=pi,
                variance=variance,
                effect=effect,
                epsilon_variance=epsilon_variance,
                epsilon_EB_last3_relative_change=epsilon_EB_last3,
                epsilon_stationarity_relative=stationarity,
            )

        def update_epsilon(self, model):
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

        def epsilon_change(self, model, current, previous):
            return float(
                np.linalg.norm(
                    current["epsilon_variance"] - previous["epsilon_variance"]
                )
                / max(
                    float(np.linalg.norm(previous["epsilon_variance"])),
                    getattr(model, "epsilon_variance_floor", 1e-8),
                    1e-300,
                )
            )

        def cycle(self, model, conditional_program=None, steps=None):
            idx = torch.arange(model.N, device=model.device)
            steps = model.config.program_steps if steps is None else steps
            model.backfit_cycle([idx] * steps, conditional_program)
            if conditional_program is None:
                self.update_epsilon(model)

        def fit(self, model, phase, prefix, cycles, conditional_program=None):
            prefix = Path(prefix)
            prefix.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            history = []
            previous = None
            status_str = "phase_budget_completed"
            strict = phase in ["terminal", "k0", "fixed_k_terminal"]
            if strict:
                previous = self.probe(model)
            with model._scope(), model._rng_scope():
                for first_step in range(1, cycles + 1, model.config.program_steps):
                    step = min(first_step + model.config.program_steps - 1, cycles)
                    if time.time() >= deadline:
                        raise TimeoutError("Wall-clock budget exceeded")
                    lr = (
                        0.02
                        if first_step <= 150
                        else 0.005
                        if first_step <= 1000
                        else 0.001
                        if first_step <= 3000
                        else 0.0002
                    )
                    model.set_optimization(lr=lr, num_particles=args.particles)
                    self.cycle(
                        model, conditional_program, steps=step - first_step + 1
                    )
                    if step // 50 == (first_step - 1) // 50 and step != cycles:
                        continue
                    if strict:
                        current = self.probe(model)
                        row = dict(
                            step=step,
                            elbo_per_entry=current["elbo_per_entry"],
                            seconds=time.perf_counter() - t0,
                            epsilon_stationarity_relative=current[
                                "epsilon_stationarity_relative"
                            ],
                            epsilon_variance_change=self.epsilon_change(
                                model, current, previous
                            ),
                            epsilon_EB_last3_relative_change=current[
                                "epsilon_EB_last3_relative_change"
                            ],
                        )
                        for key in ["rate", "pi", "variance", "effect"]:
                            row[key + "_change"] = float(
                                np.linalg.norm(current[key] - previous[key])
                                / max(1.0, np.linalg.norm(previous[key]))
                            )
                        previous = current
                        history.append(row)
                        if step >= 500 and _stable(history):
                            if hasattr(model, "v_eps"):
                                self.update_epsilon(model)
                            verified = self.probe(model)
                            changes = {
                                key: float(
                                    np.linalg.norm(verified[key] - current[key])
                                    / max(1.0, np.linalg.norm(current[key]))
                                )
                                for key in ["rate", "pi", "variance", "effect"]
                            }
                            elbo_change = abs(
                                verified["elbo_per_entry"]
                                - current["elbo_per_entry"]
                            ) / max(1.0, abs(current["elbo_per_entry"]))
                            eps_change = self.epsilon_change(
                                model, verified, current
                            )
                            if (
                                max(changes.values()) < 0.01
                                and elbo_change < 0.005
                                and eps_change < 0.01
                                and verified["epsilon_EB_last3_relative_change"]
                                < 0.01
                                and verified["epsilon_stationarity_relative"] < 1e-6
                            ):
                                status_str = "training_probe_stable"
                                break
            return dict(
                phase=phase,
                status=status_str,
                steps=step,
                seconds=time.perf_counter() - t0,
            )

        def export(self, model, prefix, summary=True):
            prefix = Path(prefix)
            prefix.parent.mkdir(parents=True, exist_ok=True)
            if summary:
                with model._scope(), torch.no_grad():
                    payload = model.posterior_summary(include_epsilon_arrays=False)
                    payload["selected_ranks"] = np.array(model.Kc, dtype=int)
                    if hasattr(model, "v_eps"):
                        payload["epsilon_prior_variance"] = (
                            model.v_eps.detach().cpu().numpy()
                        )
                    np.savez_compressed(str(prefix) + ".npz", **payload)
            tmp = Path(str(prefix) + ".state.pt.tmp")
            torch.save(model, tmp)
            tmp.replace(Path(str(prefix) + ".state.pt"))
            return str(prefix)

        def restore(self, path):
            model = torch.load(path, weights_only=False)
            model._rng_state = model._rng_state.cpu()
            if model._cuda_rng_state is not None:
                model._cuda_rng_state = model._cuda_rng_state.cpu()
            return model

    cb = AblationCallbacks()
    status = dict(
        phase="running",
        seed=args.seed,
        kernel=args.kernel,
        w_constraint=args.w_constraint,
        host=socket.gethostname(),
        device=args.device,
        N=n,
        G=int(data["Y"].shape[1]),
        input_path=str(Path(args.input).resolve()),
        input_sha256=sha256_file(args.input),
        config=asdict(cfg),
        automatic_rank=fixed is None,
        fixed_ranks=fixed,
        K_max=args.k_max,
        threshold=args.threshold,
        max_cycles=args.max_cycles,
    )
    write_json(status_path, status)

    try:
        model = PyroBackfitMMF(
            **data,
            programs_per_type=0,
            config=cfg,
            epsilon_variance_mode="shared",
            epsilon_variance=0.1,
            epsilon_variance_floor=1e-8,
        )
        status["k0"] = cb.fit(model, "k0", out_dir / "k0", args.max_cycles)
        if fixed is None:
            model, selected = select_programs_ct(
                model,
                seed_idx=torch.arange(model.N, device=model.device),
                seed=args.seed,
                output=out_dir,
                fit=cb.fit,
                score=cb.score,
                export=cb.export,
                write=write_json,
                restore=cb.restore,
                tau=args.threshold,
                k_max=args.k_max,
            )
            # Clean up large intermediate state.pt files to save disk space
            for pt in out_dir.rglob("*.state.pt"):
                if pt.name != "final.state.pt":
                    try:
                        pt.unlink()
                    except OSError:
                        pass
        else:
            for c, count in enumerate(fixed):
                for k in range(count):
                    model = add_program(
                        model,
                        c,
                        torch.arange(model.N, device=model.device),
                        args.seed + 100003 * (sum(model.Kc) + 1) + 1009 * c,
                    )
                    cb.fit(
                        model,
                        "fixed_k_forward",
                        out_dir / f"fixed_init/T{c}P{k}",
                        150,
                        conditional_program=(c, k),
                    )
            status["fixed_k_terminal"] = cb.fit(
                model,
                "fixed_k_terminal",
                out_dir / "fixed_terminal",
                args.max_cycles,
            )
            cb.export(model, out_dir / "final")
            selected = dict(
                selection_complete=True,
                stop_reason="prespecified fixed-K ablation",
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_mb = float(
                torch.cuda.max_memory_allocated(device) / (1024.0**2)
            )
        else:
            peak_vram_mb = 0.0

        # Remove final.state.pt if not needed to keep disk usage modest
        final_pt = out_dir / "final.state.pt"
        if final_pt.exists():
            try:
                final_pt.unlink()
            except OSError:
                pass

        status.update(
            phase="finished" if selected["selection_complete"] else "incomplete",
            selection_complete=bool(selected["selection_complete"]),
            selected_ranks=list(model.Kc),
            stop_reason=selected["stop_reason"],
            final_program_norms=raw_program_norms(model),
            elapsed_seconds=float(time.perf_counter() - began),
            peak_vram_mb=peak_vram_mb,
        )
    except Exception as err:
        status.update(
            phase="failed",
            error=repr(err),
            elapsed_seconds=float(time.perf_counter() - began),
        )
        write_json(status_path, status)
        raise

    write_json(status_path, status)
    print(
        f"FINISHED {out_dir.name} | ranks={status['selected_ranks']} | "
        f"{status['elapsed_seconds']:.1f}s | VRAM={status['peak_vram_mb']:.1f}MB",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Batch scheduler strictly pinned to GPUs 5, 6, 7
# ---------------------------------------------------------------------------

def build_suite_jobs(root: Path, suite: str) -> list[dict]:
    inputs = root / "inputs"
    runs = root / "runs"
    jobs = []

    if suite == "ablation2_fixed":
        regimes = ["L24000_eps015", "L12000_eps015", "L6000_eps015", "L24000_eps030"]
        methods = [
            ("MMF-NystromGP", "nystrom", "simplex"),
            ("MMF-NoGP", "identity", "simplex"),
            ("MMF-FullGP", "full", "simplex"),
        ]
        for reg in regimes:
            for seed in PRIMARY20_SEEDS:
                inp = inputs / reg / f"input_{seed}" / "fit_input.npz"
                for mname, kern, wc in methods:
                    jobs.append(
                        dict(
                            input=str(inp),
                            output=str(runs / "ablation2_fixed" / reg / f"{mname}_seed{seed}"),
                            seed=seed,
                            kernel=kern,
                            w_constraint=wc,
                            fixed_ranks="1,2,0,1,1",
                            threshold=0.065,
                            k_max=3,
                            max_cycles=2500,
                        )
                    )
    elif suite == "ablation2_auto":
        regimes = ["L24000_eps015", "L12000_eps015", "L6000_eps015", "L24000_eps030"]
        methods = [
            ("MMF-NystromGP", "nystrom", "simplex"),
            ("MMF-NoGP", "identity", "simplex"),
            ("MMF-FullGP", "full", "simplex"),
        ]
        for reg in regimes:
            for seed in PRIMARY20_SEEDS:
                inp = inputs / reg / f"input_{seed}" / "fit_input.npz"
                for mname, kern, wc in methods:
                    jobs.append(
                        dict(
                            input=str(inp),
                            output=str(runs / "ablation2_auto" / reg / f"{mname}_seed{seed}"),
                            seed=seed,
                            kernel=kern,
                            w_constraint=wc,
                            fixed_ranks=None,
                            threshold=0.065,
                            k_max=3,
                            max_cycles=2500,
                        )
                    )
    elif suite == "ablation2_scalability":
        methods = [
            ("MMF-NystromGP", "nystrom", "simplex"),
            ("MMF-NoGP", "identity", "simplex"),
            ("MMF-FullGP", "full", "simplex"),
        ]
        for side in SCALABILITY_SIDES:
            n_spots = side * side
            for seed in SCALABILITY_SEEDS:
                inp = inputs / "scalability" / f"N{n_spots}_seed{seed}" / "fit_input.npz"
                for mname, kern, wc in methods:
                    jobs.append(
                        dict(
                            input=str(inp),
                            output=str(
                                runs / "ablation2_scalability" / f"N{n_spots}" / f"{mname}_seed{seed}"
                            ),
                            seed=seed,
                            kernel=kern,
                            w_constraint=wc,
                            fixed_ranks="1,2,0,1,1",
                            threshold=0.065,
                            k_max=3,
                            max_cycles=2000,
                        )
                    )
    elif suite == "ablation1a_fixed":
        # MMF (simplex, nystrom) on L24000_eps015 is shared with ablation2_fixed/L24000_eps015/MMF-NystromGP
        methods = [
            ("MMF-UnconstrainedW", "nystrom", "unconstrained_l2"),
        ]
        for seed in PRIMARY20_SEEDS:
            inp = inputs / "L24000_eps015" / f"input_{seed}" / "fit_input.npz"
            for mname, kern, wc in methods:
                jobs.append(
                    dict(
                        input=str(inp),
                        output=str(runs / "ablation1a_fixed" / f"{mname}_seed{seed}"),
                        seed=seed,
                        kernel=kern,
                        w_constraint=wc,
                        fixed_ranks="1,2,0,1,1",
                        threshold=0.065,
                        k_max=3,
                        max_cycles=6000,
                    )
                )
    elif suite == "ablation1a_auto":
        # MMF (simplex, nystrom) on L24000_eps015 is shared with ablation2_auto/L24000_eps015/MMF-NystromGP
        methods = [
            ("MMF-UnconstrainedW", "nystrom", "unconstrained_l2"),
        ]
        for seed in PRIMARY20_SEEDS:
            inp = inputs / "L24000_eps015" / f"input_{seed}" / "fit_input.npz"
            for mname, kern, wc in methods:
                jobs.append(
                    dict(
                        input=str(inp),
                        output=str(runs / "ablation1a_auto" / f"{mname}_seed{seed}"),
                        seed=seed,
                        kernel=kern,
                        w_constraint=wc,
                        fixed_ranks=None,
                        threshold=0.065,
                        k_max=3,
                        max_cycles=6000,
                    )
                )
    elif suite == "ablation1b_fixed":
        methods = [
            ("MMF", "nystrom", "simplex"),
            ("MMF-UnconstrainedW", "nystrom", "unconstrained_l2"),
        ]
        for seed in ROTATIONAL20_SEEDS:
            inp = inputs / "rotational_k3" / f"input_{seed}" / "fit_input.npz"
            for mname, kern, wc in methods:
                jobs.append(
                    dict(
                        input=str(inp),
                        output=str(runs / "ablation1b_fixed" / f"{mname}_seed{seed}"),
                        seed=seed,
                        kernel=kern,
                        w_constraint=wc,
                        fixed_ranks="1,3,0,1,1",
                        threshold=0.065,
                        k_max=4,
                        max_cycles=2500,
                    )
                )
    elif suite == "ablation1b_auto":
        methods = [
            ("MMF", "nystrom", "simplex"),
            ("MMF-UnconstrainedW", "nystrom", "unconstrained_l2"),
        ]
        for seed in ROTATIONAL20_SEEDS:
            inp = inputs / "rotational_k3" / f"input_{seed}" / "fit_input.npz"
            for mname, kern, wc in methods:
                jobs.append(
                    dict(
                        input=str(inp),
                        output=str(runs / "ablation1b_auto" / f"{mname}_seed{seed}"),
                        seed=seed,
                        kernel=kern,
                        w_constraint=wc,
                        fixed_ranks=None,
                        threshold=0.065,
                        k_max=4,
                        max_cycles=2500,
                    )
                )
    else:
        raise ValueError(f"Unknown suite: {suite}")
    return jobs


def cmd_run_batch(args):
    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    for g in gpus:
        if g < 0 or g > 7:
            raise ValueError(f"Invalid GPU {g}; must be in 0..7.")
    root = Path(args.root)
    jobs = build_suite_jobs(root, args.suite)
    if args.shard is not None:
        idx_s, total_s = map(int, args.shard.split("/"))
        jobs = [j for i, j in enumerate(jobs) if i % total_s == idx_s]
    if args.limit is not None:
        jobs = jobs[: args.limit]

    # Filter out already finished or actively running jobs (prevents multi-worker collisions)
    pending = []
    for j in jobs:
        st = Path(j["output"]) / "experiment_status.json"
        if st.exists():
            try:
                rec = json.loads(st.read_text())
                if rec.get("phase") == "finished" and (
                    Path(j["output"]) / "final.npz"
                ).exists():
                    continue
                if rec.get("phase") == "running":
                    continue
            except Exception:
                pass
        pending.append(j)

    print(
        f"Suite={args.suite} | total={len(jobs)} | already_done={len(jobs)-len(pending)} | "
        f"pending={len(pending)} | gpus={gpus} | per_gpu={args.per_gpu}",
        flush=True,
    )
    if not pending:
        return

    slot_queue: queue.Queue[int] = queue.Queue()
    for _ in range(args.per_gpu):
        for g in gpus:
            slot_queue.put(g)

    def run_job(job):
        gpu_id = slot_queue.get()
        try:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "run-one",
                "--input",
                job["input"],
                "--output",
                job["output"],
                "--seed",
                str(job["seed"]),
                "--device",
                "cuda:0",
                "--kernel",
                job["kernel"],
                "--w-constraint",
                job["w_constraint"],
                "--threshold",
                str(job["threshold"]),
                "--k-max",
                str(job["k_max"]),
                "--max-cycles",
                str(job["max_cycles"]),
            ]
            if job["fixed_ranks"] is not None:
                cmd.extend(["--fixed-ranks", job["fixed_ranks"]])
            out_dir = Path(job["output"])
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp_dir = root / ".tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env["TMPDIR"] = str(tmp_dir)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            log_path = out_dir / "stdout.log"
            with log_path.open("w") as logf:
                res = subprocess.run(
                    cmd, stdout=logf, stderr=subprocess.STDOUT, check=False, env=env
                )
            return job["output"], gpu_id, res.returncode
        finally:
            slot_queue.put(gpu_id)

    t0 = time.perf_counter()
    done = 0
    failed = []
    with ThreadPoolExecutor(max_workers=len(gpus) * args.per_gpu) as ex:
        futs = [ex.submit(run_job, j) for j in pending]
        for fut in as_completed(futs):
            out, gpu_id, rc = fut.result()
            done += 1
            if rc != 0:
                failed.append((out, rc))
                print(
                    f"[FAIL {done}/{len(pending)}] gpu={gpu_id} rc={rc} {out}",
                    flush=True,
                )
            elif done % 5 == 0 or done == len(pending):
                print(
                    f"[OK {done}/{len(pending)}] elapsed={time.perf_counter()-t0:.1f}s last={Path(out).name}",
                    flush=True,
                )

    print(
        f"Batch {args.suite} finished: {done - len(failed)}/{len(pending)} ok, "
        f"{len(failed)} failed in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    if failed:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Sign-invariant Evaluation (Fair for MMF-UnconstrainedW & GP ablations)
# ---------------------------------------------------------------------------

def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    a = a - a.mean()
    b = b - b.mean()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _gini(x: np.ndarray) -> float:
    x = np.abs(np.asarray(x, dtype=float).ravel())
    s = x.sum()
    if s <= 1e-12:
        return 0.0
    xs = np.sort(x)
    n = len(xs)
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * xs)) / (n * s) - (n + 1.0) / n)


def _effective_genes(w: np.ndarray) -> float:
    p = np.abs(np.asarray(w, dtype=float).ravel())
    s = p.sum()
    if s <= 1e-12:
        return 0.0
    p = p / s
    return float(1.0 / np.sum(p * p))


def evaluate_single_run(fit_npz_path: Path, truth_npz_path: Path, status_path: Path):
    truth = np.load(truth_npz_path, allow_pickle=False)
    fit = np.load(fit_npz_path, allow_pickle=False)
    status = json.loads(status_path.read_text())

    pi_true = truth["pi_true"]
    pi_hat = fit["pi"]
    C = pi_true.shape[1]
    pi_corrs = [_safe_corr(pi_true[:, c], pi_hat[:, c]) for c in range(C)]
    pi_rmse = float(np.sqrt(np.mean((pi_true - pi_hat) ** 2)))

    t_types = truth["program_cell_type"]
    t_W = truth["loadings_true"]
    t_H = truth["h_true"]
    true_K = np.bincount(t_types, minlength=C)

    f_types = fit["program_cell_type"]
    f_W = fit["loadings"]
    f_H = fit["h_mean"]
    sel_K = np.bincount(f_types, minlength=C)

    # Match within each cell type using sign-invariant Hungarian matching on (|cos(w)| + |r(h)|)
    w_cos_single, h_corr_single = [], []
    w_cos_t2, h_corr_t2 = [], []
    w_cos_all, h_corr_all = [], []
    h_corr_low_pi, h_corr_high_pi = [], []
    top8_recall_all, top8_recall_t2 = [], []
    eff_genes_all, gini_all, neg_frac_all = [], [], []

    for c in range(C):
        t_idx = np.where(t_types == c)[0]
        f_idx = np.where(f_types == c)[0]
        if len(t_idx) == 0:
            continue
        q25 = np.quantile(pi_true[:, c], 0.25)
        q75 = np.quantile(pi_true[:, c], 0.75)
        low_mask = pi_true[:, c] <= q25
        high_mask = pi_true[:, c] >= q75

        if len(f_idx) == 0:
            for ti in t_idx:
                w_cos_all.append(0.0)
                h_corr_all.append(0.0)
                h_corr_low_pi.append(0.0)
                h_corr_high_pi.append(0.0)
                top8_recall_all.append(0.0)
                if c == 1:
                    w_cos_t2.append(0.0)
                    h_corr_t2.append(0.0)
                    top8_recall_t2.append(0.0)
                else:
                    w_cos_single.append(0.0)
                    h_corr_single.append(0.0)
            continue

        score_mat = np.zeros((len(t_idx), len(f_idx)))
        for i, ti in enumerate(t_idx):
            for j, fi in enumerate(f_idx):
                score_mat[i, j] = abs(_safe_cos(t_W[ti], f_W[fi])) + abs(
                    _safe_corr(t_H[ti], f_H[fi])
                )
        ri, ci = linear_sum_assignment(-score_mat)
        matched_t = set(ri.tolist())
        for i, j in zip(ri, ci):
            ti, fi = t_idx[i], f_idx[j]
            wc = abs(_safe_cos(t_W[ti], f_W[fi]))
            hc = abs(_safe_corr(t_H[ti], f_H[fi]))
            hc_low = abs(_safe_corr(t_H[ti, low_mask], f_H[fi, low_mask]))
            hc_high = abs(_safe_corr(t_H[ti, high_mask], f_H[fi, high_mask]))
            true_anchors = set(np.argsort(np.abs(t_W[ti]))[-8:].tolist())
            est_top8 = set(np.argsort(np.abs(f_W[fi]))[-8:].tolist())
            t8 = len(true_anchors & est_top8) / 8.0
            eg = _effective_genes(f_W[fi])
            gn = _gini(f_W[fi])
            nf = float(
                np.sum(np.maximum(-f_W[fi], 0.0))
                / max(float(np.sum(np.abs(f_W[fi]))), 1e-12)
            )
            w_cos_all.append(wc)
            h_corr_all.append(hc)
            h_corr_low_pi.append(hc_low)
            h_corr_high_pi.append(hc_high)
            top8_recall_all.append(t8)
            eff_genes_all.append(eg)
            gini_all.append(gn)
            neg_frac_all.append(nf)
            if c == 1:
                w_cos_t2.append(wc)
                h_corr_t2.append(hc)
                top8_recall_t2.append(t8)
            else:
                w_cos_single.append(wc)
                h_corr_single.append(hc)
        # Unmatched true programs count as 0 recovery
        for i in range(len(t_idx)):
            if i not in matched_t:
                w_cos_all.append(0.0)
                h_corr_all.append(0.0)
                h_corr_low_pi.append(0.0)
                h_corr_high_pi.append(0.0)
                top8_recall_all.append(0.0)
                if c == 1:
                    w_cos_t2.append(0.0)
                    h_corr_t2.append(0.0)
                    top8_recall_t2.append(0.0)
                else:
                    w_cos_single.append(0.0)
                    h_corr_single.append(0.0)

    # Combined Type-2 log-expression surface error: ||H_2 W_2 - H_2_true W_2_true||_F / ||H_2_true W_2_true||_F
    t2_t = np.where(t_types == 1)[0]
    t2_f = np.where(f_types == 1)[0]
    S_true = sum(t_H[i][:, None] * t_W[i][None, :] for i in t2_t)
    if len(t2_f) > 0:
        S_hat = sum(f_H[i][:, None] * f_W[i][None, :] for i in t2_f)
    else:
        S_hat = np.zeros_like(S_true)
    t2_surface_err = float(
        np.linalg.norm(S_hat - S_true, "fro")
        / max(float(np.linalg.norm(S_true, "fro")), 1e-12)
    )
    # Also spot-centered and double-centered surface error (invariant to constant offset / pi-shift)
    S_true_c = S_true - S_true.mean(axis=0, keepdims=True)
    S_hat_c = S_hat - S_hat.mean(axis=0, keepdims=True)
    t2_surface_err_centered = float(
        np.linalg.norm(S_hat_c - S_true_c, "fro")
        / max(float(np.linalg.norm(S_true_c, "fro")), 1e-12)
    )
    S_true_dc = S_true_c - S_true_c.mean(axis=1, keepdims=True)
    S_hat_dc = S_hat_c - S_hat_c.mean(axis=1, keepdims=True)
    t2_surface_err_dblcentered = float(
        np.linalg.norm(S_hat_dc - S_true_dc, "fro")
        / max(float(np.linalg.norm(S_true_dc, "fro")), 1e-12)
    )
    t2_surface_corr = _safe_corr(S_true_dc, S_hat_dc)

    return dict(
        seed=int(status["seed"]),
        kernel=status["kernel"],
        w_constraint=status["w_constraint"],
        automatic_rank=bool(status["automatic_rank"]),
        N=int(status["N"]),
        pi_corr=float(np.mean(pi_corrs)),
        pi_rmse=pi_rmse,
        w_abs_cos_all=float(np.mean(w_cos_all)),
        h_abs_corr_all=float(np.mean(h_corr_all)),
        w_abs_cos_single=float(np.mean(w_cos_single)) if w_cos_single else np.nan,
        h_abs_corr_single=float(np.mean(h_corr_single)) if h_corr_single else np.nan,
        w_abs_cos_type2=float(np.mean(w_cos_t2)) if w_cos_t2 else np.nan,
        h_abs_corr_type2=float(np.mean(h_corr_t2)) if h_corr_t2 else np.nan,
        h_abs_corr_low_pi=float(np.mean(h_corr_low_pi)),
        h_abs_corr_high_pi=float(np.mean(h_corr_high_pi)),
        type2_surface_rel_err=t2_surface_err,
        type2_surface_rel_err_centered=t2_surface_err_centered,
        type2_surface_rel_err_dblcentered=t2_surface_err_dblcentered,
        type2_surface_corr=t2_surface_corr,
        top8_anchor_recall=float(np.mean(top8_recall_all)),
        top8_anchor_recall_type2=float(np.mean(top8_recall_t2)) if top8_recall_t2 else np.nan,
        effective_genes=float(np.mean(eff_genes_all)) if eff_genes_all else np.nan,
        loading_gini=float(np.mean(gini_all)) if gini_all else np.nan,
        neg_weight_frac=float(np.mean(neg_frac_all)) if neg_frac_all else np.nan,
        exact_rank_match=bool(np.array_equal(sel_K, true_K)),
        null_type_fp=bool(sel_K[2] > 0),
        missed_programs=int(np.sum(np.maximum(true_K - sel_K, 0))),
        extra_programs=int(np.sum(np.maximum(sel_K - true_K, 0))),
        rank_l1_err=int(np.sum(np.abs(sel_K - true_K))),
        selected_ranks=",".join(map(str, sel_K.tolist())),
        true_ranks=",".join(map(str, true_K.tolist())),
        elapsed_seconds=float(status["elapsed_seconds"]),
        peak_vram_mb=float(status.get("peak_vram_mb", np.nan)),
    )


def cmd_evaluate(args):
    root = Path(args.root)
    runs = root / "runs"
    inputs = root / "inputs"
    out_summary = root / "summary"
    out_summary.mkdir(parents=True, exist_ok=True)

    rows = []

    def scan_dir(suite_name: str, regime_name: str, base_dir: Path, truth_fn):
        if not base_dir.exists():
            return
        for d in sorted(base_dir.iterdir()):
            if not d.is_dir():
                continue
            st = d / "experiment_status.json"
            fn = d / "final.npz"
            if not st.exists() or not fn.exists():
                continue
            status = json.loads(st.read_text())
            if status.get("phase") != "finished":
                continue
            method_name = d.name.rsplit("_seed", 1)[0]
            seed = int(status["seed"])
            truth_path = truth_fn(seed)
            rec = evaluate_single_run(fn, truth_path, st)
            rec["suite"] = suite_name
            rec["regime"] = regime_name
            rec["method"] = method_name
            rows.append(rec)

    # Ablation 2 fixed & auto
    for suite_name in ["ablation2_fixed", "ablation2_auto"]:
        for reg in ["L24000_eps015", "L12000_eps015", "L6000_eps015", "L24000_eps030"]:
            scan_dir(
                suite_name,
                reg,
                runs / suite_name / reg,
                lambda s, r=reg: inputs / r / f"input_{s}" / "evaluation_only.npz",
            )

    # Ablation 2 scalability
    for side in SCALABILITY_SIDES:
        n_spots = side * side
        scan_dir(
            "ablation2_scalability",
            f"N{n_spots}",
            runs / "ablation2_scalability" / f"N{n_spots}",
            lambda s, n=n_spots: inputs / "scalability" / f"N{n}_seed{s}" / "evaluation_only.npz",
        )

    # Ablation 1a fixed & auto (also include paired MMF-NystromGP from ablation2_*/L24000_eps015 as MMF)
    for suite_name, paired_a2 in [
        ("ablation1a_fixed", "ablation2_fixed"),
        ("ablation1a_auto", "ablation2_auto"),
    ]:
        scan_dir(
            suite_name,
            "L24000_eps015",
            runs / suite_name,
            lambda s: inputs / "L24000_eps015" / f"input_{s}" / "evaluation_only.npz",
        )
        # Add paired MMF (simplex, nystrom) rows from ablation2_*/L24000_eps015
        a2_dir = runs / paired_a2 / "L24000_eps015"
        if a2_dir.exists():
            for d in sorted(a2_dir.iterdir()):
                if not d.is_dir() or not d.name.startswith("MMF-NystromGP_seed"):
                    continue
                st = d / "experiment_status.json"
                fn = d / "final.npz"
                if not st.exists() or not fn.exists():
                    continue
                status = json.loads(st.read_text())
                if status.get("phase") != "finished":
                    continue
                seed = int(status["seed"])
                rec = evaluate_single_run(
                    fn,
                    inputs / "L24000_eps015" / f"input_{seed}" / "evaluation_only.npz",
                    st,
                )
                rec["suite"] = suite_name
                rec["regime"] = "L24000_eps015"
                rec["method"] = "MMF"
                rows.append(rec)

    # Ablation 1b fixed & auto
    for suite_name in ["ablation1b_fixed", "ablation1b_auto"]:
        scan_dir(
            suite_name,
            "rotational_k3",
            runs / suite_name,
            lambda s: inputs / "rotational_k3" / f"input_{s}" / "evaluation_only.npz",
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_summary / "ablation_replicates.csv", index=False)

    if len(df) == 0:
        print("No completed runs found yet.", flush=True)
        return

    num_cols = [
        "pi_corr",
        "pi_rmse",
        "w_abs_cos_all",
        "h_abs_corr_all",
        "w_abs_cos_single",
        "h_abs_corr_single",
        "w_abs_cos_type2",
        "h_abs_corr_type2",
        "h_abs_corr_low_pi",
        "h_abs_corr_high_pi",
        "type2_surface_rel_err",
        "type2_surface_rel_err_centered",
        "type2_surface_rel_err_dblcentered",
        "type2_surface_corr",
        "top8_anchor_recall",
        "top8_anchor_recall_type2",
        "effective_genes",
        "loading_gini",
        "neg_weight_frac",
        "exact_rank_match",
        "null_type_fp",
        "missed_programs",
        "extra_programs",
        "rank_l1_err",
        "elapsed_seconds",
        "peak_vram_mb",
    ]
    agg_rows = []
    for (suite, regime, method), grp in df.groupby(["suite", "regime", "method"]):
        entry = dict(suite=suite, regime=regime, method=method, n_replicates=int(len(grp)))
        for col in num_cols:
            vals = grp[col].astype(float).dropna()
            entry[f"{col}_mean"] = float(vals.mean()) if len(vals) else np.nan
            entry[f"{col}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            entry[f"{col}_median"] = float(vals.median()) if len(vals) else np.nan
        agg_rows.append(entry)
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_summary / "ablation_summary.csv", index=False)
    write_json(out_summary / "ablation_summary.json", agg_rows)
    print(f"Evaluated {len(df)} runs across {len(agg_rows)} groups -> {out_summary}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-data")
    p_prep.add_argument("--root", type=Path, default=DEFAULT_OUT_ROOT)
    p_prep.add_argument("--primary50-inputs", type=Path, default=None, help="Optional existing primary50 inputs directory")

    p_one = sub.add_parser("run-one")
    p_one.add_argument("--input", type=Path, required=True)
    p_one.add_argument("--output", type=Path, required=True)
    p_one.add_argument("--seed", type=int, required=True)
    p_one.add_argument("--device", default="cuda:5")
    p_one.add_argument("--kernel", choices=["nystrom", "identity", "full"], default="nystrom")
    p_one.add_argument("--w-constraint", choices=["simplex", "unconstrained_l2"], default="simplex")
    p_one.add_argument("--fixed-ranks", default=None)
    p_one.add_argument("--threshold", type=float, default=0.065)
    p_one.add_argument("--k-max", type=int, default=3)
    p_one.add_argument("--lengthscale", type=float, default=0.2)
    p_one.add_argument("--landmarks", type=int, default=48)
    p_one.add_argument("--particles", type=int, default=8)
    p_one.add_argument("--max-cycles", type=int, default=6000)
    p_one.add_argument("--budget", type=float, default=7200)

    p_batch = sub.add_parser("run-batch")
    p_batch.add_argument("--root", type=Path, default=DEFAULT_OUT_ROOT)
    p_batch.add_argument(
        "--suite",
        choices=[
            "ablation2_fixed",
            "ablation2_auto",
            "ablation2_scalability",
            "ablation1a_fixed",
            "ablation1a_auto",
            "ablation1b_fixed",
            "ablation1b_auto",
        ],
        required=True,
    )
    p_batch.add_argument("--gpus", default="5,6,7")
    p_batch.add_argument("--per-gpu", type=int, default=4)
    p_batch.add_argument("--shard", default=None, help="Optional i/m shard (0-indexed)")
    p_batch.add_argument("--limit", type=int, default=None)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--root", type=Path, default=DEFAULT_OUT_ROOT)

    args = p.parse_args()
    if args.cmd == "prepare-data":
        cmd_prepare_data(args)
    elif args.cmd == "run-one":
        cmd_run_one(args)
    elif args.cmd == "run-batch":
        cmd_run_batch(args)
    elif args.cmd == "evaluate":
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
