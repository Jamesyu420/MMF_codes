# Mixture Matrix Factorization (MMF)

This repository contains the software and analysis code for **Mixture Matrix Factorization (MMF)**, a reference-guided statistical model for identifying cell-type-specific spatial gene programs from spatial transcriptomic data.

## Overview

MMF models spatial gene expression counts as a reference-guided mixture of cell types with nonnegative simplex gene loadings, Gaussian-process spatial program activities, shared observation noise, and empirical-Bayes backfitting for automatic per-type rank selection.

## Repository structure

```text
├── MMF                 # Core Pyro SVI model, backfitting, rank selection, package setup
├── Simulation          # Synthetic benchmarks, ablations, MacSGP comparisons, Figs 1–3 & S1–S7, Table S1
├── Mouse_brain         # Mouse brain Visium preprocessing, MMF/MacSGP/global fits, Figs 4–6 & S8–S12, Tables 1 & S2–S3
├── Colorectal_cancer   # SPATCH CRC Visium HD & serial Xenium preprocessing, fitting, and Fig 7
├── utils               # Shared metrics, sign-invariant matching, and baseline adapters (RCTD, STAMP, SpiceMix, NMF, MacSGP)
├── .gitignore
└── README.md
```

## Installation

Install the core MMF package and Python dependencies:

```bash
pip install -r MMF/requirements.txt
pip install -e ./MMF
```

### Optional comparator dependencies

- **STAMP and SpiceMix**: Fetch pinned repositories with `python MMF/setup_baselines.py --output <vendor_dir>`.
- **RCTD**: Requires R with the `spacexr` and `Matrix` packages (`utils/baselines/run_rctd.R`).
- **MacSGP**: Run `utils/baselines/run_macsgp.py` using the Python interpreter in your MacSGP environment (or set `MACSGP_PYTHON=/path/to/macsgp/python` and `MACSGP_REPO=/path/to/MacSGP`).

> Tip: For reproducible multi-GPU runs on Linux, set `OPENBLAS_NUM_THREADS=1` and pass `-B` to Python (`OPENBLAS_NUM_THREADS=1 python -B ...`).

---

## Reproducing Paper Experiments

### 1. Primary 50-Replicate Simulation Benchmark (Main Sec. 3.1; Figs. 1a–c, 2, 3; Supp. App. B.1, Figs. S1–S4)

Generate the 50 paired primary-gradient datasets (seeds `2026102901`–`2026102950`, $N=400$, $G=250$, $C=5$, true ranks $(1,2,0,1,1)$) and fit MMF ($\tau=0.09$, $K_{\max}=3$), MacSGP ($K_{\max}=8$), RCTD, STAMP, SpiceMix, and NMF:

```bash
# Paired MMF (tau=0.09, K_max=3) and MacSGP (K_max=8) fits for primary_gradient
python -B Simulation/run_paired_4regimes.py all \
  --regimes primary_gradient \
  --work outputs/sim_rank_paired_4regimes \
  --macsgp-python "$MACSGP_PYTHON"

# Global & deconvolution baselines (RCTD, STAMP, SpiceMix, NMF) on the same inputs
python -B Simulation/prepare_suite.py --stage primary50 --output outputs/primary50_baselines \
  --vendor <vendor_dir> --rscript <Rscript> --rlib <R_lib> --methods RCTD STAMP SpiceMix NMF
python -B Simulation/run_catalog.py --catalog outputs/primary50_baselines/catalog.json --execute

# Unified 1-to-1 Hungarian rescoring across all 6 methods
python -B Simulation/rescore_primary50.py \
  --mmf-dir <mmf_tau009_dir> \
  --baselines-dir <baselines_dir> \
  --truth-macsgp-dir <truth_and_macsgp_dir> \
  --paired4-csv outputs/sim_rank_paired_4regimes/summary/per_dataset_metrics.csv \
  --output-dir outputs/rescore_primary50

# Main Figures 1–3 and Supplementary Figures S1–S4
python -B Simulation/plot_main_figs_1_2_3.py \
  --rescore-dir outputs/rescore_primary50 \
  --raw-fits-dir <raw_fits_dir> \
  --scalability-csv <scalability_runtime_csv> \
  --output-dir outputs/figures

python -B Simulation/plot_supp_figs_s1_s4.py \
  --rescore-dir outputs/rescore_primary50 \
  --raw-fits-dir <raw_fits_dir> \
  --paired4-csv outputs/sim_rank_paired_4regimes/summary/per_dataset_metrics.csv \
  --runtime-csv <baseline_runtime_csv> \
  --output-dir outputs/figures
```

### 2. Scalability Runtime Benchmark ($N=400 \to 40{,}000$; Main Sec. 3.1, Fig. 1d)

```bash
# Single-seed (2026102901) scaling curve for MMF, STAMP, SpiceMix, NMF
python -B Simulation/scalability.py --output outputs/scalability --vendor <vendor_dir> --execute
# For N=40,000, MMF uses Simulation/fit_scalability.py with --threshold 0.065 --rho 0.70
# For MacSGP scaling (historical cap-3 timing configuration):
"$MACSGP_PYTHON" -B utils/baselines/run_macsgp.py \
  --input <fit_input_npz> --output outputs/scalability/macsgp_<N> \
  --mode auto_k_sync --k-max 3 --stab-thresh 0.5 --rel-gain-thresh 0 --seed 2026102901
```

### 3. Four-Regime Automatic Rank-Selection Comparison & Cap-3 Sensitivity (Main Sec. 3.2; Supp. App. B.2, Figs. S5–S6)

Evaluates MMF ($\tau=0.09$, $K_{\max}=3$) vs. MacSGP ($K_{\max}=8$) across $n=50$ paired datasets in each of four regimes (`primary_gradient`, `weak_signal`, `localized_hotspot`, `pure_null`; 200 datasets / 400 fits total):

```bash
python -B Simulation/run_paired_4regimes.py all \
  --work outputs/sim_rank_paired_4regimes \
  --macsgp-python "$MACSGP_PYTHON" \
  --gpu-slots 0:2,1:2,2:2,3:2

python -B Simulation/plot_fig_s5_4regimes.py \
  --paired4-csv outputs/sim_rank_paired_4regimes/summary/per_dataset_metrics.csv \
  --regime-summary-csv outputs/sim_rank_paired_4regimes/summary/regime_summary.csv \
  --output outputs/figures/FigS5_rank_selection_4regimes.pdf

python -B Simulation/plot_fig_s6_paired_recovery.py \
  --paired4-csv outputs/sim_rank_paired_4regimes/summary/per_dataset_metrics.csv \
  --output outputs/figures/FigS6_paired_recovery.pdf

# Common-ceiling (K_max=3) sensitivity check on first 12 primary-gradient seeds
python -B Simulation/run_cap3_sensitivity.py all \
  --work outputs/cap3_sensitivity \
  --macsgp-python "$MACSGP_PYTHON" \
  --gpus 0 --workers-per-gpu 4
```

### 4. Loading-Constraint Ablation: Simplex vs. Signed Unit-$\ell_2$ (Main Sec. 3.2 & 5; Supp. App. B.3, Table S1)

```bash
# Panel A: Co-directional truth (K=(1,2,0,1,1), n=20 paired seeds)
python -B Simulation/run_ablations_w_gp.py prepare-data --root outputs/sim_ablations
python -B Simulation/run_item4_w_ablation.py run-batch --root outputs/sim_ablations --regime k2 --gpus 0,1,2
python -B Simulation/evaluate_audit_ablations.py --root outputs/sim_ablations

# Panel B: Bidirectional opposing-sign truth (n=20 paired seeds 2026120401..2026120420)
python -B Simulation/run_bidirectional_rank2.py \
  --output outputs/bidirectional_rank2 \
  --gpus 0,1,2,3
```

### 5. Gaussian-Process Spatial Prior Ablation (Main Sec. 3.2; Supp. App. B.4, Fig. S7)

```bash
python -B Simulation/run_ablations_w_gp.py prepare-data --root outputs/sim_ablations
python -B Simulation/run_ablations_w_gp.py run-batch --root outputs/sim_ablations --suite ablation2_fixed --gpus 0,1,2
python -B Simulation/run_ablations_w_gp.py run-batch --root outputs/sim_ablations --suite ablation2_auto --gpus 0,1,2
python -B Simulation/evaluate_audit_ablations.py --root outputs/sim_ablations

python -B Simulation/plot_fig_s7_ablation_gp.py \
  --gp-csv outputs/sim_ablations/summary/item5_gp_replicates.csv \
  --ablation-fits-dir outputs/sim_ablations \
  --output outputs/figures/FigS7_ablation_GP.pdf
```

### 6. Mouse Brain Visium Analysis: MMF & Global Baselines (Main Sec. 4.1, Figs. 4–6; Supp. App. C.1, Figs. S8–S9)

```bash
# Preprocess two Visium sections with E-MTAB-11115 snRNA-seq reference (2,359-gene panel)
python -B Mouse_brain/preprocess.py --raw <raw_visium_dir> --reference <ref_dir> --output outputs/mouse_brain/inputs

# Fit MMF on Visium_1 and Visium_2
python -B Mouse_brain/run_section.py --section Visium_1 \
  --input outputs/mouse_brain/inputs/Visium_1.npz --output outputs/mouse_brain/mmf/Visium_1
python -B Mouse_brain/run_section.py --section Visium_2 \
  --input outputs/mouse_brain/inputs/Visium_2.npz --output outputs/mouse_brain/mmf/Visium_2

# Matched 2,359-gene global baselines (STAMP, SpiceMix, NMF) and Main Figs. 4–6
python -B Mouse_brain/run_baselines.py --inputs outputs/mouse_brain/inputs \
  --output outputs/mouse_brain/baselines --vendor <vendor_dir>
python -B Mouse_brain/export_source.py --inputs outputs/mouse_brain/inputs \
  --results outputs/mouse_brain/mmf --output outputs/mouse_brain/source
python -B Mouse_brain/plot_figures.py --data outputs/mouse_brain/source \
  --baselines outputs/mouse_brain/baselines --output outputs/figures

# Supplementary Figures S8 and S9
python -B Mouse_brain/plot_head2head.py \
  --mmf-dir outputs/mouse_brain/mmf --output-dir outputs/figures --figs s8 s9
```

### 7. Mouse Brain Head-to-Head: MMF vs. MacSGP (Main Sec. 4.1, Table 1; Supp. App. C.2, Tables S2–S3, Figs. S10–S12)

```bash
# Fit MacSGP (published K_max=8; use --k-max 3 for Appendix C.2 cap-3 sensitivity)
python -B Mouse_brain/run_macsgp_head2head.py --section Visium_1 \
  --data-dir outputs/mouse_brain/inputs --output-dir outputs/mouse_brain/macsgp \
  --macsgp-python "$MACSGP_PYTHON" --k-max 8
python -B Mouse_brain/run_macsgp_head2head.py --section Visium_2 \
  --data-dir outputs/mouse_brain/inputs --output-dir outputs/mouse_brain/macsgp \
  --macsgp-python "$MACSGP_PYTHON" --k-max 8

# Evaluate tables (Table 1, Tables S2–S3, covariance Frobenius cosines) and export aligned glial maps
python -B Mouse_brain/evaluate_head2head.py \
  --mmf-dir outputs/mouse_brain/mmf \
  --macsgp-dir outputs/mouse_brain/macsgp \
  --data-dir outputs/mouse_brain/inputs \
  --out-dir outputs/mouse_brain/summary

python -B Mouse_brain/extract_brain.py \
  --inputs outputs/mouse_brain/inputs \
  --mmf outputs/mouse_brain/mmf \
  --macsgp outputs/mouse_brain/macsgp \
  --output outputs/mouse_brain/extracted

# Supplementary Figures S10, S11, and S12
python -B Mouse_brain/plot_fig_s10_rank_comparison.py \
  --rank-csv outputs/mouse_brain/summary/rank_comparison.csv \
  --output outputs/figures/FigS10_brain_head2head_summary.pdf

python -B Mouse_brain/plot_head2head.py \
  --maps-dir outputs/mouse_brain/extracted \
  --summary-dir outputs/mouse_brain/summary \
  --output-dir outputs/figures --figs s11 s12
```

### 8. Colorectal Cancer Visium HD & Serial Xenium Analysis (Main Sec. 4.2, Fig. 7)

Prepare the SPATCH colorectal adenocarcinoma reference, 1,343-gene Visium HD ($32\,\mu\text{m}$ bins) panel, RCTD deconvolution plug-ins, and epithelial Xenium cohort, then fit and plot Figure 7:

```bash
# 1. Preparation (see --help on each script for raw SPATCH paths)
python -B Colorectal_cancer/prepare_reference.py --help
python -B Colorectal_cancer/prepare_panel.py --help
python -B Colorectal_cancer/prepare_hd_rctd.py --help
python -B Colorectal_cancer/prepare_xenium.py --help

# 2. MMF fitting (Visium HD fixed-proportion/effects & Xenium epithelial)
python -B Colorectal_cancer/run_hd.py --input <hd_input_npz> --effects <hd_effects_npz> --output outputs/crc/hd
python -B Colorectal_cancer/run_xenium.py --input <xenium_input_npz> --output outputs/crc/xenium

# 3. Marker extraction, export, and Figure 7 rendering
python -B Colorectal_cancer/extract_markers.py --help
python -B Colorectal_cancer/aggregate_markers.py --help
python -B Colorectal_cancer/export_fit.py --kind HD --help
python -B Colorectal_cancer/plot_figure7.py --data <crc_figure_source_dir> --output outputs/figures
```

## Contact

If you have any questions, please contact [Prof. Xianghong Hu](mailto:huxh@szu.edu.cn) and [Baichen Yu](mailto:baichen.yu@stu.pku.edu.cn).
