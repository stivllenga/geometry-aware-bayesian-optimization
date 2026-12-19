# The Geometry of Discovery: How Molecular Coordinates Shape Bayesian Optimization
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25418050.svg)](https://doi.org/10.5281/zenodo.25418050)
 
**Reproducibility package v1.1.0** — See [the audit guide](AUDIT.md) for provenance, testing and limitations.
See [data attribution](ATTRIBUTION.md) and [matrix checksums](MATRIX_SHA256SUMS). Run `sha256sum -c MATRIX_SHA256SUMS` in the unpacked project directory.

[![Research data checks](https://github.com/stivllenga/geometry-aware-bayesian-optimization/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/stivllenga/geometry-aware-bayesian-optimization/actions/workflows/tests.yml)

<p align="center">
  <img src="figure/fig_1.png" width="800" alt="Comparison of molecular geometry provenance in Bayesian optimization" />
</p>

All four experimental matrices match the Git blob IDs recorded for commit `f4416591`. See [the verification record](MATRIX_GIT_BLOBS.txt).

## Welcome! 👋

This repository accompanies **The Geometry of Discovery: How Molecular Coordinates Shape Bayesian Optimization**. It contains the Python code, prepared inputs, and results used to study how the choice of molecular coordinates affects Bayesian optimization (BO).

We compare two sources of molecular geometry—**SMILES-derived conformers** and **DFT-optimized structures**—using two molecular representations:

- **3D:** Coulomb matrices constructed from atomic numbers and interatomic distances.
- **4D:** GFN2-xTB-derived matrices based on atomic charges and Wiberg bond orders.

The experiments search for molecules with small HOMO–LUMO gaps in a fixed set of **9,969 PCQM4Mv2 molecules**.

## ❓ Why This Project?

Molecular representations are usually discussed in terms of what information they encode. Less attention is paid to where their underlying coordinates come from. A molecular descriptor constructed from a generated conformer is not necessarily the same descriptor obtained from a DFT-optimized geometry; even when both describe the same molecule.

This study asks a simple question: **does changing the molecular geometry change which molecules Bayesian optimization discovers?**

To answer it, we compare SMILES-derived and DFT-optimized coordinates *within* each representation family. Both searches start from the same molecules, use the same optimization settings, and draw candidates from the same molecular pool. This lets us examine changes in search performance without confusing geometry provenance with the choice between 3D and 4D descriptors.

## 🔧 Installation

Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/stivllenga/geometry-aware-bayesian-optimization.git
cd geometry-aware-bayesian-optimization
python -m pip install -r requirements.txt
```

The code was developed in a Python 3.11 environment. The main analysis uses NumPy, pandas, SciPy, and Matplotlib; the BO implementation uses PyTorch, GPyTorch, and BoTorch. Regenerating the molecular representations also requires RDKit and the xTB Python interface. Depending on your platform, the latter may be easier to install through conda-forge.

## 📁 Repository Structure

```text
codes/
├── representation_generation/   # 3D and 4D molecular descriptors
├── bayesian_optimization/       # Gaussian-process BO and input checks
└── data_analysis/
    ├── paper_figures/          # Manuscript figures and tables
    └── supporting_information/ # Additional analyses by topic

data/
├── processed/                  # Ordered molecular pool and target values
├── initial_designs/            # 60 shared starting designs
└── representations/            # Four benchmark descriptor files (see note below)

results/
├── summary_all_runs.csv
├── history_all_runs.csv
├── selected_trajectories_all_runs.csv
├── fit_diagnostics_all_runs.csv
├── run_configurations_all_runs.csv
└── analysis/                   # Reproduced figures and summary tables

requirements.txt
```

The README files within `codes/` describe the individual scripts and their inputs.

## 🚀 How to Use

### Reproduce the paper figures and tables

The compact BO results are provided in `results/`, so you can reproduce the main analysis **without rerunning Bayesian optimization**. From the repository root, run:

```bash
python codes/data_analysis/paper_figures/01_prepare_paper_metrics.py
python codes/data_analysis/paper_figures/02_make_paper_figures.py
```

The scripts write their tables and figures to `results/analysis/paper_figures/`. The analyses include normalized discovery and candidate-rank scores, enrichment among the lowest-gap molecules, and practical measures such as the number of successful acquisitions and time to discovery.

Additional work on convergence, descriptor sensitivity, chemical families, matched random-search controls, and representative molecular structures is organized in [`codes/data_analysis/supporting_information/`](codes/data_analysis/supporting_information/README.md).

### Run a Bayesian optimization experiment

The study considers **four representations**, **six initial sample sizes** (20, 100, 300, 500, 800, and 1,000), and **ten matched initial designs** at each size: **240 planned BO runs** in total. Each run uses an isotropic Matérn-5/2 Gaussian process, Log Expected Improvement for minimization, and **100 sequential acquisitions**.

Check the four included matrices and run an example experiment:

```bash
python codes/bayesian_optimization/validate_inputs.py

python codes/bayesian_optimization/run_bo100_geometry.py \
    --representation 3d_dft \
    --n-initial 20 \
    --design-id 2
```

The BO script uses the shared designs in `data/initial_designs/`, so each SMILES-versus-DFT comparison begins with the same initial molecules. See [`codes/bayesian_optimization/README.md`](codes/bayesian_optimization/README.md) for details.

## 📊 Results

The five combined CSV files in `results/` contain run summaries, acquisition histories, selected molecules, GP fitting diagnostics, and recorded configurations. They are intended to make the study easier to inspect without downloading thousands of individual checkpoint files.

The matched analysis includes **113 completed SMILES/DFT pairs**. Incomplete runs are not treated as completed observations.

The figure shown above is a reproducible analysis output; final manuscript figure numbering and artwork may differ.

## 🧬 Molecular Data

The ordered benchmark is stored in `data/processed/pcqm4mv2_benchmark_final.csv`, and the 60 shared initial designs are in `data/initial_designs/`.

The BO code expects four descriptor archives in `data/representations/`:

```text
3d_smiles_benchmark.npz
3d_dft_benchmark.npz
4d_smiles_benchmark.npz
4d_dft_benchmark.npz
```

The four historical arrays are included. Read AUDIT.md before regenerating any data.

## Contact

For questions about the code or data, contact **s.llenga@imperial.ac.uk**.

## Citation

If you use this repository in your research, please cite the accompanying paper:

**The Geometry of Discovery: How Molecular Coordinates Shape Bayesian Optimization.**

Publication details and a DOI will be added when available.
