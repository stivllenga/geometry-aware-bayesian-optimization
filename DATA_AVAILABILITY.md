# Data availability and provenance

This repository contains data and saved results associated with *The Geometry of Discovery: How Molecular Coordinates Shape Bayesian Optimization*. The benchmark is based on PCQM4Mv2, and the study uses a final, ordered set of **9,969 molecules**.

The project compares two geometry sources—SMILES-derived conformers and DFT-optimised geometries—within each of two representation families: 3D Coulomb matrices and GFN2-xTB-based 4D descriptors.

## Processed molecular benchmark

`data/processed/pcqm4mv2_benchmark_final.csv` is the ordered benchmark table. It includes `pool_index`, `dataset_index`, `smiles`, `homolumogap`, and additional indices retained to trace molecules through preprocessing.

`pool_index` defines the order used by the descriptor arrays and BO initial designs. It should not be confused with the original PCQM4Mv2 dataset row index.

## Molecular representations

The following four aligned inputs are included:

| File | Representation | Coordinate source |
| --- | --- | --- |
| `data/representations/3d_smiles_benchmark.npz` | 3D Coulomb matrix | SMILES-derived, force-field-optimised geometry |
| `data/representations/3d_dft_benchmark.npz` | 3D Coulomb matrix | DFT-optimised geometry |
| `data/representations/4d_smiles_benchmark.npz` | 4D xTB-derived matrix | SMILES-derived geometry |
| `data/representations/4d_dft_benchmark.npz` | 4D xTB-derived matrix | DFT-optimised geometry |

Each final benchmark file contains a descriptor matrix `X` with **9,969 rows** and **1,431 padded features**, together with molecule `ids` aligned to the benchmark CSV. These files are required to rerun Bayesian optimization and to run descriptor-space analyses.

See MATRIX_SHA256SUMS for file hashes. The hashes identify the original CX3 files independently of their filenames.

## Shared initial designs

`data/initial_designs/` contains **60 shared designs**: ten designs at each initial sample size of 20, 100, 300, 500, 800, and 1,000. Files follow this pattern:

```text
data/initial_designs/ninit_0020/design_000.npz
```

The `indices` array contains zero-based positions in the final benchmark pool. The same designs are used for all four representation variants to support matched comparisons. Where stored, `ids` and `y` provide additional alignment checks; some stored target values have lower floating-point precision than the final CSV.

## Bayesian optimization results

The `results/` directory contains five compact tables:

| File | Contents |
| --- | --- |
| `summary_all_runs.csv` | Per-run outcomes and completion status |
| `history_all_runs.csv` | Sequential BO histories and regret trajectories |
| `selected_trajectories_all_runs.csv` | Initial molecules and BO-selected molecules in order |
| `fit_diagnostics_all_runs.csv` | GP fit information and optimizer diagnostics |
| `run_configurations_all_runs.csv` | Recorded experimental settings and software versions |

The experimental design comprises four representations, six initial sample sizes and ten designs (240 planned runs). A saved run that is incomplete is not used as a complete 100-acquisition trajectory in the paired analysis. The raw per-run HPC outputs, including GP checkpoint archives, are intentionally omitted from the compact GitHub export.

The analysis scripts write derived figures and tables to `results/analysis/`.

## Original source data and redistribution

The PCQM4Mv2 subset and supplied DFT geometries come from the Open Graph Benchmark under CC BY 4.0. See [attribution and changes](ATTRIBUTION.md). The complete upstream database and split files are available from OGB. The archive includes the sampled pool, intermediate geometries and four experimental matrices. See [audit guide](AUDIT.md) for the limits of fresh regeneration.
