# Compact Bayesian Optimization Results

Isotropic Matérn-5/2 Gaussian-process Bayesian optimization for PCQM4Mv2 HOMO-LUMO gap minimisation.

The dataset covers four molecular representations, six initial sample sizes, and ten designs per size (240 planned experiments).

## Files

- `summary_all_runs`: final metrics and run status.
- `history_all_runs`: optimization histories and scalar GP hyperparameters.
- `selected_trajectories_all_runs`: initial and BO-selected molecules in sequence.
- `fit_diagnostics_all_runs`: GP fitting diagnostics.
- `run_configurations_all_runs`: experimental settings and recorded software versions.

Files are CSV, or gzip-compressed CSV (`.csv.gz`) when larger than 20 MiB.

Incomplete and missing experiments are identified rather than treated as completed runs.

Full per-run checkpoints and large hyperparameter NPZ archives are intentionally excluded. Original HPC results should be retained separately.
