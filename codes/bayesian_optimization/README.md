# Bayesian optimization

`run_bo100_geometry.py` performs one sequential BO trajectory on the final 9,969-molecule PCQM4Mv2 pool. The script uses one of four precomputed geometry-dependent descriptors, an isotropic Matérn-5/2 GP, and Log Expected Improvement for **HOMO–LUMO gap minimisation**.

## Inputs

The repository root must contain:

```text
data/
├── processed/pcqm4mv2_benchmark_final.csv
├── representations/
│   ├── 3d_smiles_benchmark.npz
│   ├── 3d_dft_benchmark.npz
│   ├── 4d_smiles_benchmark.npz
│   └── 4d_dft_benchmark.npz
└── initial_designs/
    ├── ninit_0020/design_000.npz ... design_009.npz
    ├── ninit_0100/
    ├── ninit_0300/
    ├── ninit_0500/
    ├── ninit_0800/
    └── ninit_1000/
```

Representation files must contain `X` (9,969 rows) and `ids` aligned to the CSV `pool_index`. Each design contains `indices` (zero-based rows); optional `ids` and `y` are checked against the benchmark CSV. **No `status.json` is required for the shared initial designs.** Run `validate_inputs.py` before BO to check all inputs.

## Paper settings

Four representations × six starting sizes (20, 100, 300, 500, 800, 1,000) × ten matched designs = **240 planned runs**. Every trajectory has 100 acquisitions, a GP refit after each acquisition, and LogEI evaluated over all available candidates in batches of 500. These are the script's defaults.

The model removes constant features, applies a frozen candidate-pool min–max descriptor scaling and a frozen initial-observation target standardisation, and warm-starts subsequent GP fits. The first GP fit uses three isotropic length-scale initialisations. Optimization hyperparameters and acquisition history are written with each run.

## Run a single trajectory

From the repository root, after installing the project's dependencies and providing the benchmark arrays:

```bash
python codes/bayesian_optimization/validate_inputs.py
python codes/bayesian_optimization/run_bo100_geometry.py \
  --representation 3d_dft --n-initial 20 --design-id 2
```

Optional `--project-root`, `--representations-root`, `--metadata-path`, `--initial-design-root`, and `--output-root` arguments override input or output locations. `--overwrite` **deletes an existing run's output** and restarts it; the program does not resume partial runs.

## Outputs

New individual runs default to:

```text
results/bo_isotropic_m52/by_target/homolumogap/ei/minimize/
    <representation>/matern52/ninit_<NNNN>/design_<DDD>/
```

Each run produces `history.csv`, `selected_trajectory.npz`, `status.json`, `summary.csv`, `summary.json`, `fit_diagnostics.json`, `config.json`, and `hyperparameters/refit_*.npz`. The repository's already-exported compact results are the separate `results/*_all_runs.csv` files. Use `codes/data_analysis/export_compact_results.py` to reconstruct those five compact tables from a complete raw-results tree.

Results cannot be reproduced until the actual descriptor archives are supplied. In the uploaded repository ZIP the `data/representations/` files contained no descriptor arrays; this package replaces those invalid placeholders with an explanatory README.
