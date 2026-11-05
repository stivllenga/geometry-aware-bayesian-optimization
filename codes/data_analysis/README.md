# Data analysis

The analysis code is split into two parts. `paper_figures/` reconstructs the performance metrics and figure data used in the manuscript. `supporting_information/` contains the additional checks and chemical interpretation analyses.

Both sections read the data already stored in `data/` and the five compact tables in `results/`. Neither section reruns the Bayesian optimization campaigns. Output is written to `results/analysis/`, not alongside the scripts.

## Main-paper analysis

From the repository root:

```bash
python codes/data_analysis/paper_figures/01_prepare_paper_metrics.py
python codes/data_analysis/paper_figures/02_make_paper_figures.py
```

This produces the per-run discovery metrics, 113 matched geometry comparisons for the current results snapshot, summary tables and publication-format plots. See [`paper_figures/README.md`](paper_figures/README.md) for the metric definitions.

## Supporting information

| Folder | What it covers |
| --- | --- |
| `01_bo_robustness/` | Convergence, GP fitting diagnostics, incomplete runs |
| `02_descriptor_sensitivity/` | SMILES/DFT changes in descriptor space; requires the four `.npz` arrays |
| `03_chemical_space/` | Chemical families, scaffolds, radical labels, optional UMAP plots |
| `04_random_controls/` | Random search from each matched initial design |
| `05_structure_examples/` | Example low-gap molecules discovered in one geometry branch |
| `00_data_export/` | Rebuild the five compact CSVs from raw HPC run directories |

The supporting analyses can be run separately. The chemistry scripts use RDKit; the optional UMAP script also needs `umap-learn`. See [`supporting_information/README.md`](supporting_information/README.md) for commands and caveats.

The numbers in the repository reflect the saved snapshot. An incomplete experiment is never treated as a completed 100-acquisition trajectory. Comparisons are paired by descriptor type, initial sample size and design ID.
