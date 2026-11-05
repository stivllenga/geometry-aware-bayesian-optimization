# Main-paper figures and analysis

These scripts reconstruct the study's geometry-provenance comparisons using the published benchmark and saved BO selections. The question is whether **replacing SMILES-derived coordinates with DFT-optimised coordinates** changes search performance. The replacement is assessed separately for 3D Coulomb matrices and 4D xTB-derived descriptors; these are not presented as a head-to-head 3D-versus-4D benchmark.

## Run

From the repository root:

```bash
python codes/data_analysis/paper_figures/01_prepare_paper_metrics.py
python codes/data_analysis/paper_figures/02_make_paper_figures.py
```

Outputs go to `results/analysis/paper_figures/`.

The first script writes `run_metrics.csv`, `matched_design_metrics.csv`, `table_1_absolute_performance.csv`, `table_2_paired_effects.csv` and `acquisition_hit_flags.csv`. The second creates three figures in PDF and PNG format:

- `geometry_gain_discovery_and_rank`: paired changes in the normalised discovery and rank scores.
- `geometry_gain_practical_discovery`: paired changes in top-500 hit count and restricted discovery times.
- `top500_hit_gain_median_iqr`: median change in top-500 acquisitions with the interquartile range.

These are reproducible plots of the manuscript analyses. Figure numbers, captions and final artwork dimensions should be checked against the submitted manuscript before using them as replacements for production figures.

## Metric definitions

**Top-500 hits:** The 500 molecules with the lowest HOMO–LUMO gaps in the fixed 9,969-molecule pool. Only acquisitions after the initial design count toward a discovery.

**Normalised discovery score:** Area between the observed cumulative top-500 hit curve and the expected random-search curve, divided by the corresponding area between an ideal oracle and random search. The random/oracle comparisons use the pool remaining *after* the initial design.

**Candidate-rank score:** Mean quality rank of the 100 selected molecules among candidates available after initialisation, normalised to zero for random selection and one for the ideal rank ordering.

**EF100:** The fraction of top-500 hits in 100 acquisitions divided by the top-500 fraction in the remaining candidate pool.

**Restricted times:** The acquisition index at which the tenth top-500 hit or first top-1% hit is found. If the event does not occur, the reported value is 101, not a claim that it occurred at acquisition 101.

**Uncertainty:** The 95% percentile bootstrap intervals resample matched design pairs. An individual acquired molecule is not treated as an independent experiment.

All comparisons use the same `n_initial` and `design_id` for the generated/DFT pair. Runs with fewer than 100 acquisitions are excluded and recorded in `excluded_runs.csv` when their status was marked complete.
