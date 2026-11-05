# Reproducing the analysis

This repository accompanies *The Geometry of Discovery: How Molecular Coordinates Shape Bayesian Optimization*. It studies the effect of replacing SMILES-derived coordinates with DFT-optimised coordinates within each of two molecular descriptor families: 3D Coulomb matrices and GFN2-xTB-derived 4D descriptors.

The easiest way to reproduce the figures is to use the saved BO results. Rebuilding the molecular descriptors or rerunning every BO trajectory is a separate, more expensive task.

## 1. Software environment

The supplied `requirements.txt` records the Python packages used by the research scripts. Python 3.11 was used for the supplied computational environment.

From the repository root:

```bash
python -m pip install -r requirements.txt
```

Some scientific packages, especially the xTB Python interface and its native library, may be easier to install through conda-forge. If the optional UMAP analysis is needed, install `umap-learn` as an additional dependency. A complete environment reconstruction may require recording the native xTB and DFT software versions separately from Python requirements.

## 2. Inputs and alignment

The analysis uses:

- `data/processed/pcqm4mv2_benchmark_final.csv`: the ordered pool of 9,969 molecules, including SMILES, `pool_index`, and `homolumogap`.
- `data/initial_designs/ninit_XXXX/design_YYY.npz`: 60 shared initial designs, comprising six initial sample sizes and ten designs for each size.
- `results/`: five combined CSV tables containing the saved BO outputs.
- `data/representations/{3d_smiles,3d_dft,4d_smiles,4d_dft}_benchmark.npz`: descriptor arrays required for BO reruns and descriptor-space analysis.

The same initial designs are used for the generated-geometry and DFT-geometry comparisons. Molecule indices must be interpreted in the order of the final benchmark CSV, **not** as row numbers from the original PCQM4Mv2 source dataset. Do not substitute intermediate `.npz` files for the four aligned benchmark archives.

## 3. Reproduce the main paper figures

The manuscript analysis uses the compact results already stored in `results/`; it does not need a new BO run.

```bash
python codes/data_analysis/paper_figures/01_prepare_paper_metrics.py
python codes/data_analysis/paper_figures/02_make_paper_figures.py
```

The scripts write tables and figures under `results/analysis/paper_figures/`. See `codes/data_analysis/paper_figures/README.md` for the definitions of discovery scores, candidate-rank scores, enrichment, and restricted discovery times.

The performance comparisons pair runs by descriptor family, initial sample size, and design identifier. Incomplete runs are not treated as complete 100-acquisition runs. The analyses use saved selections; the original GP models do not have to be refitted to reproduce the figures.

## 4. Reproduce supporting analyses

The supplementary scripts are grouped by question in `codes/data_analysis/supporting_information/`:

- `01_bo_robustness/`: convergence and GP fit diagnostics.
- `02_descriptor_sensitivity/`: representation changes between SMILES and DFT coordinate sources.
- `03_chemical_space/`: molecular families, scaffolds, radical annotations and optional UMAP views.
- `04_random_controls/`: random-search references using matched initial designs.
- `05_structure_examples/`: representative molecular structures.
- `00_data_export/`: rebuilding the five compact result tables from original per-run HPC outputs.

Each folder's scripts can be run separately. Full benchmark descriptor archives are required for descriptor-sensitivity and UMAP projections. See `codes/data_analysis/supporting_information/README.md` for commands and interpretation limits.

Chemical-family labels are overlapping structural annotations. RDKit radical-electron counts are inferred from SMILES valence/connectivity; they should not be interpreted as experimentally verified or quantum-chemically established spin states. Descriptor differences are not direct measurements of geometric displacement.

## 5. Validate inputs before rerunning BO

Once the four actual representation archives have been placed in `data/representations/`, run:

```bash
python codes/bayesian_optimization/validate_inputs.py
```

This checks the shared molecular ordering, descriptor values and initial designs. The benchmark arrays must each have 9,969 molecule rows and contain `X` and aligned `ids` fields.

A single BO trajectory can then be run from the repository root:

```bash
python codes/bayesian_optimization/run_bo100_geometry.py \
    --representation 3d_dft \
    --n-initial 20 \
    --design-id 2
```

The published setup uses an isotropic Matérn-5/2 Gaussian process, Log Expected Improvement for HOMO–LUMO gap minimisation, 100 sequential acquisitions, refitting at every acquisition, and acquisition evaluation in batches of 500. See `codes/bayesian_optimization/README.md` for the runner's arguments and output paths.

Raw trajectories are saved beneath `results/bo_isotropic_m52/`. This directory is excluded by the recommended `.gitignore` because it contains many checkpoint files; use the compact-results exporter if aggregate CSVs need to be regenerated. Do not use `--overwrite` unless you intend to restart and replace an existing run.

## 6. Representation generation: what is and is not supplied

The scripts in `codes/representation_generation/` describe the original stages: selecting the PCQM4Mv2 pool, extracting and ordering DFT structures, generating SMILES-derived conformers with RDKit, building 3D Coulomb matrices, and obtaining 4D descriptors from GFN2-xTB charges and Wiberg bond orders.

Recreating the complete input pool **from the original public dataset** is not yet a one-command procedure. The repository does not distribute all raw source files, intermediate filtering steps, or final geometry SDF pairs. The 4D calculations also depend on compatible native xTB libraries. These inputs and the original filtering/alignment procedure must be supplied and checked before claiming an end-to-end reproduction of the representation-generation pipeline.

For the published BO comparison, the aligned final benchmark arrays are the required inputs. The complete set of archived run checkpoints is not required for figure replication from the compact results.

## 7. Reproducibility notes

- The 9,969-molecule pool and its `pool_index` order must remain unchanged.
- Six initial sample sizes are used: 20, 100, 300, 500, 800, and 1,000.
- There are ten initial designs per size, shared across all four representations.
- A complete run has 100 BO acquisitions. The per-run history also records the final post-acquisition state.
- When comparing SMILES and DFT geometries, keep the descriptor family and initial design fixed.
- Results may vary slightly across hardware and scientific library versions. Preserved CSV outputs are the reference record for the archived analysis.

For a description of the files, their provenance and their redistribution considerations, see `DATA_AVAILABILITY.md`.
