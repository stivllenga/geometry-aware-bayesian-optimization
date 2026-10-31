# The Geometry of Discovery

Code for **The Geometry of Discovery: How Molecular Coordinates Shape Bayesian Optimization**.

We compare Bayesian optimization using molecular descriptors calculated from SMILES-generated and DFT-optimized geometries. The study uses Coulomb matrices (3D) and xTB-derived electronic descriptors (4D) to examine how the choice of coordinates affects molecular neighbourhoods, acquisition decisions, and the molecules discovered.

## Code

- [`codes/representation_generation/`](codes/representation_generation/) — generation of molecular descriptors (scripts to be added).
- [`codes/bayesian_optimization/`](codes/bayesian_optimization/) — Gaussian-process BO runs and PBS submission scripts.
- [`codes/data_analysis/`](codes/data_analysis/) — analysis and figure-generation scripts (to be added).

The Bayesian optimization code is available now. See its [README](codes/bayesian_optimization/README.md) for inputs, run commands, and output files. The other two folders will be populated with the corresponding research scripts.

## Data

BO uses precomputed molecular descriptors (`data/representations/`), target values (`data/processed/`), and matched initial sets (`data/initial_designs/`). These files are not included in the repository. The generation and analysis steps will be documented alongside their code.

The current `requirements.txt` lists packages needed for the BO runner. Exact package versions should be taken from the environment used for the reported experiments.
