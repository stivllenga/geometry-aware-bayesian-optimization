# Geometry benchmark • v1.1.0

This package combines the supplied repository snapshot and the CX3 research archive. All 53 files listed in the CX3 manifest passed SHA-256 verification. The benchmark CSV was byte-identical across the two sources. The four experimental *_benchmark.npz files come from the CX3 archive. All four archived files have the same Git blob IDs as the corresponding files in the historical Git tree listing for commit `f4416591`. See MATRIX_GIT_BLOBS.txt for the full identifiers. See ATTRIBUTION.md for dataset licence and changes. 

## Validation

Run from the repository root on an unpacked copy. Use Python without -O. Verify SHA256SUMS before regenerating files.

    sha256sum -c SHA256SUMS
    python codes/bayesian_optimization/validate_inputs.py
    python -m unittest discover -s tests
    python audit.py
    python designs.py
    python geometry_check.py
    python sdf_precision.py

For these checks install numpy, pandas, scipy, scikit-learn and rdkit. The eight repository tests cover the stored records and inputs. The new scripts provide additional diagnostics. Do not run upstream preparation scripts against the only copy of the historical files. They can overwrite inputs. Use PROJECT_ROOT pointing to a separate copy for regeneration.

## Sample and alignment

The original script codes/representation_generation/prepare_pcqm4_pool.py selects 10,000 training positions without replacement using NumPy default_rng(2026), sorts them, and indexes the official training split. audit.py verifies the sampled positions against the archived CSV. The complete official split was not included for independent verification of the source ID mapping.

alignment.csv tracks every original pool_index. Blank later indices indicate removal. exclusions.csv lists individual evidence and replay results. All joins use dataset_index. The script checks order, SMILES, SDF positions, targets, intermediate indices and matrix IDs.

1. The element list from the archived generate_basic_representations.py (H, C, N, O, F, S, Cl, P, Br, Si and B) reproduces the first filter exactly. Four molecules contain Se, three Ge and one As. This is a reconstruction from the data and code. The original filter log was unavailable.
2. Twenty-one rows have nonfinite archived SMILES Coulomb vectors and no counterpart in the generated SDF. The corresponding DFT vectors are finite. A diagnostic replay with RDKit 2026.09.3 yielded 20 embedding failures after retry and one UFF parameter error (original pool index 1437). These are replay diagnoses. The original exception log was unavailable.
3. The two archived failures.json files document xTB self-consistent charge nonconvergence for pre-xTB index 7633 (DFT geometry) and 8898 (SMILES geometry). Both were removed across all branches.

Mean gaps were 5.666 eV for the 31 exclusions and 5.684 eV for the retained 9,969. Three of the lowest 500 original gaps were excluded. This describes the observed sample. Similar means cannot rule out chemistry-dependent selection, especially given complete loss of As, Ge and Se compounds.

## Matrices and geometries

The four archived matrices have 9,969 rows and 1,431 columns. audit.py verifies both ID arrays, reassembles both 3D matrices exactly from 9,992-row archives and writes copies under reconstructed/. The 4D provenance check covers alignment and finiteness. Full xTB recalculation was not performed. To compare new 4D outputs use the supplied 9,971-row pool_final CSV and both final SDFs with the chunk and merge scripts described in codes/representation_generation/README.md. Save merged arrays under regenerated_4d/4d_smiles.npz and regenerated_4d/4d_dft.npz and rerun audit.py to apply the historical common mask and compare values.

The CX3 and repository SMILES scripts implement the same chemistry. RDKit adds hydrogens and embeds one ETKDGv3 conformer with seed 2026. A failed attempt triggers a second attempt using random coordinates with the same seed. MMFF94 is used when all parameters are available, otherwise UFF. The limit is 1,000 iterations. The historical script counts nonzero return codes and retains usable vectors. Among retained structures the SDF records 9,926 MMFF94 and 43 UFF optimizations, all with status zero. No energy ranking was used for this original branch.

Historical vectors were computed before SDF serialization. Exact regeneration uses archived arrays. geometry_check.py compares the first 18 benchmark molecules and replays failures. The two replay18 files give row, pool index, force field, optimization status, exact equality and maximum absolute component error. Neither tested RDKit wheel (2026.09.1 and 2026.09.3 on Python 3.12) reproduced any of the first 18 exactly. The reviewer's molecule IDs are unknown. The original build and cause of fresh embedding differences remain unresolved.

The saved SDF contains four decimal places. Reading it back gave zero bitwise matches, with median maximum absolute component error 0.001682. Stable descending row-norm ordering can amplify small perturbations. For 282 molecules the maximum component difference exceeded one. Comparing sorted component multisets removed most large deviations (maximum 0.055725 across all molecules). Sorting entries is a diagnostic only. Never replace the BO vectors with these sorted entries. See sdf_comparison.csv and sorted_check.csv.

## Designs and software

designs.py extracts the historical design functions from run_learning_curve_pcqm4.py and reconstructs the connectivity descriptors from generate_basic_representations.py. The fixed 2,000-member evaluation set (seed 20260824) is excluded from initial sampling. Drop constant columns, min–max scale over the eligible rows and deduplicate locations. Draw 1,500 Latin-hypercube points per design (seeds 0 through 9), greedily match unused locations by squared Euclidean distance and use seeded random tie-breaking within identical locations. All 60 ordered prefixes matched the archived indices exactly. Regenerated indices are written separately. BO uses the full unobserved pool.

All 240 original run configurations record torch 2.14.0+cu130. requirements.txt describes the separate reproduction environment with torch 2.13.0 and includes Matplotlib and statsmodels. These package versions are not claimed to be equivalent. The audit did not rerun BO or install the complete pinned environment. The 4D workflow requires native xTB and compatible Python bindings.

## Checking the historical revision

From this directory run `python check_history.py /path/to/local/git/clone f4416591` in an environment with NumPy. The clone must contain the original commit. The script checks the actual file contents, including renamed identical objects. Differently packaged files with matching filenames undergo array and dtype comparison. A nonzero exit requires review. A Git LFS pointer is insufficient evidence of equality.
