# Molecular representation generation

These Python scripts document the 3D and 4D descriptor-generation stages. They assume a repository root containing `data/processed/` and `data/representations/`; use `PROJECT_ROOT` to override that root.

| Script | Role |
| --- | --- |
| `prepare_pcqm4_pool.py` | Select 10,000 molecules from the official PCQM4Mv2 training split (seed 2026). |
| `extract_pcqm4_pool_sdf.py` | Extract and reorder the original DFT structures. |
| `generate_3d_dft.py` | Generate DFT-coordinate Coulomb matrices. |
| `generate_3d_smiles.py` | Generate ETKDGv3 + MMFF94/UFF coordinates and Coulomb matrices. |
| `4d_pcqm4.py` | Generate GFN2-xTB charge and Wiberg-bond-order descriptors for either geometry source. |
| `merge_4d_chunks.py` | Validate and merge 4D calculation chunks in pool order. |

Both 3D and 4D descriptors use stable descending row-norm ordering, upper-triangle vectorization, and zero-padding to 53 atoms (1,431 features before any BO feature filtering). The 4D descriptor diagonal is atomic number plus xTB partial charge; off-diagonals are Wiberg bond orders. The 3D Coulomb matrix uses `0.5 * Z**2.4` diagonals and `Z_i * Z_j / distance_ij` off-diagonals.

## Data stages and limitations

```text
Official PCQM4Mv2 CSV + train split + DFT SDF
  → data/processed/pcqm4mv2_pool_10000.csv/.sdf
  → data/processed/pcqm4mv2_pool_filtered.csv/.sdf
  → 3d_dft.npz and 3d_smiles.npz
  → data/processed/pcqm4mv2_pool_final.csv
  → data/processed/pcqm4mv2_{smiles,dft}_final.sdf
  → 4D calculation chunks → 4d_smiles.npz and 4d_dft.npz
  → the four *_benchmark.npz files (9,969 molecules)
```

The original source ZIP includes only `data/processed/pcqm4mv2_benchmark_final.csv`, **not** the official raw PCQM4Mv2 files, filtered pool, intermediate geometries, or final SDF pairs. Scripts for historical filtering and final benchmark assembly were not supplied. Do not treat these stages as a complete end-to-end regeneration of the published pool.

## Expected raw inputs

```text
data/ogb/pcqm4m-v2/raw/data.csv.gz
data/ogb/pcqm4m-v2/split_dict.pt
data/raw/pcqm4m-v2-train.sdf
```

After obtaining those sources, run the pool-selection scripts:

```bash
python codes/representation_generation/prepare_pcqm4_pool.py
python codes/representation_generation/extract_pcqm4_pool_sdf.py
```

Once `pcqm4mv2_pool_filtered.csv/.sdf` have been prepared with the original filtering procedure:

```bash
python codes/representation_generation/generate_3d_dft.py
python codes/representation_generation/generate_3d_smiles.py
```

For the final 4D SDF pairs (generated during the original geometry alignment), process consecutive non-overlapping ranges, for example:

```bash
python codes/representation_generation/4d_pcqm4.py \
  --geometry smiles --start 0 --end 100 \
  --output data/representations/4d_smiles_chunks/4d_smiles_0000.npz
python codes/representation_generation/merge_4d_chunks.py --geometry smiles
```

Repeat for `dft`, and merge only after all chunks cover the final pool. xTB requires its Python bindings and compatible native `libxtb`. Failed rows are recorded as NaNs; the final aligned benchmark must follow the original selection protocol, not silently drop different molecules for each geometry.
