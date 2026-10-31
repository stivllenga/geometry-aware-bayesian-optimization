# Molecular representations

These scripts prepare the molecular pool and produce geometry-dependent descriptors for the PCQM4Mv2 study. They use repository-relative paths by default, or the directory given in `PROJECT_ROOT`.

## Scripts

| Script | Function |
| --- | --- |
| `prepare_pcqm4_pool.py` | Selects 10,000 molecules from the official training split using seed 2026; checks the first 20 SDF/SMILES alignments and saves pool metadata. |
| `extract_pcqm4_pool_sdf.py` | Extracts the selected DFT structures from the full training SDF into pool order. |
| `generate_basic_representations.py` | Generates 1D atom counts, 2D topology matrices and DFT-based 3D Coulomb matrices from the filtered pool. |
| `generate_3d_smiles.py` | Embeds SMILES with ETKDGv3, optimises geometries with MMFF94 (UFF fallback), saves a 3D Coulomb matrix and generated SDF. |
| `4d_pcqm4.py` | Performs single-point GFN2-xTB calculations for either geometry source and saves partial charges/Wiberg-bond-order descriptors by molecule range. |
| `merge_4d_chunks.py` | Additional repository utility: checks and combines complete xTB chunk outputs into one file **without filtering failed rows**. |

## Dataset stages

The scripts use distinct input datasets. The stages cannot be treated as interchangeable:

```text
PCQM4Mv2 source CSV + training split + DFT SDF
    -> pcqm4mv2_pool_10000.csv / .sdf
    -> pcqm4mv2_pool_filtered.csv / .sdf          [filtering script not included]
    -> 1d.npz, 2d.npz, 3d_dft.npz
    -> 3d_smiles.npz + pcqm4mv2_smiles_generated.sdf
    -> pcqm4mv2_pool_final.csv + smiles_final.sdf + dft_final.sdf
                                              [final assembly script not included]
    -> 4d_smiles_chunks / 4d_dft_chunks
    -> 4d_smiles.npz / 4d_dft.npz              [merge helper included]
    -> *_benchmark.npz + pcqm4mv2_benchmark_final.csv
                                              [benchmark assembly script not included]
```

The manuscript uses **9,969** molecules in the final BO candidate pool. Read the length of `pcqm4mv2_pool_final.csv` to choose chunk boundaries; do not assume that intermediate and benchmark pools have identical sizes.

## Required source files

Place the original PCQM4Mv2 files at:

```text
data/ogb/pcqm4m-v2/raw/data.csv.gz
data/ogb/pcqm4m-v2/split_dict.pt
data/raw/pcqm4m-v2-train.sdf
```

The OGB metadata and training-split files and the corresponding DFT SDF must agree on the mapping between dataset indices and SDF positions. See `docs/workflow.md` for additional inputs used by later scripts.

## Starting the geometry workflow

```bash
python codes/representation_generation/prepare_pcqm4_pool.py
python codes/representation_generation/extract_pcqm4_pool_sdf.py
```

**Do not run the later steps until the filtered CSV/SDF have been produced.** The scripts for filtering and for preparing the final SDF/CSV pairs have not been supplied.

Once those files exist:

```bash
python codes/representation_generation/generate_basic_representations.py
python codes/representation_generation/generate_3d_smiles.py
```

The SMILES script sets RDKit's ETKDGv3 seed to 2026. Both Coulomb matrices and the electronic matrices use stable row-norm atom ordering, a maximum of 53 atoms, and upper-triangle vectorisation (1,431 features before constant-feature removal).

## GFN2-xTB calculations

The xTB program requires Python bindings for libxtb (`from xtb.interface import Calculator`), plus a compatible native libxtb installation. Install compatible Python bindings and a native libxtb library in the environment used to run the script.

Run an individual chunk, for example:

```bash
python codes/representation_generation/4d_pcqm4.py \
  --geometry smiles --start 0 --end 100 \
  --output data/representations/4d_smiles_chunks/4d_smiles_0000.npz
```

Run each consecutive molecule range for both geometry sources, changing `--start`, `--end`, and the output filename for each chunk. For example, to process the next range:

```bash
python codes/representation_generation/4d_pcqm4.py \
  --geometry smiles --start 100 --end 200 \
  --output data/representations/4d_smiles_chunks/4d_smiles_0100.npz
```

The final chunk may contain fewer than 100 molecules. Output files must cover the complete final pool, without overlapping or missing ranges, before merging.

When all chunks exist, combine them with the repository utility:

```bash
python codes/representation_generation/merge_4d_chunks.py --geometry smiles
python codes/representation_generation/merge_4d_chunks.py --geometry dft
```

The merge utility checks the chunk ranges, pool IDs and descriptor dimensions. It leaves non-finite rows in place and prints their count. The BO runner rejects representations containing NaNs or infinities; any failed xTB calculations must be handled using the original dataset-selection protocol, **not silently removed separately for each geometry**.

## Reproducibility limitations

`generate_3d_smiles.py` records failed embeddings as NaN descriptors and only writes successful molecules to its SDF. `4d_pcqm4.py` likewise records failures as NaN rows. The filtering and alignment rules used to obtain the exact final benchmark must be recovered before claiming reproduction of the 9,969-molecule dataset.
