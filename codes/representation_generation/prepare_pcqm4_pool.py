import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem


PROJECT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()

CSV = PROJECT / "data/ogb/pcqm4m-v2/raw/data.csv.gz"
SPLIT = PROJECT / "data/ogb/pcqm4m-v2/split_dict.pt"
SDF = PROJECT / "data/raw/pcqm4m-v2-train.sdf"

OUT = PROJECT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)

N_POOL = 10_000
SEED = 2026


# ============================================================
# 1. Load metadata and official training indices
# ============================================================

print("Loading PCQM4Mv2 metadata...")

df = pd.read_csv(CSV)

split = torch.load(
    SPLIT,
    weights_only=False,
)

train_idx = np.asarray(split["train"], dtype=np.int64)

print(f"Full dataset: {len(df):,}")
print(f"Training set: {len(train_idx):,}")

assert len(train_idx) == 3_378_606


# ============================================================
# 2. Verify SDF <-> SMILES mapping
# ============================================================

print("\nChecking first 20 SDF records against SMILES...")

supplier = Chem.ForwardSDMolSupplier(
    str(SDF),
    removeHs=False,
    sanitize=True,
)

n_checked = 0

for sdf_position, mol in enumerate(supplier):

    if sdf_position >= 20:
        break

    if mol is None:
        raise RuntimeError(
            f"Could not parse SDF record {sdf_position}"
        )

    dataset_idx = int(train_idx[sdf_position])

    smiles_reference = df.iloc[dataset_idx]["smiles"]

    mol_from_smiles = Chem.MolFromSmiles(smiles_reference)

    if mol_from_smiles is None:
        raise RuntimeError(
            f"Could not parse SMILES for dataset index {dataset_idx}"
        )

    # Remove H because the SDF may contain explicit hydrogens
    sdf_no_h = Chem.RemoveHs(mol)

    smi_sdf = Chem.MolToSmiles(
        sdf_no_h,
        canonical=True,
        isomericSmiles=True,
    )

    smi_reference = Chem.MolToSmiles(
        mol_from_smiles,
        canonical=True,
        isomericSmiles=True,
    )

    match = smi_sdf == smi_reference

    print(
        f"SDF {sdf_position:3d} -> "
        f"dataset {dataset_idx:7d} | "
        f"match={match}"
    )

    if not match:
        print("  CSV:", smi_reference)
        print("  SDF:", smi_sdf)

    n_checked += 1

print(f"\nChecked {n_checked} structures.")


# ============================================================
# 3. Select fixed training pool
# ============================================================

rng = np.random.default_rng(SEED)

selected_sdf_positions = np.sort(
    rng.choice(
        len(train_idx),
        size=N_POOL,
        replace=False,
    )
)

selected_dataset_idx = train_idx[selected_sdf_positions]

pool = df.iloc[selected_dataset_idx].copy()

pool.insert(
    0,
    "dataset_index",
    selected_dataset_idx,
)

pool.insert(
    0,
    "sdf_position",
    selected_sdf_positions,
)

pool.insert(
    0,
    "pool_index",
    np.arange(N_POOL),
)

pool = pool.reset_index(drop=True)


# ============================================================
# 4. Save pool metadata
# ============================================================

output_csv = OUT / "pcqm4mv2_pool_10000.csv"

pool.to_csv(output_csv, index=False)

print("\n" + "=" * 70)
print("FIXED PCQM4Mv2 POOL")
print("=" * 70)

print(f"Pool size:    {len(pool):,}")
print(f"Seed:         {SEED}")
print(f"Output:       {output_csv}")

print("\nColumns:")
print(pool.columns.tolist())

print("\nFirst molecules:")
print(
    pool[
        ["pool_index", "sdf_position",
         "dataset_index", "smiles", "homolumogap"]
    ].head()
)

print("\nGAP statistics:")
print(pool["homolumogap"].describe())

q05 = pool["homolumogap"].quantile(0.05)

print(f"\nLowest-5% threshold = {q05:.6f} eV")
