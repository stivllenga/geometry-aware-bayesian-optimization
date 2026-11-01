import os
from pathlib import Path

import pandas as pd
from rdkit import Chem


PROJECT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()

POOL_CSV = PROJECT / "data/processed/pcqm4mv2_pool_10000.csv"
FULL_SDF = PROJECT / "data/raw/pcqm4m-v2-train.sdf"
OUT_SDF = PROJECT / "data/processed/pcqm4mv2_pool_10000.sdf"


# ============================================================
# Load selected SDF positions
# ============================================================

pool = pd.read_csv(POOL_CSV)

wanted = {
    int(sdf_position): int(pool_index)
    for sdf_position, pool_index
    in zip(pool["sdf_position"], pool["pool_index"])
}

print(f"Need to extract {len(wanted):,} structures")
print(f"Full SDF: {FULL_SDF}")
print(f"Output:   {OUT_SDF}")


# ============================================================
# Stream through the full SDF
# ============================================================

supplier = Chem.ForwardSDMolSupplier(
    str(FULL_SDF),
    removeHs=False,
    sanitize=True,
)

# Keep structures temporarily because they need to be written
# in pool_index order, not SDF order.
molecules = {}

for sdf_position, mol in enumerate(supplier):

    if sdf_position not in wanted:
        continue

    pool_index = wanted[sdf_position]

    if mol is None:
        raise RuntimeError(
            f"Failed to parse selected SDF record "
            f"{sdf_position} (pool_index={pool_index})"
        )

    # Add identifiers directly to the SDF
    row = pool.iloc[pool_index]

    mol.SetProp("pool_index", str(pool_index))
    mol.SetProp("sdf_position", str(sdf_position))
    mol.SetProp("dataset_index", str(int(row["dataset_index"])))
    mol.SetProp("smiles", str(row["smiles"]))
    mol.SetProp("homolumogap", str(row["homolumogap"]))

    molecules[pool_index] = mol

    if len(molecules) % 1000 == 0:
        print(f"Extracted {len(molecules):,} / {len(wanted):,}")

    if len(molecules) == len(wanted):
        break


# ============================================================
# Validate
# ============================================================

if len(molecules) != len(wanted):
    missing = sorted(set(wanted.values()) - set(molecules))
    raise RuntimeError(
        f"Only found {len(molecules):,}/{len(wanted):,}. "
        f"Missing pool indices: {missing[:20]}"
    )


# ============================================================
# Write in pool_index order
# ============================================================

OUT_SDF.parent.mkdir(parents=True, exist_ok=True)
writer = Chem.SDWriter(str(OUT_SDF))

for pool_index in range(len(pool)):
    writer.write(molecules[pool_index])

writer.close()


print()
print("=" * 70)
print("DONE")
print("=" * 70)
print(f"Structures written: {len(molecules):,}")
print(f"Output: {OUT_SDF}")
