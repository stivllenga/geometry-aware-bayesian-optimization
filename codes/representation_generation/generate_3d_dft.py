"""Generate Coulomb matrices from the supplied DFT geometries.

Input:  data/processed/pcqm4mv2_pool_filtered.csv and .sdf
Output: data/representations/3d_dft.npz

These are intermediate files, not the final 9,969-row benchmark arrays.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm import tqdm

PROJECT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()
CSV = PROJECT / "data/processed/pcqm4mv2_pool_filtered.csv"
SDF = PROJECT / "data/processed/pcqm4mv2_pool_filtered.sdf"
OUTPUT = PROJECT / "data/representations/3d_dft.npz"
MAX_ATOMS = 53
VECTOR_SIZE = MAX_ATOMS * (MAX_ATOMS + 1) // 2


def coulomb_vector(mol):
    n_atoms = mol.GetNumAtoms()
    if n_atoms > MAX_ATOMS:
        raise ValueError(f"Molecule has {n_atoms} atoms; maximum is {MAX_ATOMS}")

    conf = mol.GetConformer()
    numbers = np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.float64)
    positions = np.asarray([
        [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
        for i in range(n_atoms)
    ], dtype=np.float64)

    matrix = np.zeros((n_atoms, n_atoms), dtype=np.float64)
    for i in range(n_atoms):
        matrix[i, i] = 0.5 * numbers[i] ** 2.4
        for j in range(i + 1, n_atoms):
            distance = np.linalg.norm(positions[i] - positions[j])
            if distance <= 1e-12:
                raise ValueError(f"Zero interatomic distance at atoms {i}, {j}")
            matrix[i, j] = numbers[i] * numbers[j] / distance
            matrix[j, i] = matrix[i, j]

    # Use the original stable descending row-norm ordering.
    order = np.argsort(-np.linalg.norm(matrix, axis=1), kind="stable")
    matrix = matrix[np.ix_(order, order)]
    padded = np.zeros((MAX_ATOMS, MAX_ATOMS), dtype=np.float64)
    padded[:n_atoms, :n_atoms] = matrix
    return padded[np.triu_indices(MAX_ATOMS)]


def main():
    metadata = pd.read_csv(CSV)
    ids = metadata["pool_index"].to_numpy(dtype=np.int32)
    supplier = Chem.ForwardSDMolSupplier(str(SDF), removeHs=False, sanitize=True)
    vectors = []
    for i, mol in enumerate(tqdm(supplier, total=len(metadata), desc="3D_DFT")):
        if i >= len(metadata):
            raise RuntimeError("SDF contains more molecules than the metadata CSV")
        if mol is None:
            raise RuntimeError(f"Could not parse SDF molecule {i}")
        if mol.HasProp("pool_index") and int(mol.GetProp("pool_index")) != int(ids[i]):
            raise RuntimeError(f"SDF/CSV pool_index mismatch at position {i}")
        vectors.append(coulomb_vector(mol))

    if len(vectors) != len(metadata):
        raise RuntimeError(f"SDF/CSV row mismatch: {len(vectors)} vs {len(metadata)}")

    X = np.asarray(vectors, dtype=np.float32)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, X=X, ids=ids)
    print(f"Saved {X.shape} to {OUTPUT}")


if __name__ == "__main__":
    main()
