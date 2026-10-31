import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm


PROJECT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()

CSV = PROJECT / "data/processed/pcqm4mv2_pool_filtered.csv"
OUT = PROJECT / "data/representations/3d_smiles.npz"
SDF_OUT = PROJECT / "data/processed/pcqm4mv2_smiles_generated.sdf"

MAX_ATOMS = 53
VECTOR_SIZE = MAX_ATOMS * (MAX_ATOMS + 1) // 2

# Fixed for reproducibility
RANDOM_SEED = 2026


def canonicalize_matrix(matrix):
    row_norms = np.linalg.norm(matrix, axis=1)

    order = np.argsort(
        -row_norms,
        kind="stable",
    )

    return matrix[np.ix_(order, order)]


def matrix_to_vector(matrix):

    matrix = canonicalize_matrix(matrix)

    n_atoms = matrix.shape[0]

    if n_atoms > MAX_ATOMS:
        raise ValueError(
            f"{n_atoms} atoms > MAX_ATOMS={MAX_ATOMS}"
        )

    padded = np.zeros(
        (MAX_ATOMS, MAX_ATOMS),
        dtype=np.float64,
    )

    padded[:n_atoms, :n_atoms] = matrix

    return padded[np.triu_indices(MAX_ATOMS)]


def generate_geometry(smiles):
    """
    SMILES -> explicit-H molecule -> ETKDGv3 -> force-field optimization.
    """

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("RDKit could not parse SMILES")

    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = RANDOM_SEED
    params.useRandomCoords = False

    status = AllChem.EmbedMolecule(
        mol,
        params,
    )

    # More robust fallback if normal ETKDG fails
    if status != 0:

        params = AllChem.ETKDGv3()
        params.randomSeed = RANDOM_SEED
        params.useRandomCoords = True

        status = AllChem.EmbedMolecule(
            mol,
            params,
        )

    if status != 0:
        raise RuntimeError("3D embedding failed")

    # Prefer MMFF94 where available
    if AllChem.MMFFHasAllMoleculeParams(mol):

        result = AllChem.MMFFOptimizeMolecule(
            mol,
            mmffVariant="MMFF94",
            maxIters=1000,
        )

        method = "MMFF94"

    else:

        result = AllChem.UFFOptimizeMolecule(
            mol,
            maxIters=1000,
        )

        method = "UFF"

    return mol, method, result


def coulomb_vector(mol):

    n_atoms = mol.GetNumAtoms()

    conf = mol.GetConformer()

    Z = np.asarray(
        [atom.GetAtomicNum() for atom in mol.GetAtoms()],
        dtype=np.float64,
    )

    R = np.asarray(
        [
            [
                conf.GetAtomPosition(i).x,
                conf.GetAtomPosition(i).y,
                conf.GetAtomPosition(i).z,
            ]
            for i in range(n_atoms)
        ],
        dtype=np.float64,
    )

    M = np.zeros(
        (n_atoms, n_atoms),
        dtype=np.float64,
    )

    for i in range(n_atoms):

        M[i, i] = 0.5 * Z[i] ** 2.4

        for j in range(i + 1, n_atoms):

            distance = np.linalg.norm(
                R[i] - R[j]
            )

            if distance <= 1e-12:
                raise RuntimeError(
                    f"Zero distance between atoms {i}, {j}"
                )

            value = Z[i] * Z[j] / distance

            M[i, j] = value
            M[j, i] = value

    return matrix_to_vector(M)


df = pd.read_csv(CSV)

ids = df["pool_index"].to_numpy(dtype=np.int32)

X = []

failed = []
methods = {
    "MMFF94": 0,
    "UFF": 0,
}

nonconverged = 0

OUT.parent.mkdir(parents=True, exist_ok=True)
SDF_OUT.parent.mkdir(parents=True, exist_ok=True)
writer = Chem.SDWriter(str(SDF_OUT))


print("=" * 70)
print("PCQM4 SMILES-DERIVED 3D")
print("=" * 70)
print(f"Molecules : {len(df)}")
print(f"Dimension : {VECTOR_SIZE}")
print(f"Seed      : {RANDOM_SEED}")
print()


for row in tqdm(
    df.itertuples(index=False),
    total=len(df),
    desc="3D_SMILES",
):

    try:

        mol, method, opt_status = generate_geometry(
            row.smiles
        )

        methods[method] += 1

        # RDKit returns 0 for converged,
        # 1 if more iterations would be needed.
        if opt_status != 0:
            nonconverged += 1

        vector = coulomb_vector(mol)

        mol.SetProp(
            "pool_index",
            str(row.pool_index),
        )

        mol.SetProp(
            "dataset_index",
            str(row.dataset_index),
        )

        mol.SetProp(
            "geometry_source",
            "SMILES_ETKDGv3",
        )

        mol.SetProp(
            "force_field",
            method,
        )

        mol.SetProp(
            "optimization_status",
            str(opt_status),
        )

        writer.write(mol)

    except Exception as exc:

        print(
            f"\nFAILED pool_index={row.pool_index}: {exc}"
        )

        failed.append(
            (row.pool_index, str(exc))
        )

        vector = np.full(
            VECTOR_SIZE,
            np.nan,
            dtype=np.float64,
        )

    X.append(vector)


writer.close()

X = np.asarray(
    X,
    dtype=np.float32,
)


np.savez_compressed(
    OUT,
    X=X,
    ids=ids,
)


print()
print("=" * 70)
print("RESULT")
print("=" * 70)

print("Shape:", X.shape)
print("NaN:", np.isnan(X).sum())
print("Inf:", np.isinf(X).sum())

print()
print("Geometry generation:")
print("MMFF94:", methods["MMFF94"])
print("UFF:   ", methods["UFF"])
print("Non-converged optimizations:", nonconverged)
print("Failed molecules:", len(failed))

if failed:
    print("\nFailures:")
    for item in failed:
        print(item)

print()
print(f"Representation: {OUT}")
print(f"Generated SDF:  {SDF_OUT}")

