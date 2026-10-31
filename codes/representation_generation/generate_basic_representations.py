import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm import tqdm


PROJECT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()

CSV = PROJECT / "data/processed/pcqm4mv2_pool_filtered.csv"
SDF = PROJECT / "data/processed/pcqm4mv2_pool_filtered.sdf"
OUT = PROJECT / "data/representations"

OUT.mkdir(parents=True, exist_ok=True)

MAX_ATOMS = 53
VECTOR_SIZE = MAX_ATOMS * (MAX_ATOMS + 1) // 2

# Fixed ordering for reproducibility.
# QM9 elements remain first, followed by the additional PCQM4 elements.
ELEMENTS = [
    "H", "C", "N", "O", "F",
    "S", "Cl", "P", "Br", "Si", "B",
]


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


# ============================================================
# Load metadata
# ============================================================

df = pd.read_csv(CSV)

ids = df["pool_index"].to_numpy(dtype=np.int32)

print("=" * 70)
print("PCQM4 BASIC REPRESENTATIONS")
print("=" * 70)
print(f"Molecules   : {len(df)}")
print(f"MAX_ATOMS   : {MAX_ATOMS}")
print(f"Matrix dim  : {VECTOR_SIZE}")
print(f"1D dim      : {len(ELEMENTS)}")
print()


# ============================================================
# 1D composition
# ============================================================

print("Generating 1D composition...")

X1 = []

for smi in tqdm(df["smiles"], desc="1D"):

    mol = Chem.MolFromSmiles(smi)

    if mol is None:
        raise RuntimeError(f"Invalid SMILES: {smi}")

    mol = Chem.AddHs(mol)

    symbols = [
        atom.GetSymbol()
        for atom in mol.GetAtoms()
    ]

    X1.append([
        symbols.count(element)
        for element in ELEMENTS
    ])

X1 = np.asarray(X1, dtype=np.float32)

np.savez_compressed(
    OUT / "1d.npz",
    X=X1,
    ids=ids,
    feature_names=np.asarray(
        [f"n_{e}" for e in ELEMENTS],
        dtype=object,
    ),
)

print("1D:", X1.shape)


# ============================================================
# 2D topology
# ============================================================

print("\nGenerating 2D topology...")

X2 = []

for smi in tqdm(df["smiles"], desc="2D"):

    mol = Chem.MolFromSmiles(smi)

    if mol is None:
        raise RuntimeError(f"Invalid SMILES: {smi}")

    mol = Chem.AddHs(mol)

    n_atoms = mol.GetNumAtoms()

    if n_atoms > MAX_ATOMS:
        raise RuntimeError(
            f"{n_atoms} atoms > {MAX_ATOMS}"
        )

    M = np.zeros(
        (n_atoms, n_atoms),
        dtype=np.float64,
    )

    # Same definition as QM9
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        M[i, i] = atom.GetAtomicNum()

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        value = bond.GetBondTypeAsDouble()

        M[i, j] = value
        M[j, i] = value

    X2.append(matrix_to_vector(M))

X2 = np.asarray(X2, dtype=np.float32)

np.savez_compressed(
    OUT / "2d.npz",
    X=X2,
    ids=ids,
)

print("2D:", X2.shape)


# ============================================================
# 3D supplied DFT geometry
# ============================================================

print("\nGenerating 3D_DFT Coulomb matrices...")

supplier = Chem.SDMolSupplier(
    str(SDF),
    removeHs=False,
    sanitize=True,
)

X3 = []

for i, mol in enumerate(
    tqdm(supplier, total=len(df), desc="3D_DFT")
):

    if mol is None:
        raise RuntimeError(
            f"Could not read SDF molecule {i}"
        )

    if i >= len(df):
        raise RuntimeError(
            "SDF contains more molecules than CSV."
        )

    n_atoms = mol.GetNumAtoms()

    if n_atoms > MAX_ATOMS:
        raise RuntimeError(
            f"Molecule {i}: {n_atoms} atoms > {MAX_ATOMS}"
        )

    conf = mol.GetConformer()

    Z = np.asarray(
        [a.GetAtomicNum() for a in mol.GetAtoms()],
        dtype=np.float64,
    )

    R = np.asarray(
        [
            [
                conf.GetAtomPosition(j).x,
                conf.GetAtomPosition(j).y,
                conf.GetAtomPosition(j).z,
            ]
            for j in range(n_atoms)
        ],
        dtype=np.float64,
    )

    M = np.zeros(
        (n_atoms, n_atoms),
        dtype=np.float64,
    )

    for a in range(n_atoms):

        M[a, a] = 0.5 * Z[a] ** 2.4

        for b in range(a + 1, n_atoms):

            distance = np.linalg.norm(
                R[a] - R[b]
            )

            if distance <= 1e-12:
                raise RuntimeError(
                    f"Molecule {i}: zero distance "
                    f"between atoms {a} and {b}"
                )

            value = Z[a] * Z[b] / distance

            M[a, b] = value
            M[b, a] = value

    X3.append(matrix_to_vector(M))

X3 = np.asarray(X3, dtype=np.float32)

if len(X3) != len(df):
    raise RuntimeError(
        f"SDF/CSV mismatch: {len(X3)} vs {len(df)}"
    )

np.savez_compressed(
    OUT / "3d_dft.npz",
    X=X3,
    ids=ids,
)

print("3D_DFT:", X3.shape)


# ============================================================
# Final validation
# ============================================================

print()
print("=" * 70)
print("VALIDATION")
print("=" * 70)

for name, X in [
    ("1D", X1),
    ("2D", X2),
    ("3D_DFT", X3),
]:
    print(
        f"{name:8s} "
        f"shape={str(X.shape):18s} "
        f"NaN={np.isnan(X).sum():8d} "
        f"Inf={np.isinf(X).sum():8d}"
    )

print()
print("Expected:")
print(f"1D      = ({len(df)}, 11)")
print(f"2D      = ({len(df)}, {VECTOR_SIZE})")
print(f"3D_DFT  = ({len(df)}, {VECTOR_SIZE})")

print("\nDONE")

