"""Compare historical vectors with archived SDF coordinates and a regeneration sample."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem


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
import rdkit
base=Path(__file__).resolve().parent/'data'
df=pd.read_csv(base/'processed/pcqm4mv2_benchmark_final.csv')
X=np.load(base/'representations/3d_smiles_benchmark.npz')['X']
print(rdkit.__version__)
def compare(m,i):
    a=coulomb_vector(m).astype('f')
    return (np.array_equal(a,X[i]),np.max(abs(a-X[i])))
rows=[]
for i in range(18):
    m,method,status=generate_geometry(df.smiles[i])
    rows.append([i,method,status,*compare(m,i)])
print(pd.DataFrame(rows))
a=pd.read_csv(base/'processed/pcqm4mv2_pool_filtered.csv')
bad=np.flatnonzero(~np.isfinite(np.load(base/'representations/3d_smiles.npz')['X']).all(1))
for j in bad:
    try:
        m,method,status=generate_geometry(a.smiles[j])
        coulomb_vector(m)
        print(j,'succeeded')
    except Exception as e: print(j,str(e))
lookup=dict(zip(df.dataset_index,df.pool_index))
rows=[]
for m in Chem.SDMolSupplier(str(base/'processed/pcqm4mv2_smiles_generated.sdf'),sanitize=False,removeHs=False):
    i=lookup.get(int(m.GetProp('dataset_index')))
    if i is None: continue
    rows.append([i,m.GetProp('force_field'),m.GetProp('optimization_status'),*compare(m,i)])
res=pd.DataFrame(rows,columns=['pool_index','method','status','exact','max_abs_error'])
assert sorted(res.pool_index)==list(range(len(df)))
print(res.groupby(['method','status']).size(),res.exact.sum(),res.max_abs_error.describe())
res.to_csv(base.parent/'sdf_comparison.csv',index=False)
