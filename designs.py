"""Rebuild the 2D reference and validate nested prefixes in historical order."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.preprocessing import MinMaxScaler
from rdkit import Chem
root=Path(__file__).resolve().parent/'data'
EVALUATION_SEED=20260824
MAX_ATOMS=53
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
def create_evaluation_indices(
    n_total,
    n_eval,
):

    if n_eval <= 1:

        raise ValueError(
            "n_eval must be > 1."
        )


    if n_eval >= n_total:

        raise ValueError(
            "n_eval must be smaller than the full dataset."
        )


    rng = np.random.default_rng(
        EVALUATION_SEED
    )


    indices = rng.choice(
        n_total,
        size=n_eval,
        replace=False,
    )


    return np.sort(
        indices.astype(
            np.int64
        )
    )


# ============================================================
# NESTED MASTER LHS DESIGN
# ============================================================

def create_nested_master_design(
    X_reference,
    allowed_indices,
    max_initial,
    design_id,
):

    """
    Creates one target-blind master design per design_id.

    Smaller training sets are prefixes of the same design:

    S20 subset S100 subset S300 ... subset S1500.
    """


    X_allowed = X_reference[
        allowed_indices
    ]


    # --------------------------------------------------------
    # Remove only constant coordinates in reference space
    # --------------------------------------------------------

    reference_std = np.std(
        X_allowed,
        axis=0,
    )


    reference_active_mask = (
        reference_std > 0.0
    )


    if not np.any(
        reference_active_mask
    ):

        raise RuntimeError(
            "Design reference contains no varying features."
        )


    X_design = X_allowed[
        :,
        reference_active_mask
    ]


    # --------------------------------------------------------
    # LHS operates in [0, 1]^d
    # --------------------------------------------------------

    design_scaler = MinMaxScaler()


    X_unit = (
        design_scaler
        .fit_transform(
            X_design
        )
    )


    # --------------------------------------------------------
    # Unique locations
    # --------------------------------------------------------

    (
        unique_X,
        inverse,
    ) = np.unique(
        X_unit,
        axis=0,
        return_inverse=True,
    )


    if (
        unique_X.shape[0]
        < max_initial
    ):

        raise RuntimeError(
            "Not enough unique locations in design reference. "
            f"Available={unique_X.shape[0]}, "
            f"required={max_initial}."
        )


    # --------------------------------------------------------
    # Generate master LHS once
    # --------------------------------------------------------

    sampler = qmc.LatinHypercube(
        d=unique_X.shape[1],
        seed=design_id,
    )


    lhs_points = sampler.random(
        n=max_initial
    )


    used_unique = np.zeros(
        unique_X.shape[0],
        dtype=bool,
    )


    chosen_unique = []


    for lhs_point in lhs_points:

        squared_distances = np.sum(
            (
                unique_X
                - lhs_point
            ) ** 2,
            axis=1,
        )


        squared_distances[
            used_unique
        ] = np.inf


        chosen = int(
            np.argmin(
                squared_distances
            )
        )


        if not np.isfinite(
            squared_distances[
                chosen
            ]
        ):

            raise RuntimeError(
                "No unused design point remained."
            )


        chosen_unique.append(
            chosen
        )


        used_unique[
            chosen
        ] = True


    # --------------------------------------------------------
    # Tie-breaking among molecules with identical reference
    # vectors remains target-blind and deterministic.
    # --------------------------------------------------------

    rng = np.random.default_rng(
        design_id
    )


    selected_global_indices = []


    for unique_index in chosen_unique:

        local_candidates = np.flatnonzero(
            inverse
            == unique_index
        )


        chosen_local = int(
            rng.choice(
                local_candidates
            )
        )


        selected_global_indices.append(
            int(
                allowed_indices[
                    chosen_local
                ]
            )
        )


    selected_global_indices = (
        np.asarray(
            selected_global_indices,
            dtype=np.int64,
        )
    )


    if (
        len(
            selected_global_indices
        )
        != max_initial
    ):

        raise RuntimeError(
            "Master design has incorrect size."
        )


    if (
        len(
            np.unique(
                selected_global_indices
            )
        )
        != max_initial
    ):

        raise RuntimeError(
            "Duplicate molecules detected "
            "in master design."
        )


    return selected_global_indices


df=pd.read_csv(root/'processed/pcqm4mv2_benchmark_final.csv')
X2 = []

for smi in df["smiles"]:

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
eligible=np.setdiff1d(np.arange(len(df)),create_evaluation_indices(len(df),2000))
out=root.parent/'regenerated_designs'
for i in range(10):
    master=create_nested_master_design(X2.astype(float),eligible,1500,i)
    for n in (20,100,300,500,800,1000):
        rel=Path(f'ninit_{n:04d}/design_{i:03d}.npz')
        ref=np.load(root/'initial_designs'/rel)['indices']
        print(i,n,np.sum(master[:n]==ref))
        np.testing.assert_array_equal(master[:n],ref)
        (out/rel).parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(out/rel,indices=master[:n])
