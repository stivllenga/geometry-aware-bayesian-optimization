import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from xtb.interface import Calculator
from xtb.libxtb import VERBOSITY_MUTED
from xtb.utils import Param


PROJECT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()

CSV = PROJECT / "data/processed/pcqm4mv2_pool_final.csv"

SDF_FILES = {
    "smiles": PROJECT / "data/processed/pcqm4mv2_smiles_final.sdf",
    "dft": PROJECT / "data/processed/pcqm4mv2_dft_final.sdf",
}

MAX_ATOMS = 53
VECTOR_SIZE = MAX_ATOMS * (MAX_ATOMS + 1) // 2

ANGSTROM_TO_BOHR = 1.889726125


def xtb_matrix(mol):
    """
    Electronic matrix descriptor:

    GFN2-xTB single point.

    Diagonal:
        Z_i + q_i

    Off-diagonal:
        Wiberg bond order W_ij
    """

    n_atoms = mol.GetNumAtoms()

    if n_atoms > MAX_ATOMS:
        raise ValueError(
            f"{n_atoms} atoms > MAX_ATOMS={MAX_ATOMS}"
        )

    numbers = np.asarray(
        [atom.GetAtomicNum() for atom in mol.GetAtoms()],
        dtype=np.int32,
    )

    conf = mol.GetConformer()

    positions_angstrom = np.asarray(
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

    positions_bohr = (
        positions_angstrom * ANGSTROM_TO_BOHR
    )

    calc = Calculator(
        Param.GFN2xTB,
        numbers,
        positions_bohr,
    )

    calc.set_verbosity(
        VERBOSITY_MUTED
    )

    result = calc.singlepoint()

    charges = np.asarray(
        result.get_charges(),
        dtype=np.float64,
    )

    bond_orders = np.asarray(
        result.get_bond_orders(),
        dtype=np.float64,
    )

    M = np.zeros(
        (n_atoms, n_atoms),
        dtype=np.float64,
    )

    # Atomic-number plus partial-charge diagonal.
    for i in range(n_atoms):
        M[i, i] = numbers[i] + charges[i]

    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):

            value = bond_orders[i, j]

            M[i, j] = value
            M[j, i] = value

    return M


def canonicalize_matrix(matrix):

    row_norms = np.linalg.norm(
        matrix,
        axis=1,
    )

    order = np.argsort(
        -row_norms,
        kind="stable",
    )

    return matrix[np.ix_(order, order)]


def matrix_to_vector(matrix):

    matrix = canonicalize_matrix(
        matrix
    )

    n_atoms = matrix.shape[0]

    padded = np.zeros(
        (MAX_ATOMS, MAX_ATOMS),
        dtype=np.float64,
    )

    padded[:n_atoms, :n_atoms] = matrix

    return padded[
        np.triu_indices(MAX_ATOMS)
    ]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--geometry",
        choices=["smiles", "dft"],
        required=True,
    )

    parser.add_argument(
        "--start",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--end",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()

    df = pd.read_csv(CSV)

    total = len(df)

    if not (
        0 <= args.start < args.end <= total
    ):
        raise ValueError(
            f"Invalid range {args.start}:{args.end}; "
            f"total={total}"
        )

    sdf = SDF_FILES[
        args.geometry
    ]

    print()
    print("=" * 70)
    print("PCQM4 GFN2-xTB 4D REPRESENTATION")
    print("=" * 70)
    print(f"Geometry:   {args.geometry}")
    print(f"Start:      {args.start}")
    print(f"End:        {args.end}")
    print(f"Molecules:  {args.end - args.start}")
    print(f"Dimension:  {VECTOR_SIZE}")
    print(f"SDF:        {sdf}")
    print(f"Output:     {args.output}")
    print("=" * 70)
    print()

    # Forward supplier avoids loading all geometries
    supplier = Chem.ForwardSDMolSupplier(
        str(sdf),
        removeHs=False,
        sanitize=True,
    )

    X = []
    ids = []
    dataset_ids = []
    failed = []

    for index, mol in enumerate(supplier):

        if index < args.start:
            continue

        if index >= args.end:
            break

        row = df.iloc[index]

        if mol is None:

            failed.append(
                (
                    index,
                    int(row["dataset_index"]),
                    "SDF read failure",
                )
            )

            vector = np.full(
                VECTOR_SIZE,
                np.nan,
                dtype=np.float64,
            )

        else:

            # Strong alignment check
            if mol.HasProp("pool_index"):

                sdf_id = int(
                    mol.GetProp("pool_index")
                )

                if sdf_id != index:
                    raise RuntimeError(
                        f"SDF/CSV alignment error: "
                        f"SDF pool_index={sdf_id}, "
                        f"expected={index}"
                    )

            try:

                matrix = xtb_matrix(
                    mol
                )

                vector = matrix_to_vector(
                    matrix
                )

                if not np.all(
                    np.isfinite(vector)
                ):
                    raise RuntimeError(
                        "non-finite xTB representation"
                    )

            except Exception as exc:

                print(
                    f"\nFAILED "
                    f"pool_index={index} "
                    f"dataset_index="
                    f"{row['dataset_index']}: "
                    f"{exc}"
                )

                failed.append(
                    (
                        index,
                        int(row["dataset_index"]),
                        str(exc),
                    )
                )

                vector = np.full(
                    VECTOR_SIZE,
                    np.nan,
                    dtype=np.float64,
                )

        X.append(vector)

        ids.append(
            int(row["pool_index"])
        )

        dataset_ids.append(
            int(row["dataset_index"])
        )

    X = np.asarray(
        X,
        dtype=np.float32,
    )

    ids = np.asarray(
        ids,
        dtype=np.int32,
    )

    dataset_ids = np.asarray(
        dataset_ids,
        dtype=np.int32,
    )

    expected = args.end - args.start

    if len(X) != expected:
        raise RuntimeError(
            f"Expected {expected} molecules, "
            f"processed {len(X)}"
        )

    output = Path(
        args.output
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Atomic write: incomplete jobs won't leave a
    # chunk that looks complete.
    tmp = Path(
        str(output) + ".tmp.npz"
    )

    np.savez_compressed(
        tmp,
        X=X,
        ids=ids,
        dataset_ids=dataset_ids,
        start=np.int64(args.start),
        end=np.int64(args.end),
        geometry=np.asarray(
            args.geometry
        ),
    )

    tmp.replace(
        output
    )

    print()
    print("=" * 70)
    print("CHUNK COMPLETE")
    print("=" * 70)
    print("Shape:   ", X.shape)
    print("NaNs:    ", np.isnan(X).sum())
    print("Infs:    ", np.isinf(X).sum())
    print("Failures:", len(failed))

    if failed:
        print("\nFAILED MOLECULES")
        for item in failed:
            print(item)


if __name__ == "__main__":
    main()

