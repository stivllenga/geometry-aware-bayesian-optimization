"""Check the benchmark representations and the 60 shared BO initial designs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REPRESENTATIONS = ("3d_smiles", "3d_dft", "4d_smiles", "4d_dft")
INITIAL_SIZES = (20, 100, 300, 500, 800, 1000)
PROJECT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument(
        "--skip-representations", action="store_true",
        help="Check CSV and initial designs only; useful before descriptor archives are available.",
    )
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    metadata_path = root / "data/processed/pcqm4mv2_benchmark_final.csv"
    if not metadata_path.is_file():
        parser.error(f"Missing metadata CSV: {metadata_path}")

    metadata = pd.read_csv(metadata_path).sort_values("pool_index").reset_index(drop=True)
    required = {"pool_index", "homolumogap"}
    if not required.issubset(metadata):
        parser.error(f"Metadata is missing columns: {required - set(metadata.columns)}")

    ids = metadata["pool_index"].to_numpy(dtype=np.int64)
    y = metadata["homolumogap"].to_numpy(dtype=np.float64)
    if len(ids) != 9969 or not np.array_equal(ids, np.arange(9969)):
        raise ValueError("Expected 9,969 ordered benchmark pool indices (0 to 9968).")
    if not np.isfinite(y).all():
        raise ValueError("Metadata contains non-finite target values.")
    print(f"Metadata: {len(ids)} molecules; targets are finite")

    designs_checked = 0
    for n in INITIAL_SIZES:
        for d in range(10):
            path = root / "data/initial_designs" / f"ninit_{n:04d}" / f"design_{d:03d}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing initial design: {path}")
            with np.load(path, allow_pickle=False) as data:
                if "indices" not in data.files:
                    raise ValueError(f"Missing 'indices' in {path}")
                indices = data["indices"].astype(np.int64).reshape(-1)
                if len(indices) != n or len(np.unique(indices)) != n:
                    raise ValueError(f"Invalid count or duplicate indices in {path}")
                if indices.min() < 0 or indices.max() >= len(ids):
                    raise ValueError(f"Out-of-range index in {path}")
                if "ids" in data.files and not np.array_equal(data["ids"].reshape(-1), ids[indices]):
                    raise ValueError(f"Saved IDs do not align with metadata: {path}")
                if "y" in data.files and not np.allclose(
                    data["y"].reshape(-1), y[indices], rtol=0, atol=1e-6
                ):
                    raise ValueError(f"Saved targets do not align with metadata: {path}")
            designs_checked += 1
    print(f"Initial designs: {designs_checked} valid files")

    if args.skip_representations:
        print("Representation checks skipped")
        return

    for name in REPRESENTATIONS:
        path = root / "data/representations" / f"{name}_benchmark.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing representation: {path}")
        with np.load(path, allow_pickle=False) as data:
            if not {"X", "ids"}.issubset(data.files):
                raise ValueError(f"Representation lacks 'X' or 'ids': {path}")
            X = data["X"]
            rep_ids = data["ids"]
            if X.shape != (len(ids), 1431):
                raise ValueError(f"Incorrect descriptor shape for {name}: {X.shape}")
            if not np.array_equal(rep_ids, ids):
                raise ValueError(f"Molecule IDs do not align for {name}")
            if not np.isfinite(X).all():
                raise ValueError(f"Non-finite descriptor for {name}")
        print(f"{name}: {X.shape}; IDs aligned; finite")

    print("All published BO inputs are aligned.")


if __name__ == "__main__":
    main()
