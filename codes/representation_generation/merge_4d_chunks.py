#!/usr/bin/env python3
"""Join GFN2-xTB array-job output in molecular-pool order."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def merge_chunks(chunk_dir, metadata_path, output_path, geometry):
    metadata = pd.read_csv(metadata_path)
    expected_ids = metadata["pool_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(expected_ids, np.arange(len(expected_ids))):
        raise ValueError("pool_index must be consecutive and ordered from zero")

    files = sorted(Path(chunk_dir).glob(f"4d_{geometry}_*.npz"))
    if not files:
        raise FileNotFoundError(f"No {geometry} chunk files in {chunk_dir}")

    parts = []
    next_start = 0
    n_features = None
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            required = {"X", "ids", "start", "end", "geometry"}
            if not required.issubset(data.files):
                raise ValueError(f"Missing fields in {path}: {required - set(data.files)}")
            x = data["X"]
            ids = data["ids"].astype(np.int64)
            start, end = int(data["start"]), int(data["end"])
            label = str(data["geometry"].item())

        if label != geometry:
            raise ValueError(f"Wrong geometry in {path}: {label}")
        if start != next_start or end <= start:
            raise ValueError(f"Missing or overlapping chunk at {path}: {start}:{end}, expected start {next_start}")
        if x.ndim != 2 or x.shape[0] != end - start:
            raise ValueError(f"Incorrect array shape in {path}")
        if not np.array_equal(ids, expected_ids[start:end]):
            raise ValueError(f"Molecule IDs do not match pool metadata in {path}")
        if n_features is None:
            n_features = x.shape[1]
        elif x.shape[1] != n_features:
            raise ValueError(f"Feature counts differ between chunks: {path}")
        parts.append(x)
        next_start = end

    if next_start != len(expected_ids):
        raise ValueError(f"Chunks cover {next_start}/{len(expected_ids)} molecules")

    X = np.concatenate(parts)
    n_failed = int(np.sum(~np.isfinite(X).all(axis=1)))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".tmp.npz")
    np.savez_compressed(tmp, X=X, ids=expected_ids)
    tmp.replace(output_path)

    print(f"Merged {len(files)} chunks: {X.shape}")
    print(f"Rows with non-finite features: {n_failed}")
    print(f"Saved: {output_path}")
    if n_failed:
        print("Some xTB calculations failed. Resolve these rows before running BO.")
    return X, expected_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--geometry", required=True, choices=("smiles", "dft"))
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument("--chunks", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    merge_chunks(
        chunk_dir=args.chunks or root / "data" / "representations" / f"4d_{args.geometry}_chunks",
        metadata_path=args.metadata or root / "data" / "processed" / "pcqm4mv2_pool_final.csv",
        output_path=args.output or root / "data" / "representations" / f"4d_{args.geometry}.npz",
        geometry=args.geometry,
    )


if __name__ == "__main__":
    main()
