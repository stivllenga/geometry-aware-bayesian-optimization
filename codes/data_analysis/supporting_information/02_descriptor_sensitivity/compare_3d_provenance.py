"""Compare SMILES-derived and DFT-coordinate 3D Coulomb matrices."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    metadata = pd.read_csv(root / "data/processed/pcqm4mv2_benchmark_final.csv")
    a_path = root / "data/representations/3d_smiles_benchmark.npz"
    b_path = root / "data/representations/3d_dft_benchmark.npz"

    with np.load(a_path, allow_pickle=False) as data:
        a = data["X"].astype(np.float64)
        ids_a = data["ids"]
    with np.load(b_path, allow_pickle=False) as data:
        b = data["X"].astype(np.float64)
        ids_b = data["ids"]

    metadata = metadata.sort_values("pool_index").reset_index(drop=True)
    if a.shape != b.shape or a.shape[0] != len(metadata):
        raise ValueError("3D arrays or metadata have incompatible row counts")
    if not np.array_equal(ids_a, ids_b) or not np.array_equal(ids_a, metadata["pool_index"]):
        raise ValueError("Molecule IDs are not aligned across 3D representations")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Descriptor arrays contain non-finite values")

    delta = a - b
    l2 = np.linalg.norm(delta, axis=1)
    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)
    relative_l2 = l2 / (0.5 * (norm_a + norm_b) + 1e-12)
    cosine = np.sum(a * b, axis=1) / (norm_a * norm_b + 1e-12)
    rmse = np.sqrt(np.mean(delta * delta, axis=1))

    output = (args.output or root / "results/analysis/supporting_information/02_descriptor_sensitivity/si_3d_provenance_comparison.csv").expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame({
        "pool_index": metadata["pool_index"],
        "dataset_index": metadata["dataset_index"],
        "homolumogap": metadata["homolumogap"],
        "l2_difference": l2,
        "relative_l2_difference": relative_l2,
        "rmse_difference": rmse,
        "cosine_similarity": cosine,
    })
    result.to_csv(output, index=False)
    print(f"Compared {len(result)} aligned molecules")
    print(f"Median relative L2 difference: {float(np.median(relative_l2)):.6g}")
    print(f"Median cosine similarity: {float(np.median(cosine)):.6g}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
