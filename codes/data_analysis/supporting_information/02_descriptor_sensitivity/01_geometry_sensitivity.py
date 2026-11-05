"""Measure changes in descriptor space when generated coordinates are replaced by DFT coordinates."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures"))
from analysis_shared import figure_style, load_pool, repo_root


def load_representation(path, expected_ids):
    if not path.is_file():
        raise FileNotFoundError(f"Missing benchmark descriptors: {path}")
    if path.stat().st_size < 1000:
        raise ValueError(f"{path.name} appears to be a placeholder, not a descriptor file")
    with np.load(path, allow_pickle=False) as z:
        x = np.asarray(z["X"], dtype=np.float64)
        ids = np.asarray(z["ids"], dtype=int)
    if x.ndim != 2 or x.shape[0] != len(expected_ids):
        raise ValueError(f"Unexpected descriptor shape in {path.name}: {x.shape}")
    if not np.array_equal(ids, expected_ids):
        raise ValueError(f"Pool ordering differs in {path.name}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"Non-finite descriptor values in {path.name}")
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=repo_root())
    args = p.parse_args()
    root = args.repo.resolve()
    pool = load_pool(root)
    ids = pool["pool_index"].to_numpy(dtype=int)
    out = root / "results/analysis/supporting_information/02_descriptor_sensitivity"
    out.mkdir(parents=True, exist_ok=True)

    records = []
    figure_style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
    for dim, ax in zip(("3d", "4d"), axes):
        a = load_representation(root / f"data/representations/{dim}_smiles_benchmark.npz", ids)
        b = load_representation(root / f"data/representations/{dim}_dft_benchmark.npz", ids)
        if a.shape != b.shape:
            raise ValueError(f"{dim.upper()} descriptor dimensions do not match")

        # Feature-wise scaling is shared across both geometry sources.
        lower = np.minimum(a.min(axis=0), b.min(axis=0))
        upper = np.maximum(a.max(axis=0), b.max(axis=0))
        active = upper > lower
        if not np.any(active):
            raise ValueError(f"All features are constant for {dim}")
        difference = (a[:, active] - b[:, active]) / (upper[active] - lower[active])
        rms = np.sqrt(np.mean(difference * difference, axis=1))
        gap = pool["homolumogap"].to_numpy(dtype=float)
        rho, pval = spearmanr(rms, gap)
        records.append(pd.DataFrame({
            "pool_index": ids, "descriptor": dim.upper(),
            "homolumogap": gap, "scaled_descriptor_rms_change": rms,
        }))
        ax.hexbin(gap, rms, gridsize=55, mincnt=1, cmap="Greys", bins="log")
        ax.set_xlabel("HOMO–LUMO gap (eV)")
        ax.set_title(f"{dim.upper()} (Spearman ρ={rho:.2f})")
        print(f"{dim.upper()}: {active.sum()} active features, rho={rho:.3f}, p={pval:.3g}")
    axes[0].set_ylabel("Scaled descriptor change (RMS)")
    fig.tight_layout()
    fig.savefig(out / "si_descriptor_sensitivity.pdf")
    fig.savefig(out / "si_descriptor_sensitivity.png", dpi=250)
    plt.close(fig)
    table = pd.concat(records, ignore_index=True)
    table.to_csv(out / "si_molecule_descriptor_sensitivity.csv", index=False)
    print(f"Saved descriptor sensitivity results to {out}")


if __name__ == "__main__":
    main()
