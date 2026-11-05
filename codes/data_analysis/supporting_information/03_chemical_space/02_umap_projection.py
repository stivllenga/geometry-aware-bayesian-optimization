"""Optional UMAP views of the four molecular representation spaces.

UMAP is an exploratory visualisation. Its two-dimensional clusters should
not be interpreted as independently validated chemical classes.
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures"))
from analysis_shared import REPS, figure_style, load_pool, repo_root


def main():
    try:
        import umap
    except ImportError as exc:
        raise SystemExit("Install 'umap-learn' to run the optional UMAP analysis") from exc
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=repo_root())
    args = parser.parse_args()
    root = args.repo.resolve()
    pool = load_pool(root)
    out = root / "results/analysis/supporting_information/03_chemical_space"
    out.mkdir(parents=True, exist_ok=True)
    figure_style()
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for ax, rep in zip(axes.flat, REPS):
        path = root / f"data/representations/{rep}_benchmark.npz"
        if not path.is_file() or path.stat().st_size < 1000:
            raise FileNotFoundError(f"A valid representation archive is required: {path}")
        with np.load(path, allow_pickle=False) as z:
            x, ids = z["X"], z["ids"]
        if not np.array_equal(ids, pool.pool_index.to_numpy(dtype=int)):
            raise ValueError(f"Molecule IDs do not align for {rep}")
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite values in {rep}")
        scaled = StandardScaler().fit_transform(x)
        embedding = umap.UMAP(n_neighbors=10, min_dist=0.1,
                              metric="euclidean", random_state=42).fit_transform(scaled)
        clusters = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(embedding)
        ax.scatter(embedding[:, 0], embedding[:, 1], c=clusters, s=3, cmap="coolwarm",
                   linewidths=0, alpha=0.7, rasterized=True)
        ax.set_title(rep.replace("_", " "))
        ax.set_xticks([])
        ax.set_yticks([])
        np.savetxt(out / f"si_umap_{rep}.csv",
                   np.column_stack((pool.pool_index, embedding, clusters)),
                   delimiter=",", header="pool_index,umap_1,umap_2,cluster", comments="",
                   fmt=["%d", "%.7f", "%.7f", "%d"])
    fig.tight_layout()
    fig.savefig(out / "si_umap_representations.pdf")
    fig.savefig(out / "si_umap_representations.png", dpi=250)
    plt.close(fig)
    print(f"Saved UMAP projections to {out}")


if __name__ == "__main__":
    main()
