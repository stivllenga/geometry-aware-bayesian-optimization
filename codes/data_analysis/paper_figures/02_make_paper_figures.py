"""Draw the geometry-provenance figures from the reconstructed paper tables."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_shared import SIZES, figure_style, repo_root


COLORS = {"3D": "#2f6b9a", "4D": "#c17b36"}
MARKERS = {"3D": "o", "4D": "s"}


def save_figure(fig, folder, stem):
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def draw_paired_score_figure(effects, folder):
    panels = (("discovery_score", "Top-5% discovery score"),
              ("rank_score", "Candidate-rank score"))
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.8), sharex=True)
    for ax, (metric, title) in zip(axes, panels):
        for dim in ("3D", "4D"):
            data = effects.loc[(effects.descriptor == dim) & (effects.metric == metric)]
            data = data.set_index("n_initial").reindex(SIZES).dropna(subset=["mean_dft_minus_smiles"])
            x = np.array([SIZES.index(n) for n in data.index]) + (-0.08 if dim == "3D" else 0.08)
            y = data.mean_dft_minus_smiles.to_numpy()
            error = np.vstack((y - data.ci95_low.to_numpy(),
                               data.ci95_high.to_numpy() - y)).clip(min=0)
            ax.errorbar(x, y, yerr=error, fmt=MARKERS[dim] + "-",
                        capsize=3, color=COLORS[dim], lw=1.4, label=dim)
        ax.axhline(0, color="0.3", linestyle="--", linewidth=0.8)
        ax.set_xticks(range(len(SIZES)), labels=SIZES)
        ax.set_xlabel("Initial observations")
        ax.set_ylabel("DFT − SMILES")
        ax.set_title(title)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, folder, "geometry_gain_discovery_and_rank")


def draw_practical_figure(effects, folder):
    panels = (("top5_hits_100", "Additional top-500 discoveries"),
              ("T10_restricted", "Time to 10 discoveries"),
              ("T_top1_restricted", "Time to first top-1% molecule"))
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))
    for ax, (metric, title) in zip(axes, panels):
        for dim in ("3D", "4D"):
            sub = effects.loc[(effects.descriptor == dim) & (effects.metric == metric)]
            sub = sub.set_index("n_initial").reindex(SIZES).dropna(subset=["mean_dft_minus_smiles"])
            x = np.array([SIZES.index(n) for n in sub.index]) + (-0.10 if dim == "3D" else 0.10)
            y = sub.mean_dft_minus_smiles.to_numpy()
            lo, hi = sub.ci95_low.to_numpy(), sub.ci95_high.to_numpy()
            ax.errorbar(x, y, yerr=np.vstack((y - lo, hi - y)).clip(min=0),
                        fmt=MARKERS[dim] + "-", lw=1.3, capsize=2.5,
                        color=COLORS[dim], label=dim)
        ax.axhline(0, color="0.3", linestyle="--", linewidth=0.8)
        ax.set_xticks(range(len(SIZES)), labels=SIZES, rotation=30)
        ax.set_xlabel("Initial observations")
        ax.set_ylabel("DFT − SMILES (acquisitions)" if metric.startswith("T") else "DFT − SMILES (molecules)")
        ax.set_title(title, fontsize=9)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, folder, "geometry_gain_practical_discovery")


def draw_hit_count_figure(pairs, folder):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, dim in zip(axes, ("3D", "4D")):
        part = pairs.loc[pairs.descriptor == dim]
        data = part.groupby("n_initial")["delta_top5_hits_100"].agg(
            median="median", q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75), n_pairs="size"
        ).reindex(SIZES)
        x = np.arange(len(SIZES))
        ax.vlines(x, data.q25, data.q75, lw=4, color=COLORS[dim], alpha=0.55)
        ax.plot(x, data["median"], MARKERS[dim] + "-", color=COLORS[dim], lw=1.4)
        ax.axhline(0, color="0.3", linestyle="--", lw=0.8)
        ax.set_xticks(x, labels=SIZES)
        ax.set_title(f"{dim} representation")
        ax.set_xlabel("Initial observations")
        if dim == "3D":
            ax.set_ylabel("DFT − SMILES top-500 hits")
    fig.tight_layout()
    save_figure(fig, folder, "top500_hit_gain_median_iqr")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=repo_root())
    parser.add_argument("--input-dir", type=Path)
    args = parser.parse_args()
    root = args.repo.resolve()
    folder = (args.input_dir or root / "results/analysis/paper_figures").resolve()
    needed = ("table_2_paired_effects.csv", "matched_design_metrics.csv")
    if not all((folder / f).is_file() for f in needed):
        raise FileNotFoundError("Run 01_prepare_paper_metrics.py first")
    effects = pd.read_csv(folder / needed[0])
    paired = pd.read_csv(folder / needed[1])
    figure_style()
    draw_paired_score_figure(effects, folder)
    draw_practical_figure(effects, folder)
    draw_hit_count_figure(paired, folder)
    print(f"Saved three PDF/PNG figure pairs to {folder}")


if __name__ == "__main__":
    main()
