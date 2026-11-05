"""Summarise convergence, fit failures and running time for the supplementary tables."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures"))
from analysis_shared import (RUN_KEYS, completed_runs, figure_style, read_table,
                             repo_root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=repo_root())
    args = p.parse_args()
    root = args.repo.resolve()
    out = root / "results/analysis/supporting_information/01_bo_robustness"
    out.mkdir(parents=True, exist_ok=True)

    runs = read_table(root / "results", "summary_all_runs")
    hist = read_table(root / "results", "history_all_runs")
    fits = read_table(root / "results", "fit_diagnostics_all_runs")
    complete = completed_runs(runs)
    hist = hist.merge(complete, on=RUN_KEYS, validate="many_to_one")
    fits = fits.merge(complete, on=RUN_KEYS, validate="many_to_one")
    hist["iteration"] = pd.to_numeric(hist["iteration"])
    hist["simple_regret"] = pd.to_numeric(hist["simple_regret"])

    curve = (hist.groupby(["representation", "n_initial", "iteration"], as_index=False)
             .agg(mean_regret=("simple_regret", "mean"),
                  median_regret=("simple_regret", "median"),
                  sd_regret=("simple_regret", "std"),
                  n_runs=("simple_regret", "count")))
    curve.to_csv(out / "si_convergence.csv", index=False)
    status = runs.groupby(["representation", "n_initial", "run_status"]).size().rename("n_runs").reset_index()
    status.to_csv(out / "si_run_status.csv", index=False)

    fits["fit_time_s"] = pd.to_numeric(fits["fit_time_s"], errors="coerce")
    fits["fallback"] = fits["used_warm_start_fallback"].astype(str).str.lower().eq("true")
    fit_summary = (fits.groupby(["representation", "n_initial"], as_index=False)
                   .agg(n_fit_records=("bo_state", "count"),
                        n_fallbacks=("fallback", "sum"),
                        median_fit_time_s=("fit_time_s", "median"),
                        total_fit_time_s=("fit_time_s", "sum")))
    fit_summary.to_csv(out / "si_gp_fit_summary.csv", index=False)
    fits.groupby(["representation", "n_initial", "optimizer"]).size().rename("count").reset_index().to_csv(
        out / "si_fit_optimizers.csv", index=False
    )

    figure_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True)
    for ax, rep in zip(axes.flat, ("3d_smiles", "3d_dft", "4d_smiles", "4d_dft")):
        for n, group in curve.loc[curve.representation.eq(rep)].groupby("n_initial"):
            ax.plot(group.iteration, group.mean_regret, lw=1.1, label=f"N={n}")
        ax.set_title(rep.replace("_", " "))
        ax.set_xlabel("BO acquisitions")
        ax.set_ylabel("Mean simple regret (eV)")
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "si_convergence.pdf")
    fig.savefig(out / "si_convergence.png", dpi=250)
    plt.close(fig)
    print(f"Saved supplementary BO checks to {out}")


if __name__ == "__main__":
    main()
