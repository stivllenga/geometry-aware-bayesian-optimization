"""Describe completed BO runs and paired SMILES/DFT geometry effects."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[4]
REPRESENTATIONS = ("3d_smiles", "3d_dft", "4d_smiles", "4d_dft")


def read_table(root, stem):
    for suffix in (".csv", ".csv.gz"):
        path = root / (stem + suffix)
        if path.is_file():
            return pd.read_csv(path)
    raise FileNotFoundError(f"Neither {stem}.csv nor {stem}.csv.gz was found in {root}")


def grouped_statistics(df, keys, column):
    return (
        df.groupby(keys, dropna=False)[column]
        .agg(n="count", mean="mean", std="std", median="median", minimum="min", maximum="max")
        .reset_index()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=PROJECT / "results")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.results_root.expanduser().resolve()
    output = (args.output_dir or root / "analysis/supporting_information/01_bo_robustness").expanduser().resolve()

    summary = read_table(root, "summary_all_runs")
    history = read_table(root, "history_all_runs")
    for name, table, columns in (
        ("summary", summary, {"representation", "n_initial", "design_id", "run_status", "final_simple_regret"}),
        ("history", history, {"representation", "n_initial", "design_id", "run_status", "iteration", "simple_regret"}),
    ):
        missing = columns - set(table.columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {sorted(missing)}")

    statuses = (
        summary.groupby(["representation", "n_initial", "run_status"], dropna=False)
        .size().rename("n_runs").reset_index()
    )
    complete = summary.loc[summary["run_status"].eq("complete")].copy()
    complete["final_simple_regret"] = pd.to_numeric(complete["final_simple_regret"], errors="coerce")
    complete["final_best_y"] = pd.to_numeric(complete.get("final_best_y"), errors="coerce")
    complete = complete.dropna(subset=["final_simple_regret"])
    if complete.duplicated(["representation", "n_initial", "design_id"]).any():
        raise ValueError("Duplicate completed configurations in summary_all_runs")

    per_representation = grouped_statistics(
        complete, ["representation", "n_initial"], "final_simple_regret"
    ).rename(columns={"n": "n_complete", "mean": "mean_final_regret", "std": "std_final_regret", "median": "median_final_regret", "minimum": "min_final_regret", "maximum": "max_final_regret"})
    hits = (
        complete.assign(found_optimum=complete["final_simple_regret"].le(1e-12))
        .groupby(["representation", "n_initial"])["found_optimum"]
        .mean().rename("fraction_found_global_optimum").reset_index()
    )
    per_representation = per_representation.merge(hits, on=["representation", "n_initial"], how="left")

    pairs = []
    for dimension in ("3d", "4d"):
        a = complete.loc[complete["representation"].eq(f"{dimension}_smiles"), ["n_initial", "design_id", "final_simple_regret", "final_best_y"]]
        b = complete.loc[complete["representation"].eq(f"{dimension}_dft"), ["n_initial", "design_id", "final_simple_regret", "final_best_y"]]
        joined = a.merge(b, on=["n_initial", "design_id"], suffixes=("_smiles", "_dft"), validate="one_to_one")
        joined.insert(0, "representation_dimension", dimension)
        joined["regret_dft_minus_smiles"] = joined["final_simple_regret_dft"] - joined["final_simple_regret_smiles"]
        joined["best_gap_dft_minus_smiles"] = joined["final_best_y_dft"] - joined["final_best_y_smiles"]
        pairs.append(joined)
    paired = pd.concat(pairs, ignore_index=True)
    paired_summary = grouped_statistics(
        paired, ["representation_dimension", "n_initial"], "regret_dft_minus_smiles"
    ).rename(columns={"n": "n_pairs", "mean": "mean_regret_dft_minus_smiles", "std": "std_regret_dft_minus_smiles", "median": "median_regret_dft_minus_smiles", "minimum": "min_regret_dft_minus_smiles", "maximum": "max_regret_dft_minus_smiles"})
    fractions = (
        paired.assign(dft_better=paired["regret_dft_minus_smiles"].lt(0))
        .groupby(["representation_dimension", "n_initial"])["dft_better"]
        .mean().rename("fraction_pairs_dft_lower_regret").reset_index()
    )
    paired_summary = paired_summary.merge(fractions, on=["representation_dimension", "n_initial"])

    complete_keys = complete[["representation", "n_initial", "design_id"]]
    hist_complete = history.merge(
        complete_keys, on=["representation", "n_initial", "design_id"], how="inner", validate="many_to_one"
    ).copy()
    hist_complete["iteration"] = pd.to_numeric(hist_complete["iteration"], errors="coerce")
    hist_complete["simple_regret"] = pd.to_numeric(hist_complete["simple_regret"], errors="coerce")
    hist_complete = hist_complete.dropna(subset=["iteration", "simple_regret"])
    convergence = grouped_statistics(
        hist_complete, ["representation", "n_initial", "iteration"], "simple_regret"
    ).rename(columns={"n": "n_runs", "mean": "mean_simple_regret", "std": "std_simple_regret", "median": "median_simple_regret", "minimum": "min_simple_regret", "maximum": "max_simple_regret"})

    output.mkdir(parents=True, exist_ok=True)
    outputs = {
        "run_status_counts.csv": statuses,
        "final_regret_by_representation.csv": per_representation,
        "matched_geometry_pairs.csv": paired,
        "matched_geometry_summary.csv": paired_summary,
        "convergence_summary.csv": convergence,
    }
    for name, frame in outputs.items():
        target = output / name
        frame.to_csv(target, index=False)
        print(f"{name}: {len(frame)} rows")

    print(f"Completed runs analysed: {len(complete)}/{len(summary)}")
    print(f"Matched 3D/4D geometry pairs: {len(paired)}")
    print(f"Analysis saved to: {output}")


if __name__ == "__main__":
    main()
