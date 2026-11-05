"""Reconstruct manuscript metrics from the saved 100-step BO trajectories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_shared import (N_BO, REPS, RUN_KEYS, SIZES, SEED, bootstrap_ci,
                             calculate_run_metrics, completed_runs, load_pool,
                             load_runs, repo_root)


METRICS = (
    "discovery_score", "rank_score", "top5_hits_100", "EF100",
    "mean_candidate_regret", "T10_restricted", "T_top1_restricted",
)


def prepare(root, output):
    pool = load_pool(root)
    status, trajectories = load_runs(root)
    complete = completed_runs(status)
    gaps = pool["homolumogap"].to_numpy(dtype=float)

    order = np.argsort(gaps, kind="stable")
    top5 = np.zeros(len(pool), dtype=bool)
    top1 = np.zeros(len(pool), dtype=bool)
    top5[order[:500]] = True
    top1[order[:int(np.ceil(0.01 * len(pool)))]] = True

    tables = []
    discoveries = []
    exclusions = []
    completed = {tuple(row) for row in complete[RUN_KEYS].itertuples(index=False, name=None)}

    for key, group in trajectories.groupby(RUN_KEYS, sort=True):
        if key not in completed:
            continue
        rep, n_initial, design_id = key
        group = group.sort_values("sequence_position")
        init = group.loc[group["phase"].eq("initial")]
        acquired = group.loc[group["phase"].eq("bo_acquisition")]
        if len(init) != n_initial or len(acquired) != N_BO:
            exclusions.append((*key, "Incomplete selection sequence"))
            continue
        if not np.array_equal(init["sequence_position"].to_numpy(dtype=int), np.arange(n_initial)):
            exclusions.append((*key, "Initial selection positions are not consecutive"))
            continue
        if not np.array_equal(acquired["sequence_position"].to_numpy(dtype=int),
                              np.arange(n_initial, n_initial + N_BO)):
            exclusions.append((*key, "Acquisition positions are not consecutive"))
            continue
        init_ids = init["pool_index"].to_numpy(dtype=int)
        chosen = acquired["pool_index"].to_numpy(dtype=int)

        # The stored initial designs are the common starting points for both geometries.
        saved = root / "data/initial_designs" / f"ninit_{n_initial:04d}" / f"design_{design_id:03d}.npz"
        with np.load(saved, allow_pickle=False) as z:
            if not np.array_equal(init_ids, z["indices"].reshape(-1)):
                raise ValueError(f"Initial design differs from saved design: {key}")

        if "homolumogap" in acquired:
            observed = acquired["homolumogap"].to_numpy(dtype=float)
            if not np.allclose(observed, gaps[chosen], rtol=0, atol=3e-5):
                raise ValueError(f"Saved acquisition targets disagree with benchmark: {key}")
        stats = calculate_run_metrics(gaps, init_ids, chosen, top5, top1)
        tables.append(dict(zip(RUN_KEYS, key), **stats))
        for step, molecule in enumerate(chosen, 1):
            discoveries.append({
                "representation": rep, "n_initial": n_initial,
                "design_id": design_id, "acquisition": step,
                "pool_index": int(molecule), "top5_hit": int(top5[molecule]),
                "top1_hit": int(top1[molecule]),
            })

    metrics = pd.DataFrame(tables)
    if metrics.empty:
        raise RuntimeError("No complete 100-acquisition runs were found")
    metrics = metrics.merge(
        status[RUN_KEYS + ["final_simple_regret", "final_best_y"]],
        on=RUN_KEYS, how="left", validate="one_to_one"
    )
    # Only the same n_initial and design_id can be compared across geometry sources.
    pairs = []
    for dim in ("3d", "4d"):
        a = metrics.loc[metrics.representation.eq(f"{dim}_smiles")].drop(columns="representation")
        b = metrics.loc[metrics.representation.eq(f"{dim}_dft")].drop(columns="representation")
        joined = a.merge(b, on=["n_initial", "design_id"],
                         suffixes=("_smiles", "_dft"), validate="one_to_one")
        joined.insert(0, "descriptor", dim.upper())
        for metric in METRICS:
            joined[f"delta_{metric}"] = joined[f"{metric}_dft"] - joined[f"{metric}_smiles"]
        base = joined["top5_hits_100_smiles"]
        joined["percent_change_top5_hits"] = np.where(
            base > 0, 100 * joined["delta_top5_hits_100"] / base, np.nan
        )
        pairs.append(joined)
    paired = pd.concat(pairs, ignore_index=True)

    absolute = (metrics.groupby(["representation", "n_initial"], as_index=False)
                .agg(n_runs=("design_id", "size"),
                     mean_discovery_score=("discovery_score", "mean"),
                     mean_rank_score=("rank_score", "mean"),
                     mean_top5_hits=("top5_hits_100", "mean"),
                     mean_EF100=("EF100", "mean"),
                     mean_candidate_regret=("mean_candidate_regret", "mean"),
                     mean_T10=("T10_restricted", "mean"),
                     mean_T_top1=("T_top1_restricted", "mean")))

    paired_rows = []
    for (dim, n), group in paired.groupby(["descriptor", "n_initial"], sort=True):
        for i, metric in enumerate(METRICS):
            vals = group[f"delta_{metric}"].to_numpy(dtype=float)
            lo, hi = bootstrap_ci(vals, seed=SEED + n + i + (0 if dim == "3D" else 10000))
            paired_rows.append({
                "descriptor": dim, "n_initial": n, "metric": metric,
                "n_pairs": len(vals), "mean_dft_minus_smiles": float(vals.mean()),
                "median_dft_minus_smiles": float(np.median(vals)),
                "ci95_low": lo, "ci95_high": hi,
                "fraction_dft_higher": float(np.mean(vals > 0)),
            })
    comparison = pd.DataFrame(paired_rows)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "run_metrics.csv", index=False)
    paired.to_csv(output / "matched_design_metrics.csv", index=False)
    absolute.to_csv(output / "table_1_absolute_performance.csv", index=False)
    comparison.to_csv(output / "table_2_paired_effects.csv", index=False)
    pd.DataFrame(discoveries).to_csv(output / "acquisition_hit_flags.csv", index=False)
    pd.DataFrame(exclusions, columns=RUN_KEYS + ["reason"]).to_csv(
        output / "excluded_runs.csv", index=False
    )
    print(f"Completed runs with valid trajectories: {len(metrics)}")
    print(f"Matched SMILES/DFT pairs: {len(paired)}")
    print(f"Output: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=repo_root())
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.repo.resolve()
    output = (args.output or root / "results/analysis/paper_figures").resolve()
    prepare(root, output)


if __name__ == "__main__":
    main()
