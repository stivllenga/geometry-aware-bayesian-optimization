"""Compare each BO hit count with random acquisition from the same remaining pool.

The random baseline uses the exact initial design for that experiment. Random
selections are made without replacement, and the same simulated baseline is
used for the SMILES and DFT branches of a matched design.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures"))
from analysis_shared import N_BO, RUN_KEYS, completed_runs, load_pool, load_runs, repo_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=repo_root())
    parser.add_argument("--draws", type=int, default=1000,
                        help="Random sequences per initial design (default: 1000)")
    args = parser.parse_args()
    if args.draws < 100:
        raise ValueError("Use at least 100 random sequences for the reference distribution")
    root = args.repo.resolve()
    output = root / "results/analysis/supporting_information/04_random_controls"
    output.mkdir(parents=True, exist_ok=True)
    pool = load_pool(root)
    status, selections = load_runs(root)
    complete = completed_runs(status)
    elite = np.zeros(len(pool), dtype=bool)
    elite[np.argsort(pool.homolumogap.to_numpy(), kind="stable")[:500]] = True

    # Cache the null distribution so matched branches share the same control.
    reference = {}
    for n, design in complete[["n_initial", "design_id"]].drop_duplicates().itertuples(index=False):
        path = root / f"data/initial_designs/ninit_{n:04d}/design_{design:03d}.npz"
        with np.load(path, allow_pickle=False) as z:
            initial = z["indices"].astype(int).reshape(-1)
        available = np.setdiff1d(np.arange(len(pool)), initial, assume_unique=True)
        available_hits = elite[available]
        rng = np.random.default_rng(2026 + 1000 * n + design)
        random_counts = np.empty(args.draws, dtype=int)
        random_t10 = np.empty(args.draws, dtype=int)
        for b in range(args.draws):
            drawn = rng.choice(available, size=N_BO, replace=False)
            hit_steps = np.flatnonzero(elite[drawn]) + 1
            random_counts[b] = len(hit_steps)
            random_t10[b] = int(hit_steps[9]) if len(hit_steps) >= 10 else N_BO + 1
        reference[(n, design)] = (random_counts, random_t10, int(available_hits.sum()))

    rows = []
    for key, group in selections.loc[selections.phase.eq("bo_acquisition")].groupby(RUN_KEYS):
        if not ((complete[RUN_KEYS] == key).all(axis=1)).any():
            continue
        rep, n, design = key
        group = group.sort_values("sequence_position")
        if len(group) != N_BO:
            continue
        chosen = group.pool_index.to_numpy(dtype=int)
        hit_steps = np.flatnonzero(elite[chosen]) + 1
        observed_hits = len(hit_steps)
        observed_t10 = int(hit_steps[9]) if observed_hits >= 10 else N_BO + 1
        random_hits, random_t10, k = reference[(n, design)]
        # +1 in numerator and denominator avoids reporting an impossible zero p-value.
        p_more_hits = (np.count_nonzero(random_hits >= observed_hits) + 1) / (len(random_hits) + 1)
        rows.append({
            "representation": rep, "n_initial": n, "design_id": design,
            "random_draws": args.draws,
            "observed_top500_hits": observed_hits,
            "random_mean_top500_hits": float(random_hits.mean()),
            "random_q025_top500_hits": float(np.quantile(random_hits, 0.025)),
            "random_q975_top500_hits": float(np.quantile(random_hits, 0.975)),
            "random_expected_top500_hits": N_BO * k / (len(pool) - n),
            "hit_count_excess_over_random": float(observed_hits - random_hits.mean()),
            "one_sided_random_tail_p": float(p_more_hits),
            "observed_T10_restricted": observed_t10,
            "random_mean_T10_restricted": float(random_t10.mean()),
        })
    table = pd.DataFrame(rows)
    table.to_csv(output / "si_matched_random_search_controls.csv", index=False)
    summary = (table.groupby(["representation", "n_initial"], as_index=False)
               .agg(n_runs=("design_id", "size"),
                    mean_observed_hits=("observed_top500_hits", "mean"),
                    mean_random_hits=("random_mean_top500_hits", "mean"),
                    mean_excess_hits=("hit_count_excess_over_random", "mean")))
    summary.to_csv(output / "si_random_control_summary.csv", index=False)
    print(f"Compared {len(table)} completed runs with matched random selections")
    print(f"Saved random-control tables to {output}")


if __name__ == "__main__":
    main()
