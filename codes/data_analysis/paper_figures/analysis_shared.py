"""Inputs and statistics shared by the paper and supplementary analyses.

The compact results contain one row per selection, including the initial
observations. A BO acquisition is a selection with phase='bo_acquisition'.
The final, non-acquisition history row is never counted as a discovery.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


REPS = ("3d_smiles", "3d_dft", "4d_smiles", "4d_dft")
SIZES = (20, 100, 300, 500, 800, 1000)
RUN_KEYS = ["representation", "n_initial", "design_id"]
N_BO = 100
TOP5_COUNT = 500
TOP1_FRAC = 0.01
SEED = 20260925


def repo_root():
    return Path(__file__).resolve().parents[3]


def read_table(results_dir, name):
    for suffix in (".csv", ".csv.gz"):
        filename = Path(results_dir) / (name + suffix)
        if filename.is_file():
            return pd.read_csv(filename)
    raise FileNotFoundError(f"Missing {name}.csv (or .csv.gz) in {results_dir}")


def check_columns(data, required, name):
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")


def load_pool(root):
    path = Path(root) / "data/processed/pcqm4mv2_benchmark_final.csv"
    pool = pd.read_csv(path).sort_values("pool_index").reset_index(drop=True)
    check_columns(pool, ("pool_index", "smiles", "homolumogap"), path.name)
    ids = pool["pool_index"].to_numpy(dtype=int)
    if not np.array_equal(ids, np.arange(len(pool))):
        raise ValueError("The benchmark must have consecutive pool indices starting at zero")
    values = pool["homolumogap"].to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("The HOMO-LUMO gap column contains missing or infinite values")
    if pool["smiles"].isna().any():
        raise ValueError("The benchmark contains missing SMILES strings")
    return pool


def load_runs(root):
    results = Path(root) / "results"
    status = read_table(results, "summary_all_runs")
    selected = read_table(results, "selected_trajectories_all_runs")
    check_columns(status, RUN_KEYS + ["run_status"], "summary_all_runs")
    check_columns(selected, RUN_KEYS + ["phase", "sequence_position", "pool_index"],
                  "selected_trajectories_all_runs")
    if status.duplicated(RUN_KEYS).any():
        raise ValueError("There are duplicated run IDs in the results summary")
    return status, selected


def completed_runs(status):
    return status.loc[status["run_status"].eq("complete"), RUN_KEYS].copy()


def acquisitions(selected, complete=None):
    rows = selected.loc[selected["phase"].eq("bo_acquisition")].copy()
    if complete is not None:
        rows = rows.merge(complete, on=RUN_KEYS, how="inner", validate="many_to_one")
    rows["sequence_position"] = pd.to_numeric(rows["sequence_position"])
    rows["pool_index"] = pd.to_numeric(rows["pool_index"]).astype(int)
    rows.sort_values(RUN_KEYS + ["sequence_position"], inplace=True)
    return rows


def restricted_time(hit_flags, count=1):
    hits = np.flatnonzero(np.asarray(hit_flags, dtype=bool)) + 1
    return int(hits[count - 1]) if len(hits) >= count else N_BO + 1


def bootstrap_ci(values, seed=SEED, iterations=3000):
    """Percentile CI from resampling matched designs, not molecule selections."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    samples = rng.choice(x, size=(iterations, len(x)), replace=True)
    return tuple(float(v) for v in np.quantile(samples.mean(axis=1), (0.025, 0.975)))


def calculate_run_metrics(gaps, initial, selected, top5, top1):
    """The same candidate-pool baselines used in the manuscript analysis.

    Random and oracle reference distributions exclude the initial observations.
    The score based on top-5% hits integrates the full 100-step discovery curve.
    """
    initial = np.asarray(initial, dtype=int)
    chosen = np.asarray(selected, dtype=int)
    if len(chosen) != N_BO or len(np.unique(chosen)) != N_BO:
        raise ValueError("A completed run must have 100 unique BO acquisitions")
    if np.any(chosen < 0) or np.any(chosen >= len(gaps)):
        raise ValueError("A selected molecule is outside the benchmark pool")
    if len(np.unique(initial)) != len(initial) or np.intersect1d(chosen, initial).size:
        raise ValueError("Initial molecules overlap with the acquired molecules")

    remaining = np.ones(len(gaps), dtype=bool)
    remaining[initial] = False
    candidate_indices = np.flatnonzero(remaining)
    candidate_gaps = gaps[candidate_indices]
    m = len(candidate_indices)

    hit5 = top5[chosen]
    hit1 = top1[chosen]
    k5 = int(top5[candidate_indices].sum())
    chance = k5 / m
    steps = np.arange(1, N_BO + 1, dtype=float)
    expected_random = steps * chance
    expected_oracle = np.minimum(steps, k5)
    denominator = (expected_oracle - expected_random).sum()
    score = ((np.cumsum(hit5) - expected_random).sum() / denominator
             if denominator > 0 else np.nan)

    ranks = rankdata(candidate_gaps, method="average") - 1.0
    index_to_rank = np.full(len(gaps), np.nan)
    index_to_rank[candidate_indices] = ranks / max(m - 1, 1)
    mean_rank = float(np.mean(index_to_rank[chosen]))
    oracle_mean = float(np.arange(N_BO).mean() / max(m - 1, 1))
    rank_score = ((0.5 - mean_rank) / (0.5 - oracle_mean)
                  if oracle_mean < 0.5 else np.nan)

    return {
        "discovery_score": float(score),
        "rank_score": float(rank_score),
        "EF100": float(hit5.sum() / (N_BO * chance)) if chance else np.nan,
        "top5_hits_100": int(hit5.sum()),
        "top1_hits_100": int(hit1.sum()),
        "T5_restricted": restricted_time(hit5, 5),
        "T10_restricted": restricted_time(hit5, 10),
        "T15_restricted": restricted_time(hit5, 15),
        "T_top1_restricted": restricted_time(hit1, 1),
        "mean_candidate_regret": float(np.mean(gaps[chosen] - candidate_gaps.min())),
        "top5_random_probability": float(chance),
        "K5_remaining": k5,
    }


def figure_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelsize": 10, "legend.fontsize": 8,
        "pdf.fonttype": 42, "savefig.bbox": "tight",
    })
