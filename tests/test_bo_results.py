"""Check the compact BO results and their link to the initial designs."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DESIGNS = ROOT / "data/initial_designs"
REPS = ("3d_smiles", "3d_dft", "4d_smiles", "4d_dft")
SIZES = (20, 100, 300, 500, 800, 1000)
RUN_KEYS = ["representation", "n_initial", "design_id"]
RESULT_FILES = (
    "summary_all_runs",
    "history_all_runs",
    "selected_trajectories_all_runs",
    "fit_diagnostics_all_runs",
    "run_configurations_all_runs",
)


def result_path(stem):
    """The exporter writes CSV, or gzip-compressed CSV for larger tables."""
    plain = RESULTS / f"{stem}.csv"
    zipped = RESULTS / f"{stem}.csv.gz"
    if plain.exists():
        return plain
    if zipped.exists():
        return zipped
    raise FileNotFoundError(f"Missing compact results table: {plain} (or .csv.gz)")


class BOResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = {
            name: pd.read_csv(result_path(name))
            for name in RESULT_FILES
        }
        cls.summary = cls.tables["summary_all_runs"]
        cls.history = cls.tables["history_all_runs"]
        cls.selected = cls.tables["selected_trajectories_all_runs"]
        cls.config = cls.tables["run_configurations_all_runs"]

    def test_planned_experiments_and_status(self):
        summary = self.summary
        self.assertEqual(len(summary), 240)
        self.assertFalse(summary.duplicated(RUN_KEYS).any())
        expected = {
            (rep, n, d) for rep in REPS for n in SIZES for d in range(10)
        }
        actual = set(summary[RUN_KEYS].itertuples(index=False, name=None))
        self.assertEqual(actual, expected)
        self.assertTrue(
            summary["run_status"].isin(
                ["complete", "running", "failed", "incomplete", "missing"]
            ).all()
        )

        complete = summary.loc[summary["run_status"] == "complete"]
        self.assertTrue((pd.to_numeric(complete["history_rows"]) == 101).all())
        self.assertTrue((pd.to_numeric(complete["n_bo_reported"]) == 100).all())
        self.assertTrue(
            (pd.to_numeric(complete["last_completed_acquisition"]) == 100).all()
        )
        self.assertTrue(np.isfinite(complete["final_simple_regret"].to_numpy(float)).all())
        self.assertTrue((complete["final_simple_regret"].to_numpy(float) >= -1e-10).all())

    def test_completed_histories(self):
        grouped = dict(tuple(self.history.groupby(RUN_KEYS, sort=False)))
        complete = self.summary.loc[self.summary["run_status"] == "complete"]
        for run in complete.itertuples(index=False):
            key = (run.representation, run.n_initial, run.design_id)
            with self.subTest(run=key):
                self.assertIn(key, grouped)
                history = grouped[key].sort_values("iteration")
                np.testing.assert_array_equal(history["iteration"], np.arange(101))
                regret = history["simple_regret"].to_numpy(dtype=float)
                self.assertTrue(np.isfinite(regret).all())
                self.assertTrue((np.diff(regret) <= 1e-8).all())

    def test_saved_selections_match_initial_designs(self):
        groups = dict(tuple(self.selected.groupby(RUN_KEYS, sort=False)))
        history_groups = dict(tuple(self.history.groupby(RUN_KEYS, sort=False)))
        for run in self.summary.itertuples(index=False):
            key = (run.representation, run.n_initial, run.design_id)
            if run.run_status == "missing":
                continue
            with self.subTest(run=key):
                self.assertIn(key, groups)
                selected = groups[key].sort_values("sequence_position")
                indices = selected["pool_index"].to_numpy(dtype=np.int64)
                self.assertEqual(len(np.unique(indices)), len(indices))
                self.assertTrue(np.all((indices >= 0) & (indices < 9969)))
                np.testing.assert_array_equal(
                    selected["sequence_position"].to_numpy(dtype=np.int64),
                    np.arange(len(selected)),
                )

                design_path = (
                    DESIGNS / f"ninit_{run.n_initial:04d}"
                    / f"design_{run.design_id:03d}.npz"
                )
                with np.load(design_path, allow_pickle=False) as data:
                    starting_indices = data["indices"].reshape(-1)
                np.testing.assert_array_equal(indices[:run.n_initial], starting_indices)
                self.assertTrue((selected["phase"].iloc[:run.n_initial] == "initial").all())

                if run.run_status == "complete":
                    self.assertEqual(len(indices), run.n_initial + 100)
                    acquisitions = selected.iloc[run.n_initial:]
                    self.assertTrue((acquisitions["phase"] == "bo_acquisition").all())
                    np.testing.assert_array_equal(
                        acquisitions["acquisition_number"].to_numpy(dtype=np.int64),
                        np.arange(1, 101),
                    )
                    if key in history_groups:
                        history = history_groups[key].sort_values("iteration")
                        np.testing.assert_array_equal(
                            history.iloc[:100]["selected_index"].to_numpy(dtype=np.int64),
                            indices[run.n_initial:],
                        )

    def test_shared_initializations_across_representations(self):
        groups = dict(tuple(self.selected.groupby(RUN_KEYS, sort=False)))
        for n in SIZES:
            for d in range(10):
                reference = groups.get(("3d_smiles", n, d))
                if reference is None:
                    continue
                reference_indices = reference.sort_values("sequence_position")[
                    "pool_index"
                ].to_numpy(dtype=np.int64)[:n]
                for rep in REPS[1:]:
                    group = groups.get((rep, n, d))
                    if group is None:
                        continue
                    with self.subTest(representation=rep, n_initial=n, design=d):
                        initial = group.sort_values("sequence_position")[
                            "pool_index"
                        ].to_numpy(dtype=np.int64)[:n]
                        np.testing.assert_array_equal(initial, reference_indices)

    def test_recorded_bo_settings(self):
        config = self.config
        self.assertFalse(config.duplicated(RUN_KEYS).any())
        self.assertTrue((pd.to_numeric(config["n_bo"]) == 100).all())
        self.assertTrue((pd.to_numeric(config["refit_every"]) == 1).all())
        self.assertTrue((pd.to_numeric(config["acquisition_batch"]) == 500).all())
        self.assertTrue((config["kernel"] == "matern52").all())
        self.assertTrue((config["direction"] == "minimize").all())


if __name__ == "__main__":
    unittest.main()
