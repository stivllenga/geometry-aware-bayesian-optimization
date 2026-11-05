"""Validate the 60 shared starting sets used in the BO experiments."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ROOT / "data/initial_designs"
POOL_FILE = ROOT / "data/processed/pcqm4mv2_benchmark_final.csv"
INITIAL_SIZES = (20, 100, 300, 500, 800, 1000)
N_DESIGNS = 10


class InitialDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = pd.read_csv(POOL_FILE)
        cls.ids = cls.pool["pool_index"].to_numpy(dtype=np.int64)
        cls.targets = cls.pool["homolumogap"].to_numpy(dtype=np.float64)

    def test_all_60_designs(self):
        found = 0
        for size in INITIAL_SIZES:
            for design in range(N_DESIGNS):
                path = DESIGNS / f"ninit_{size:04d}" / f"design_{design:03d}.npz"
                with self.subTest(n_initial=size, design_id=design):
                    self.assertTrue(path.is_file(), f"Missing initial design: {path}")
                    with np.load(path, allow_pickle=False) as data:
                        self.assertIn("indices", data.files)
                        indices = np.asarray(data["indices"], dtype=np.int64).reshape(-1)
                        saved_ids = data["ids"] if "ids" in data.files else None
                        saved_targets = data["y"] if "y" in data.files else None

                    self.assertEqual(len(indices), size)
                    self.assertEqual(len(np.unique(indices)), size)
                    self.assertTrue(np.all((indices >= 0) & (indices < len(self.ids))))
                    if saved_ids is not None:
                        np.testing.assert_array_equal(saved_ids, self.ids[indices])
                    if saved_targets is not None:
                        # The saved designs store targets as float32.
                        np.testing.assert_allclose(
                            saved_targets, self.targets[indices], rtol=0, atol=2e-5
                        )
                    found += 1
        self.assertEqual(found, 60)


if __name__ == "__main__":
    unittest.main()
