"""Check the molecular pool and its four benchmark descriptor matrices."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
POOL_FILE = ROOT / "data/processed/pcqm4mv2_benchmark_final.csv"
REP_DIR = ROOT / "data/representations"
REPS = ("3d_smiles", "3d_dft", "4d_smiles", "4d_dft")
N_MOLECULES = 9969
N_FEATURES = 1431


class RepresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not POOL_FILE.is_file():
            raise FileNotFoundError(f"Benchmark metadata not found: {POOL_FILE}")
        cls.pool = pd.read_csv(POOL_FILE)

    def test_benchmark_pool(self):
        pool = self.pool
        self.assertEqual(len(pool), N_MOLECULES)
        self.assertTrue({"pool_index", "smiles", "homolumogap"}.issubset(pool.columns))

        ids = pool["pool_index"].to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(ids, np.arange(N_MOLECULES))
        self.assertTrue(pool["smiles"].notna().all())
        self.assertTrue(np.isfinite(pool["homolumogap"].to_numpy(dtype=float)).all())

    def test_descriptor_matrices(self):
        paths = [REP_DIR / f"{name}_benchmark.npz" for name in REPS]
        present = [path.exists() for path in paths]

        if not any(present):
            self.skipTest(
                "The four descriptor archives are not in this checkout. "
                "Add them to data/representations to enable this test."
            )

        missing = [str(path) for path in paths if not path.is_file()]
        self.assertFalse(missing, f"Missing representation archives: {missing}")

        expected_ids = self.pool["pool_index"].to_numpy(dtype=np.int64)
        for name, path in zip(REPS, paths):
            with self.subTest(representation=name):
                with np.load(path, allow_pickle=False) as data:
                    self.assertTrue({"X", "ids"}.issubset(data.files))
                    X = data["X"]
                    ids = data["ids"].astype(np.int64)

                self.assertEqual(X.shape, (N_MOLECULES, N_FEATURES))
                np.testing.assert_array_equal(ids, expected_ids)
                self.assertTrue(np.issubdtype(X.dtype, np.number))
                self.assertTrue(np.isfinite(X).all(), f"Nonfinite values in {name}")


if __name__ == "__main__":
    unittest.main()
