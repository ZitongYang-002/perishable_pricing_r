"""Minimal regression tests for the assignment-2 pipeline."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src2"))

from data import LABEL, build_matrices, load_all, load_valid_decisions, metrics, split_frames  # noqa: E402
from models import Partition  # noqa: E402


class TestData(unittest.TestCase):
    def test_row_counts(self):
        self.assertEqual(len(load_all()), 20160)
        self.assertEqual(len(load_valid_decisions()), 16491)

    def test_metrics(self):
        m = metrics([1, 2, 3], [1, 2, 5])
        self.assertAlmostEqual(m["MAE"], 2 / 3, places=3)
        self.assertAlmostEqual(m["RMSE"], np.sqrt(4 / 3), places=3)
        self.assertAlmostEqual(m["WAPE"], 2 / 6, places=4)

    def test_matrices_shape(self):
        tr, va, te = split_frames(load_valid_decisions())
        Xtr, Xva, Xte, names = build_matrices(tr, va, te)
        self.assertEqual(Xtr.shape[1], len(names))
        self.assertEqual(Xtr.shape[0], len(tr))
        self.assertEqual(Xte.shape[0], len(te))


class TestPartition(unittest.TestCase):
    def test_unseen_cell_falls_back(self):
        df = pd.DataFrame({"a": ["x", "x", "y"], "b": [1, 1, 2]})
        p = Partition(["a", "b"]).fit(df, [2.0, 4.0, 10.0])
        out = p.predict(pd.DataFrame({"a": ["x", "z"], "b": [1, 9]}))
        self.assertAlmostEqual(out[0], 3.0, places=5)
        self.assertAlmostEqual(out[1], 16 / 3, places=5)  # parent 'z' missing -> global mean


if __name__ == "__main__":
    unittest.main()
