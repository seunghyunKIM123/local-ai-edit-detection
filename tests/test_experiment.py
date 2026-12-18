"""Small regression tests. No downloads, GPU or COCO files are required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from local_edits.benchmark import CONDITIONS, METHODS, PROTOCOL, ROOT, read_csv, sources
from local_edits.metrics import paired, rank_auc, source_records, weights_by_source
from local_edits.scoring import aggregate_rdd
from local_edits.windows import boxes, coverage, local_scores


class BenchmarkTests(unittest.TestCase):
    def test_manifest(self):
        records = sources()
        self.assertEqual(len(records) * len(CONDITIONS), 85680)
        self.assertEqual(len(set(CONDITIONS)), 24)
        self.assertEqual(CONDITIONS[12], "reference")
        self.assertEqual(sum(s.split != "development" for s in records), 3510)
        self.assertEqual(sum(s.split == "development" for s in records),
                         PROTOCOL["local_consistency"]["moments"]["fitting_reference_count"])
        for s in records:
            self.assertTrue(all(p.strip() for p in s.prompts.values()))
            self.assertEqual(len(bytes.fromhex(s.decoded_rgb_sha256)), 32)

    def test_incomplete_run(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Missing 3570 sources"):
                source_records(Path(directory))

    def test_published_counts(self):
        rows = read_csv(ROOT / "published" / "score_increases.csv")
        self.assertEqual(len(rows), 2 * 4 * len(METHODS) * 23)
        for r in rows:
            n, increased, tied = (int(r[k]) for k in ("sources", "increased", "tied"))
            self.assertLessEqual(increased + tied, n)
            self.assertAlmostEqual(increased / n, float(r["fraction_increased"]))


class ScoringTests(unittest.TestCase):
    def test_window_grid(self):
        grid = boxes(1024, 683)
        self.assertEqual(len(grid), 54)
        self.assertEqual(grid[0], (0, 0, 224, 224))
        self.assertEqual(grid[-1], (800, 459, 1024, 683))
        self.assertEqual(len(set(grid)), len(grid))
        mask = np.zeros((224, 336), bool)
        mask[:, :112] = True
        np.testing.assert_array_equal(coverage(mask), [0.5, 0])

    def test_best_vae_after_calibration(self):
        result = local_scores([[0.008, 0.005], [0.001, 0.004]])
        self.assertEqual(result["Both raw"], -0.001)
        self.assertAlmostEqual(result["Both standardized"], 0.66043, places=4)
        self.assertEqual(result["winner"], 1)
        with self.assertRaises(ValueError):
            local_scores([[np.nan], [0]])

    def test_rdd_aggregation_order(self):
        parts = [{"image": i, "latent": [i, -i, 0]} for i in (1, 2, 3)]
        self.assertAlmostEqual(aggregate_rdd(parts), -2 * (4 + 4 + 0) / 3)

    def test_auc_and_strict_increase(self):
        positive = np.array([[0, 2], [1, 1], [3, 0]])
        negative = np.array([0, 1, 2])
        weights = np.array([[1, 1, 1], [2, 0, 1]])
        expected = []
        for counts in weights:
            p = np.repeat(positive, counts, axis=0).reshape(-1, 1)
            n = np.repeat(negative, counts)
            expected.append(((p > n) + 0.5 * (p == n)).mean())
        np.testing.assert_allclose(rank_auc(positive, negative, weights), expected)
        np.testing.assert_allclose(paired(positive, negative, weights), [1/3, 0.5])

    def test_stratified_bootstrap(self):
        areas = np.array(["large", "small", "small", "medium", "large"])
        weights = weights_by_source(areas, 100)
        np.testing.assert_array_equal(weights[0], np.ones(len(areas)))
        for a in set(areas):
            selected = areas == a
            self.assertTrue((weights[:, selected].sum(axis=1) == selected.sum()).all())


if __name__ == "__main__":
    unittest.main()
