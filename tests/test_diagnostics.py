import unittest

import numpy as np
from sklearn.metrics import silhouette_score as scikit_learn_silhouette

from geowindow.clustering import kmeans
from geowindow.diagnostics import (
    kmeans_for_each_k,
    map_score,
    silhouette_score
)
from geowindow.export import NODATA, labels_to_raster
from geowindow.focal import focal_mean


class TestKmeansForEachK(unittest.TestCase):

    def setUp(self):
        # Three clear groups of 20 pixels, around 0, 10 and 20.
        random = np.random.default_rng(0)
        centres = np.repeat([0.0, 10.0, 20.0], 20)
        self.table = (centres + random.normal(0, 0.5, 60)).reshape(-1, 1)

    def test_one_result_per_number_of_groups(self):
        results = kmeans_for_each_k(self.table, range(2, 5))

        self.assertEqual(list(results), [2, 3, 4])

        for n_clusters, result in results.items():
            self.assertEqual(len(np.unique(result.labels)), n_clusters)

    def test_elbow_is_at_the_true_number_of_groups(self):
        results = kmeans_for_each_k(self.table, range(1, 6))
        errors = [result.inertia for result in results.values()]

        # drops[0] is the gain from 1 to 2 groups, drops[1] from 2 to 3...
        drops = -np.diff(errors)

        # Going from 2 to 3 groups helps far more than from 3 to 4.
        self.assertGreater(drops[1], 10 * drops[2])

    def test_scale_is_passed_on(self):
        result = kmeans_for_each_k(self.table, [3], scale=False)[3]
        expected = kmeans(self.table, 3, scale=False)

        self.assertEqual(result.inertia, expected.inertia)

    def test_nothing_to_try(self):
        with self.assertRaises(ValueError):
            kmeans_for_each_k(self.table, [])

    def test_single_number_instead_of_several(self):
        with self.assertRaisesRegex(TypeError, "several numbers"):
            kmeans_for_each_k(self.table, 3)

    def test_invalid_number_of_groups(self):
        with self.assertRaises(ValueError):
            kmeans_for_each_k(self.table, [0, 2])


class TestSilhouette(unittest.TestCase):

    def setUp(self):
        self.table = np.array([[5.0], [7.0], [50.0], [52.0]])
        self.labels = np.array([0, 0, 1, 1])

        # A larger, messy table with overlapping groups.
        random = np.random.default_rng(1)
        self.messy = random.normal(size=(1200, 3))
        self.messy_labels = kmeans(self.messy, 4).labels

    def test_example_calculated_by_hand(self):
        expected = (44 / 46 + 42 / 44 + 42 / 44 + 44 / 46) / 4

        result = silhouette_score(self.table, self.labels, scale=False)

        self.assertAlmostEqual(result, expected)

    def test_matches_scikit_learn(self):
        expected = scikit_learn_silhouette(self.messy, self.messy_labels)

        result = silhouette_score(self.messy, self.messy_labels, scale=False)

        self.assertAlmostEqual(result, expected)

    def test_wrong_groups_score_below_zero(self):
        wrong = np.array([0, 1, 0, 1])

        self.assertLess(silhouette_score(self.table, wrong), 0)

    def test_pixel_alone_in_its_group_scores_zero(self):
        labels = np.array([0, 1, 1])
        table = np.array([[0.0], [10.0], [10.0]])

        # The scores are 0, 1 and 1.
        self.assertAlmostEqual(silhouette_score(table, labels), 2 / 3)

    def test_identical_pixels_score_zero(self):
        self.assertEqual(silhouette_score(np.ones((4, 1)), self.labels), 0)

    def test_same_seed_gives_same_score(self):
        scores = [
            silhouette_score(self.messy, self.messy_labels, 100, seed=seed)
            for seed in (0, 0, 1)
        ]

        self.assertEqual(scores[0], scores[1])
        self.assertNotEqual(scores[0], scores[2])

    def test_units_do_not_matter_when_scaling(self):
        other_units = self.messy * np.array([1, 1000, 1])

        self.assertAlmostEqual(
            silhouette_score(self.messy, self.messy_labels),
            silhouette_score(other_units, self.messy_labels)
        )

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            silhouette_score(self.table, np.array([0, 1]))

        with self.assertRaises(ValueError):
            silhouette_score(self.table, np.zeros(4, dtype=int))

        with self.assertRaises(ValueError):
            silhouette_score(self.table, self.labels, sample_size=1)

    def test_every_mistake_gives_a_clear_error(self):
        good = {"feature_matrix": self.table, "labels": self.labels}
        with_nan = np.array([[5.0], [np.nan], [50.0], [52.0]])

        # Each case changes one argument into a mistake.
        for change, error, message in (
            ({"feature_matrix": [[1], [2]]}, TypeError, "NumPy array"),
            ({"feature_matrix": with_nan}, ValueError, "NaN"),
            ({"labels": [0, 0, 1, 1]}, TypeError, "whole numbers"),
            ({"labels": self.labels * 1.0}, TypeError, "whole numbers"),
            ({"labels": self.labels - 1}, ValueError, "negative"),
            ({"labels": np.array([0, 1])}, ValueError, "one label"),
            ({"sample_size": 1}, ValueError, "at least 2"),
            ({"sample_size": 2.5}, TypeError, "whole number"),
            ({"seed": -1}, ValueError, "at least 0"),
            ({"seed": "a"}, TypeError, "whole number"),
            ({"scale": "no"}, TypeError, "True or False")
        ):
            with self.subTest(change=change):
                with self.assertRaisesRegex(error, message):
                    silhouette_score(**{**good, **change})


class TestMapScore(unittest.TestCase):

    def test_example_calculated_by_hand(self):
        # 14 of the 17 pairs match, and chance would give one half.
        clean = np.array([[0, 0, 1, 1]] * 3)

        self.assertAlmostEqual(map_score(clean), (14 / 17 - 0.5) / 0.5)

    def test_random_map_scores_about_zero(self):
        random = np.random.default_rng(0)

        score = map_score(random.integers(0, 3, (200, 200)))

        self.assertAlmostEqual(score, 0, delta=0.02)

    def test_chessboard_scores_minus_one(self):
        chessboard = np.indices((4, 4)).sum(axis=0) % 2

        self.assertAlmostEqual(map_score(chessboard), -1)

        # Two squares apart, every pair has the same colour.
        self.assertAlmostEqual(map_score(chessboard, distance=2), 1)

    def test_blank_squares_are_skipped(self):
        clean = np.array([[0, 0, 1, 1]] * 3)
        with_blank_row = np.vstack([clean, np.full((1, 4), NODATA)])

        self.assertEqual(map_score(with_blank_row), map_score(clean))

    def test_group_names_do_not_matter(self):
        labels = np.array([[0, 0, 1], [0, 2, 1]])

        self.assertAlmostEqual(map_score(labels), map_score(labels + 5))

    def test_distance_removes_the_effect_of_the_window(self):
        # Pure noise has no real regions, but blurring makes it look so.
        noise = np.random.default_rng(0).normal(size=(150, 150))
        blurred = focal_mean(noise, 5)
        labels = kmeans(blurred.reshape(-1, 1), 3).labels
        label_raster = labels_to_raster(labels, np.ones((150, 150), bool))

        self.assertGreater(map_score(label_raster, distance=1), 0.4)
        self.assertLess(abs(map_score(label_raster, distance=5)), 0.05)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            map_score(np.array([0, 1]))

        with self.assertRaises(ValueError):
            map_score(np.array([[0, 1]]), distance=0)

        with self.assertRaises(ValueError):
            map_score(np.zeros((3, 3), dtype=int))

        # The map is smaller than the distance, so there are no pairs.
        with self.assertRaises(ValueError):
            map_score(np.array([[0, 1]]), distance=5)

    def test_every_mistake_gives_a_clear_error(self):
        good = np.array([[0, 0, 1], [0, 1, 1]])

        for label_raster, distance, error, message in (
            (good.tolist(), 1, TypeError, "whole numbers"),
            (good * 1.0, 1, TypeError, "whole numbers"),
            (good[0], 1, ValueError, "two-dimensional"),
            (np.where(good == 0, -9999, 1), 1, ValueError, "must be -1"),
            (good, 1.5, TypeError, "whole number"),
            (good, 0, ValueError, "at least 1"),
            (good, 5, ValueError, "5 apart"),
            (good * 0, 1, ValueError, "at least two groups")
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(error, message):
                    map_score(label_raster, distance)


if __name__ == "__main__":
    unittest.main()
