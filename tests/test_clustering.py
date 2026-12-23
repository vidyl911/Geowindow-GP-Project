import unittest
import warnings

import numpy as np

from geowindow.clustering import _improve_groups, _move_best_batch, kmeans


def total_error(data, labels):
    """Independent calculation of the K-Means error."""

    return sum(
        ((data[labels == group] - data[labels == group].mean(axis=0)) ** 2)
        .sum()
        for group in np.unique(labels)
    )


class TestKMeans(unittest.TestCase):

    def setUp(self):
        # Three clearly separate groups of 20 points each.
        noise = np.random.default_rng(0).normal(scale=0.1, size=(60, 2))
        self.expected = np.repeat([0, 1, 2], 20)
        middles = np.array([[0, 0], [5, 5], [10, 0]])
        self.separate = middles[self.expected] + noise

        # Points without clear groups, which are harder to divide.
        self.mixed = np.random.default_rng(1).normal(size=(80, 3))

    def test_finds_clearly_separate_groups(self):
        result = kmeans(self.separate, 3)

        np.testing.assert_array_equal(result.labels, self.expected)
        self.assertTrue(result.converged)

    def test_centres_are_averages_in_original_units(self):
        result = kmeans(self.separate, 3)

        for group in range(3):
            np.testing.assert_allclose(
                result.centres[group],
                self.separate[self.expected == group].mean(axis=0)
            )

    def test_inertia_matches_independent_calculation(self):
        result = kmeans(self.mixed, 5, scale=False)

        self.assertAlmostEqual(
            result.inertia, total_error(self.mixed, result.labels)
        )

    def test_no_single_move_lowers_the_error(self):
        result = kmeans(self.mixed, 5, scale=False)
        lowest = total_error(self.mixed, result.labels)

        for row in range(len(self.mixed)):
            for group in range(5):
                moved = result.labels.copy()
                moved[row] = group

                self.assertGreaterEqual(
                    total_error(self.mixed, moved), lowest - 1e-9
                )

    def test_hartigan_improves_what_nearest_centre_accepts(self):
        # 6 is closest to its own centre (3), so the usual rule stops with
        # error 18. Moving it gives {0} and {6, 11}, with error 12.5.
        data = np.array([[0.0], [6.0], [11.0]])
        start = np.array([0, 0, 1])

        labels, _, finished = _improve_groups(data, start, 2, 10)

        self.assertTrue(finished)
        np.testing.assert_array_equal(labels, [0, 1, 1])
        self.assertAlmostEqual(total_error(data, labels), 12.5)

    def test_batch_is_halved_when_it_does_not_help(self):
        # Moving both 6 and 0 would empty group 0. Moving only 6 helps.
        data = np.array([[0.0], [6.0], [11.0]])
        labels = np.array([0, 0, 1])
        targets = np.array([1, 1, 0])
        movers = np.array([1, 0])

        # An empty group must be rejected before its average is calculated,
        # because that would give a warning.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = _move_best_batch(data, labels, targets, movers, 2)

        np.testing.assert_array_equal(result, [0, 1, 1])

    def test_moves_that_raise_the_error_are_rejected(self):
        data = np.array([[0.0], [1.0], [10.0], [11.0]])
        labels = np.array([0, 0, 1, 1])
        targets = np.array([1, 1, 0, 0])

        result = _move_best_batch(data, labels, targets, np.array([0]), 2)

        self.assertIsNone(result)

    def test_same_input_gives_same_result(self):
        first = kmeans(self.mixed, 4)
        second = kmeans(self.mixed, 4)

        np.testing.assert_array_equal(first.labels, second.labels)

    def test_groups_are_numbered_by_first_feature(self):
        result = kmeans(self.mixed, 5)

        self.assertTrue((np.diff(result.centres[:, 0]) >= 0).all())

    def test_every_group_has_members(self):
        for n_clusters in range(1, 11):
            with self.subTest(n_clusters=n_clusters):
                result = kmeans(self.mixed, n_clusters)

                self.assertEqual(
                    len(np.unique(result.labels)), n_clusters
                )

    def test_scaling_makes_units_irrelevant(self):
        in_other_units = self.mixed * [1, 1000, 0.01]

        np.testing.assert_array_equal(
            kmeans(self.mixed, 4).labels,
            kmeans(in_other_units, 4).labels
        )

    def test_constant_feature_has_no_effect(self):
        with_constant = np.column_stack(
            [self.mixed, np.full(len(self.mixed), 0.1)]
        )

        np.testing.assert_array_equal(
            kmeans(self.mixed, 4).labels,
            kmeans(with_constant, 4).labels
        )

    def test_one_cluster_and_one_cluster_per_row(self):
        self.assertTrue((kmeans(self.mixed, 1).labels == 0).all())

        result = kmeans(self.mixed, len(self.mixed))
        self.assertAlmostEqual(result.inertia, 0)

    def test_iteration_limit_is_reported(self):
        result = kmeans(self.mixed, 5, max_iterations=1)

        self.assertFalse(result.converged)
        self.assertEqual(result.n_iterations, 1)

    def test_input_is_not_changed(self):
        original = self.mixed.copy()
        kmeans(self.mixed, 3)

        np.testing.assert_array_equal(self.mixed, original)

    def test_too_few_different_rows(self):
        for data in (np.ones((5, 2)), np.array([[0.0], [0.0], [1.0]])):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    kmeans(data, 3)

    def test_missing_values(self):
        self.mixed[0, 0] = np.nan

        with self.assertRaises(ValueError):
            kmeans(self.mixed, 3)

    def test_invalid_numbers(self):
        for n_clusters in (0, -1, 81):
            with self.subTest(n_clusters=n_clusters):
                with self.assertRaises(ValueError):
                    kmeans(self.mixed, n_clusters)

    def test_invalid_types(self):
        for data, n_clusters in (
            ([[1, 2]], 1),
            (np.array([["a"]]), 1),
            (self.mixed, 2.5),
            (self.mixed, True)
        ):
            with self.subTest(n_clusters=n_clusters):
                with self.assertRaises(TypeError):
                    kmeans(data, n_clusters)


if __name__ == "__main__":
    unittest.main()
