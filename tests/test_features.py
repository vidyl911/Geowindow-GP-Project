import unittest

import numpy as np

from geowindow.features import (
    build_feature_matrix,
    log_transform,
    suggest_log
)
from geowindow.focal import focal_mean
from geowindow.relief import local_relief


class TestBuildFeatureMatrix(unittest.TestCase):

    def setUp(self):
        self.first = np.array([[1.0, 2.0], [3.0, 4.0]])
        self.second = np.array([[10.0, 20.0], [30.0, 40.0]])

    def test_one_row_per_pixel_and_one_column_per_layer(self):
        matrix, mask, names = build_feature_matrix(
            {"first": self.first, "second": self.second}
        )

        np.testing.assert_array_equal(
            matrix, [[1, 10], [2, 20], [3, 30], [4, 40]]
        )
        self.assertTrue(mask.all())
        self.assertEqual(names, ["first", "second"])

    def test_pixel_missing_in_one_layer_is_excluded(self):
        self.second[0, 1] = np.nan

        matrix, mask, _ = build_feature_matrix(
            {"first": self.first, "second": self.second}
        )

        np.testing.assert_array_equal(matrix, [[1, 10], [3, 30], [4, 40]])
        np.testing.assert_array_equal(mask, [[True, False], [True, True]])

    def test_infinite_values_are_excluded(self):
        self.first[1, 1] = np.inf

        matrix, _, _ = build_feature_matrix({"first": self.first})

        self.assertEqual(matrix.shape, (3, 1))

    def test_mask_puts_rows_back_in_place(self):
        self.first[0, 0] = np.nan

        matrix, mask, _ = build_feature_matrix({"first": self.first})

        restored = np.full(mask.shape, np.nan)
        restored[mask] = matrix[:, 0]

        np.testing.assert_array_equal(restored, self.first)

    def test_integer_layers_are_accepted(self):
        matrix, _, _ = build_feature_matrix(
            {"counts": np.array([[1, 2]], dtype=np.int16)}
        )

        self.assertEqual(matrix.dtype, np.float64)

    def test_nodata_code_is_left_out(self):
        # The original raster and the layers made from it all contain the
        # code -9999 in the middle.
        nodata = -9999
        raster = np.arange(25, dtype=np.float32).reshape(5, 5)
        raster[2, 2] = nodata

        matrix, mask, _ = build_feature_matrix(
            {
                "original": raster,
                "mean": focal_mean(raster, 3, nodata),
                "relief": local_relief(raster, 3, nodata)
            },
            nodata=nodata
        )

        self.assertEqual(matrix.shape, (24, 3))
        self.assertFalse(mask[2, 2])
        self.assertGreaterEqual(matrix.min(), 0)

    def test_nodata_code_and_nan_together(self):
        layer = np.array([[1.0, -9999.0], [np.nan, 4.0]])

        for nodata, expected in (
            (-9999, [[1], [4]]),
            (np.nan, [[1], [-9999], [4]])
        ):
            with self.subTest(nodata=nodata):
                matrix, _, _ = build_feature_matrix({"a": layer}, nodata)

                np.testing.assert_array_equal(matrix, expected)

    def test_inputs_are_not_changed(self):
        original = self.first.copy()

        matrix, _, _ = build_feature_matrix({"first": self.first})
        matrix[:] = 0

        np.testing.assert_array_equal(self.first, original)

    def test_no_valid_pixels(self):
        with self.assertRaises(ValueError):
            build_feature_matrix({"empty": np.full((2, 2), np.nan)})

    def test_no_layers(self):
        with self.assertRaises(ValueError):
            build_feature_matrix({})

    def test_different_shapes(self):
        # Check the message too, so that we know it is our own clear error.
        with self.assertRaisesRegex(ValueError, "'other' has shape"):
            build_feature_matrix(
                {"first": self.first, "other": np.ones((3, 3))}
            )

    def test_layer_that_is_not_two_dimensional(self):
        with self.assertRaises(ValueError):
            build_feature_matrix({"flat": np.ones(4)})

    def test_invalid_types(self):
        for layers in (
            [self.first],
            {"list": [[1, 2]]},
            {"text": np.array([["a", "b"]])}
        ):
            with self.subTest(layers=layers):
                with self.assertRaises(TypeError):
                    build_feature_matrix(layers)


class TestSuggestLog(unittest.TestCase):

    def setUp(self):
        # Balanced: 0 to 99. Uneven: the same, but one pixel is extreme.
        self.balanced = np.arange(100.0).reshape(10, 10)
        self.uneven = self.balanced.copy()
        self.uneven[0, 0] = 10000

    def test_only_uneven_maps_need_it(self):
        self.assertIs(suggest_log(self.uneven), True)
        self.assertIs(suggest_log(self.balanced), False)

    def test_threshold_can_be_changed(self):
        # The skewness of 0, 0, 0, 1 is 1.15.
        raster = np.array([[0, 0, 0, 1]])

        self.assertTrue(suggest_log(raster, threshold=1.1))
        self.assertFalse(suggest_log(raster, threshold=1.2))

    def test_nodata_code_is_ignored(self):
        self.assertFalse(suggest_log(self.uneven, nodata=10000))

    def test_false_when_a_logarithm_cannot_help(self):
        self.uneven[0, 1] = -5

        self.assertFalse(suggest_log(self.uneven))
        self.assertFalse(suggest_log(np.ones((3, 3))))

    def test_no_valid_pixels(self):
        with self.assertRaisesRegex(ValueError, "no valid pixels"):
            suggest_log(np.full((2, 2), np.nan))


class TestLogTransform(unittest.TestCase):

    def test_example_values(self):
        result = log_transform(np.array([[0, 1], [10, 100]]))

        np.testing.assert_allclose(
            result, [[0, 0.693], [2.398, 4.615]], atol=0.001
        )

    def test_missing_pixels_become_nan(self):
        raster = np.array([[1.0, -9999.0], [np.nan, 4.0]])

        result = log_transform(raster, nodata=-9999)

        np.testing.assert_array_equal(
            np.isnan(result), [[False, True], [True, False]]
        )

    def test_negative_values_give_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "pass that code as nodata"):
            log_transform(np.array([[1, -9999]]))

    def test_input_is_not_changed(self):
        raster = np.array([[1.0, 2.0]])
        log_transform(raster, nodata=2)

        np.testing.assert_array_equal(raster, [[1, 2]])

    def test_invalid_types(self):
        for raster in ([[1, 2]], np.array([["a"]])):
            with self.subTest(raster=raster):
                with self.assertRaises(TypeError):
                    log_transform(raster)


if __name__ == "__main__":
    unittest.main()
