
import unittest

import numpy as np

from geowindow.focal import (
    focal_mean,
    focal_median,
    focal_std,
)


class TestFocalStatistics(unittest.TestCase):

    def setUp(self):
        self.raster = np.array(
            [
                [1, 2, 3],
                [4, 5, 6],
                [7, 8, 9]
            ],
            dtype=np.float32
        )

    def test_focal_mean(self):
        result = focal_mean(self.raster, window_size=3)

        self.assertAlmostEqual(result[1, 1], 5.0)

    def test_focal_median(self):
        result = focal_median(self.raster, window_size=3)

        self.assertAlmostEqual(result[1, 1], 5.0)

    def test_focal_std(self):
        result = focal_std(self.raster, window_size=3)

        expected = np.std(self.raster)

        self.assertAlmostEqual(result[1, 1], expected, places=6)

    def test_output_shape(self):
        result = focal_mean(self.raster, window_size=3)

        self.assertEqual(result.shape, self.raster.shape)

    def test_constant_raster_mean(self):
        raster = np.full((5, 5), 10, dtype=np.float32)

        result = focal_mean(raster, window_size=3)

        np.testing.assert_allclose(result, 10.0)

    def test_constant_raster_median(self):
        raster = np.full((5, 5), 10, dtype=np.float32)

        result = focal_median(raster, window_size=3)

        np.testing.assert_allclose(result, 10.0)

    def test_constant_raster_std(self):
        raster = np.full((5, 5), 10, dtype=np.float32)

        result = focal_std(raster, window_size=3)

        np.testing.assert_allclose(result, 0.0, atol=1e-6)

    def test_nodata_is_ignored(self):
        nodata = -9999

        raster = np.array(
            [
                [1, 2, 3],
                [4, nodata, 6],
                [7, 8, 9]
            ],
            dtype=np.float32
        )

        result = focal_mean(
            raster,
            window_size=3,
            nodata=nodata
        )

        self.assertAlmostEqual(result[0, 0], 7/3)

    def test_nodata_at_centre_is_preserved(self):
        nodata = -9999

        raster = np.array(
            [
                [1, 2, 3],
                [4, nodata, 6],
                [7, 8, 9]
            ],
            dtype=np.float32
        )

        for function in (focal_mean, focal_median, focal_std):
            with self.subTest(function=function.__name__):
                result = function(
                    raster,
                    window_size=3,
                    nodata=nodata
                )

                self.assertEqual(result[1, 1], nodata)

    def test_edge_calculation(self):
        result = focal_mean(self.raster, window_size=3)

        # The top-left pixel uses the available 2x2 neighbourhood.
        self.assertAlmostEqual(result[0, 0], 3.0)

    def test_invalid_window_size(self):
        with self.assertRaises(ValueError):
            focal_mean(self.raster, window_size=2)

    def test_invalid_raster_dimensions(self):
        raster = np.ones((3, 3, 3))

        with self.assertRaises(ValueError):
            focal_mean(raster, window_size=3)

    def test_non_numeric_raster(self):
        raster = np.array([["a", "b"], ["c", "d"]])

        with self.assertRaises(TypeError):
            focal_mean(raster, window_size=3)


if __name__ == "__main__":
    unittest.main()