
import unittest

import numpy as np

from geowindow.relief import local_relief


class TestLocalRelief(unittest.TestCase):

    def setUp(self):
        self.raster = np.array(
            [
                [1, 2, 3],
                [4, 5, 6],
                [7, 8, 9]
            ],
            dtype=np.float32
        )

    def test_local_relief_centre(self):
        result = local_relief(self.raster, window_size=3)

        self.assertAlmostEqual(result[1, 1], 8.0)

    def test_output_shape(self):
        result = local_relief(self.raster, window_size=3)

        self.assertEqual(result.shape, self.raster.shape)

    def test_constant_raster(self):
        raster = np.full((5, 5), 10, dtype=np.float32)

        result = local_relief(raster, window_size=3)

        np.testing.assert_allclose(result, 0.0)

    def test_edge_calculation(self):
        result = local_relief(self.raster, window_size=3)

        # Top-left neighbourhood: values 1, 2, 4, 5.
        self.assertAlmostEqual(result[0, 0], 4.0)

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

        result = local_relief(
            raster,
            window_size=3,
            nodata=nodata
        )

        self.assertAlmostEqual(result[0, 0], 3.0)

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

        result = local_relief(
            raster,
            window_size=3,
            nodata=nodata
        )

        self.assertEqual(result[1, 1], nodata)

    def test_invalid_window_size(self):
        with self.assertRaises(ValueError):
            local_relief(self.raster, window_size=2)

    def test_invalid_raster_dimensions(self):
        raster = np.ones((3, 3, 3))

        with self.assertRaises(ValueError):
            local_relief(raster, window_size=3)

    def test_non_numeric_raster(self):
        raster = np.array([["a", "b"], ["c", "d"]])

        with self.assertRaises(TypeError):
            local_relief(raster, window_size=3)


if __name__ == "__main__":
    unittest.main()