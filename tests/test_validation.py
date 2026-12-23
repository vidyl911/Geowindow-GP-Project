
import unittest

import numpy as np
from affine import Affine
from rasterio.crs import CRS

from geowindow.validation import (
    validate_raster,
    validate_window_size,
    validate_raster_compatibility,
)


class TestValidateRaster(unittest.TestCase):

    def setUp(self):
        self.raster = np.array(
            [[1, 2, 3], [4, 5, 6]],
            dtype=np.float32
        )

        self.metadata = {
            "crs": CRS.from_epsg(32632),
            "transform": Affine(10, 0, 100, 0, -10, 200),
            "nodata": -9999,
            "width": 3,
            "height": 2,
            "count": 1,
            "dtype": "float32",
            "profile": {}
        }

    def test_valid_raster(self):
        validate_raster(self.raster, self.metadata)

    def test_non_numpy_input(self):
        with self.assertRaises(TypeError):
            validate_raster([[1, 2], [3, 4]], self.metadata)

    def test_non_two_dimensional_raster(self):
        raster = np.ones((2, 3, 4))

        with self.assertRaises(ValueError):
            validate_raster(raster, self.metadata)

    def test_non_numeric_raster(self):
        raster = np.array([["a", "b"], ["c", "d"]])

        with self.assertRaises(TypeError):
            validate_raster(raster, self.metadata)

    def test_mismatched_dimensions(self):
        raster = np.ones((3, 3))

        with self.assertRaises(ValueError):
            validate_raster(raster, self.metadata)

    def test_missing_metadata_key(self):
        metadata = self.metadata.copy()
        del metadata["crs"]

        with self.assertRaises(ValueError):
            validate_raster(self.raster, metadata)

    def test_invalid_metadata_type(self):
        with self.assertRaises(TypeError):
            validate_raster(self.raster, [])


class TestValidateWindowSize(unittest.TestCase):

    def test_valid_window_sizes(self):
        for size in (1, 3, 5, 7):
            with self.subTest(size=size):
                validate_window_size(size)

    def test_even_window_size(self):
        with self.assertRaises(ValueError):
            validate_window_size(4)

    def test_zero_window_size(self):
        with self.assertRaises(ValueError):
            validate_window_size(0)

    def test_negative_window_size(self):
        with self.assertRaises(ValueError):
            validate_window_size(-3)

    def test_non_integer_window_size(self):
        with self.assertRaises(TypeError):
            validate_window_size(3.5)

    def test_boolean_window_size(self):
        with self.assertRaises(TypeError):
            validate_window_size(True)


class TestRasterCompatibility(unittest.TestCase):

    def setUp(self):
        self.reference = {
            "width": 3,
            "height": 2,
            "crs": CRS.from_epsg(32632),
            "transform": Affine(10, 0, 100, 0, -10, 200)
        }

        self.other = self.reference.copy()

    def test_compatible_rasters(self):
        validate_raster_compatibility(self.reference, self.other)

    def test_different_width(self):
        self.other["width"] = 4

        with self.assertRaises(ValueError):
            validate_raster_compatibility(self.reference, self.other)

    def test_different_height(self):
        self.other["height"] = 3

        with self.assertRaises(ValueError):
            validate_raster_compatibility(self.reference, self.other)

    def test_different_crs(self):
        self.other["crs"] = CRS.from_epsg(4326)

        with self.assertRaises(ValueError):
            validate_raster_compatibility(self.reference, self.other)

    def test_different_transform(self):
        self.other["transform"] = Affine(
            20, 0, 100, 0, -20, 200
        )

        with self.assertRaises(ValueError):
            validate_raster_compatibility(self.reference, self.other)

    def test_missing_spatial_metadata(self):
        self.other.pop("crs")

        with self.assertRaises(ValueError):
            validate_raster_compatibility(self.reference, self.other)


if __name__ == "__main__":
    unittest.main()