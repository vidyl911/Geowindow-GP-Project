import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from geowindow.clustering import kmeans
from geowindow.export import NODATA, labels_to_raster, write_geotiff
from geowindow.features import build_feature_matrix
from geowindow.raster_io import read_raster


class TestLabelsToRaster(unittest.TestCase):

    def setUp(self):
        self.labels = np.array([0, 1, 1])
        self.mask = np.array([[True, False], [True, True]])

    def test_labels_return_to_their_places(self):
        result = labels_to_raster(self.labels, self.mask)

        np.testing.assert_array_equal(result, [[0, NODATA], [1, 1]])

    def test_wrong_number_of_labels(self):
        with self.assertRaises(ValueError):
            labels_to_raster(np.array([0, 1]), self.mask)

        # NumPy would silently copy a single label to every pixel.
        with self.assertRaises(ValueError):
            labels_to_raster(np.array([0]), self.mask)

    def test_negative_label(self):
        with self.assertRaises(ValueError):
            labels_to_raster(np.array([0, -1, 1]), self.mask)

    def test_wrong_dimensions(self):
        with self.assertRaises(ValueError):
            labels_to_raster(np.array([[0, 1, 1]]), self.mask)

        with self.assertRaises(ValueError):
            labels_to_raster(self.labels, np.array([True, True, True]))

    def test_wrong_types(self):
        with self.assertRaises(TypeError):
            labels_to_raster(np.array([0.0, 1.0, 1.0]), self.mask)

        with self.assertRaises(TypeError):
            labels_to_raster(self.labels, self.mask.astype(int))


class TestWriteGeotiff(unittest.TestCase):

    def setUp(self):
        # A temporary folder that is deleted after every test.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "map.tif"

        self.raster = np.array([[0, NODATA], [1, 1]])
        self.metadata = {
            "crs": rasterio.crs.CRS.from_epsg(32632),
            "transform": from_origin(500000, 5000000, 500, 500),
            "width": 2,
            "height": 2
        }

    def test_values_and_location_are_saved(self):
        write_geotiff(self.raster, self.metadata, self.path)

        saved, metadata = read_raster(self.path)

        np.testing.assert_array_equal(saved, self.raster)
        self.assertEqual(metadata["crs"], self.metadata["crs"])
        self.assertEqual(metadata["transform"], self.metadata["transform"])
        self.assertEqual(metadata["nodata"], NODATA)

    def test_existing_file_is_protected(self):
        self.path.write_text("precious")

        with self.assertRaises(FileExistsError):
            write_geotiff(self.raster, self.metadata, self.path)

        self.assertEqual(self.path.read_text(), "precious")

    def test_overwrite_replaces_the_file(self):
        write_geotiff(self.raster, self.metadata, self.path)
        write_geotiff(
            np.zeros((2, 2), dtype=int),
            self.metadata,
            self.path,
            overwrite=True
        )

        saved, _ = read_raster(self.path)

        np.testing.assert_array_equal(saved, np.zeros((2, 2)))

    def test_different_size(self):
        with self.assertRaises(ValueError):
            write_geotiff(
                np.zeros((3, 3), dtype=int), self.metadata, self.path
            )

    def test_wrong_dimensions(self):
        with self.assertRaises(ValueError):
            write_geotiff(np.array([0, 1]), self.metadata, self.path)

    def test_decimal_numbers(self):
        with self.assertRaises(TypeError):
            write_geotiff(np.zeros((2, 2)), self.metadata, self.path)

    def test_whole_process_from_file_to_file(self):
        # map -> mask -> table -> K-Means -> group numbers -> map
        source = self.folder / "brightness.tif"

        with rasterio.open(
            source, "w", driver="GTiff", height=2, width=2, count=1,
            dtype="float32", nodata=-9999, crs=self.metadata["crs"],
            transform=self.metadata["transform"]
        ) as file:
            file.write(np.array([[5, -9999], [50, 52]], dtype="float32"), 1)

        raster, metadata = read_raster(source)

        table, mask, _ = build_feature_matrix(
            {"brightness": raster}, metadata["nodata"]
        )
        labels = kmeans(table, n_clusters=2).labels
        write_geotiff(labels_to_raster(labels, mask), metadata, self.path)

        saved, _ = read_raster(self.path)

        np.testing.assert_array_equal(saved, [[0, NODATA], [1, 1]])


if __name__ == "__main__":
    unittest.main()
