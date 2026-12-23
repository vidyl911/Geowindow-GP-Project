"""
Turn group numbers back into a map and save it as a GeoTIFF.

This is the last arrow of the whole process:

    map -> mask -> table -> K-Means -> group numbers -> map

A GeoTIFF is an image that also knows where on Earth it is.
"""

from os import PathLike
from pathlib import Path

import numpy as np
import rasterio

# The code for blank squares: pixels that were left out of the clustering.
# Why -1? 0 is the name of a real group, so using it would hide that group.
# NaN only works for decimal numbers, and group numbers are whole numbers.
# K-Means never calls a group -1, so it cannot be confused with one.
NODATA = -1


def labels_to_raster(
    labels: np.ndarray,
    valid_mask: np.ndarray
) -> np.ndarray:
    """
    Put the group numbers back in their original places on the map.

    Example:

        labels      valid_mask       map
        0 1 1       True  False      0  -1
                    True  True       1   1

    Parameters
    ----------
    labels : np.ndarray
        Group number of every table row, as returned by kmeans().
    valid_mask : np.ndarray
        Two-dimensional True/False map from build_feature_matrix().

    Returns
    -------
    np.ndarray
        Two-dimensional int32 map of group numbers, with -1 (NODATA)
        where the mask is False.

    Raises
    ------
    TypeError
        If labels are not whole numbers or the mask is not True/False.
    ValueError
        If the dimensions are wrong, a label is negative, or the number of
        labels differs from the number of True pixels.
    """

    # STEP 1: check the inputs.

    if (
        not isinstance(labels, np.ndarray)
        or not np.issubdtype(labels.dtype, np.integer)
    ):
        raise TypeError("Labels must be a NumPy array of whole numbers.")

    if not isinstance(valid_mask, np.ndarray) or valid_mask.dtype != bool:
        raise TypeError("Valid mask must be a NumPy array of True/False.")

    if labels.ndim != 1:
        raise ValueError("Labels must be a one-dimensional list.")

    if valid_mask.ndim != 2:
        raise ValueError("Valid mask must be two-dimensional.")

    # Every True square needs exactly one group number. If the counts
    # differ, the labels and the mask do not belong together.
    # (True counts as 1, so sum() counts the True squares.)
    if labels.size != valid_mask.sum():
        raise ValueError(
            f"There are {labels.size} labels for "
            f"{valid_mask.sum()} valid pixels."
        )

    # A negative group number could be mistaken for a blank square.
    if (labels < 0).any():
        raise ValueError("Labels must not be negative.")

    # STEP 2: start with a map that is blank everywhere.
    label_raster = np.full(valid_mask.shape, NODATA, dtype=np.int32)

    # STEP 3: fill the True squares in reading order. The table was made in
    # the same order, so every number lands on its own pixel.
    label_raster[valid_mask] = labels

    return label_raster


def write_geotiff(
    label_raster: np.ndarray,
    metadata: dict,
    path: str | PathLike[str],
    overwrite: bool = False
) -> None:
    """
    Save a map of group numbers as a GeoTIFF.

    Parameters
    ----------
    label_raster : np.ndarray
        Two-dimensional map from labels_to_raster().
    metadata : dict
        Metadata of the original raster, as returned by read_raster().
    path : str or PathLike
        Where to save the file. The folder must already exist.
    overwrite : bool, default=False
        Replace the file if it already exists.

    Raises
    ------
    TypeError
        If the map does not contain whole numbers.
    ValueError
        If the map is not two-dimensional or its size differs from the
        original raster.
    FileExistsError
        If the file already exists and overwrite is False.
    """

    # STEP 1: check the inputs.

    if (
        not isinstance(label_raster, np.ndarray)
        or not np.issubdtype(label_raster.dtype, np.integer)
    ):
        raise TypeError("Label raster must be an array of whole numbers.")

    if label_raster.ndim != 2:
        raise ValueError("Label raster must be two-dimensional.")

    # The location only fits a map of the same size as the original.
    expected_shape = (metadata["height"], metadata["width"])

    if label_raster.shape != expected_shape:
        raise ValueError(
            f"Label raster has shape {label_raster.shape}, "
            f"expected {expected_shape}."
        )

    # Never replace a file by accident: it could be an earlier map, or even
    # the original data. The user must ask for it with overwrite=True.
    if Path(path).exists() and not overwrite:
        raise FileExistsError(
            f"'{path}' already exists. Use overwrite=True to replace it."
        )

    # STEP 2: save the map together with its location.
    with rasterio.open(
        path,
        "w",                                # "w" means write
        driver="GTiff",                     # the file type: GeoTIFF
        height=label_raster.shape[0],
        width=label_raster.shape[1],
        count=1,                            # one band: the group numbers
        dtype="int32",                      # whole numbers, -1 included
        crs=metadata["crs"],                # the map's coordinate system
        transform=metadata["transform"],    # pixel size and position
        nodata=NODATA                       # tells QGIS that -1 is blank
    ) as file:
        file.write(label_raster.astype(np.int32), 1)
