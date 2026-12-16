
from pathlib import Path
from os import PathLike

import rasterio
import numpy as np


def read_raster(
    path: str | PathLike[str],
    band: int = 1
) -> tuple[np.ndarray, dict]:
    """
    Read a raster band and retrieve its spatial metadata.

    Parameters
    ----------
    path : str or PathLike
        Path to the input raster file.
    band : int, default=1
        One-based index of the raster band to read.

    Returns
    -------
    tuple[np.ndarray, dict]
        A tuple containing:
        - raster_array: The selected raster band as a NumPy array.
        - metadata: A dictionary containing spatial and raster metadata.

    Raises
    ------
    ValueError
        If the selected band number is invalid.
    rasterio.errors.RasterioIOError
        If the raster cannot be opened or read.
    """
    if isinstance(band, bool) or not isinstance(band, int) or band < 1:
        raise ValueError("Band must be a positive integer.")

    with rasterio.open(path) as src:

        if band > src.count:
            raise ValueError(
                f"Invalid band {band}. "
                f"The raster contains only {src.count} band(s)."
            )

        raster_array = src.read(band)

        metadata = {
            "crs": src.crs,
            "transform": src.transform,
            "nodata": src.nodata,
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": src.dtypes[band - 1],
            "profile": src.profile.copy()
        }

    return raster_array, metadata
