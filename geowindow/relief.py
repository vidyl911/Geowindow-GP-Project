
import numpy as np

from geowindow.focal import focal_min, focal_max


def local_relief(
    raster_array: np.ndarray,
    window_size: int,
    nodata: float | int | None = None
) -> np.ndarray:
    """
    Calculate local terrain relief for every raster pixel.

    Local relief is the difference between the maximum and minimum
    elevation within a specified neighbourhood.

    Parameters
    ----------
    raster_array : np.ndarray
        Two-dimensional elevation raster.
    window_size : int
        Positive odd size of the square neighbourhood.
    nodata : float, int or None, default=None
        NoData value to exclude from calculations.

    Returns
    -------
    np.ndarray
        Two-dimensional array containing local relief values.
        Locations with entirely invalid neighbourhoods return NaN.
    """

    local_minimum = focal_min(
        raster_array,
        window_size,
        nodata
    )

    local_maximum = focal_max(
        raster_array,
        window_size,
        nodata
    )

    relief = local_maximum - local_minimum

    # Preserve NoData locations from the original raster.
    nodata_mask = np.isnan(raster_array)

    if nodata is not None and not np.isnan(nodata):
        nodata_mask |= raster_array == nodata
        relief[nodata_mask] = nodata
    else:
        relief[nodata_mask] = np.nan

    return relief