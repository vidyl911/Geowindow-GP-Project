
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from geowindow.validation import validate_window_size


def _create_windows(
    raster_array: np.ndarray,
    window_size: int,
    nodata: float | int | None = None
) -> np.ndarray:
    """
    Prepare a raster and create vectorized neighbourhood windows.

    NoData values and NaNs are converted to NaN. The raster is
    padded with NaN so that edge pixels retain valid output positions.
    """

    if not isinstance(raster_array, np.ndarray):
        raise TypeError("Raster data must be a NumPy array.")

    if raster_array.ndim != 2:
        raise ValueError("Raster data must be a two-dimensional array.")

    if not np.issubdtype(raster_array.dtype, np.number):
        raise TypeError("Raster data must contain numeric values.")

    if np.iscomplexobj(raster_array):
        raise TypeError("Complex-valued rasters are not supported.")

    validate_window_size(window_size)

    raster = raster_array.astype(np.float64, copy=True)

    if nodata is not None:
        if np.isnan(nodata):
            raster[np.isnan(raster)] = np.nan
        else:
            raster[raster == nodata] = np.nan

    pad_width = window_size // 2

    padded_raster = np.pad(
        raster,
        pad_width=pad_width,
        mode="constant",
        constant_values=np.nan
    )

    windows = sliding_window_view(
        padded_raster,
        (window_size, window_size)
    )

    return windows

def _calculate_statistic(
    raster_array: np.ndarray,
    window_size: int,
    nodata: float | int | None,
    statistic: str
) -> np.ndarray:
    """
    Apply a NaN-aware statistic to every neighbourhood window.
    """

    centre_nodata_mask = np.isnan(raster_array)

    if nodata is not None and not np.isnan(nodata):
        centre_nodata_mask |= raster_array == nodata

    windows = _create_windows(
        raster_array,
        window_size,
        nodata
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        if statistic == "mean":
            result = np.nanmean(windows, axis=(-2, -1))

        elif statistic == "median":
            result = np.nanmedian(windows, axis=(-2, -1))

        elif statistic == "std":
            result = np.nanstd(windows, axis=(-2, -1), ddof=0)

        elif statistic == "min":
            result = np.nanmin(windows, axis=(-2, -1))

        elif statistic == "max":
            result = np.nanmax(windows, axis=(-2, -1))

        else:
            raise ValueError(f"Unsupported statistic: {statistic}")

    result[centre_nodata_mask] = np.nan

    if nodata is not None and not np.isnan(nodata):
        result[raster_array == nodata] = nodata

    return result

def focal_mean(
    raster_array: np.ndarray,
    window_size: int,
    nodata: float | int | None = None
) -> np.ndarray:
    """Calculate the local mean for every raster pixel."""

    return _calculate_statistic(
        raster_array, window_size, nodata, "mean"
    )


def focal_median(
    raster_array: np.ndarray,
    window_size: int,
    nodata: float | int | None = None
) -> np.ndarray:
    """Calculate the local median for every raster pixel."""

    return _calculate_statistic(
        raster_array, window_size, nodata, "median"
    )


def focal_std(
    raster_array: np.ndarray,
    window_size: int,
    nodata: float | int | None = None
) -> np.ndarray:
    """Calculate the local population standard deviation."""

    return _calculate_statistic(
        raster_array, window_size, nodata, "std"
    )


def focal_min(
    raster_array: np.ndarray,
    window_size: int,
    nodata: float | int | None = None
) -> np.ndarray:
    """Calculate the local minimum for every raster pixel."""

    return _calculate_statistic(
        raster_array, window_size, nodata, "min"
    )


def focal_max(
    raster_array: np.ndarray,
    window_size: int,
    nodata: float | int | None = None
) -> np.ndarray:
    """Calculate the local maximum for every raster pixel."""

    return _calculate_statistic(
        raster_array, window_size, nodata, "max"
    )