
import numpy as np


def validate_raster(raster_array: np.ndarray, metadata: dict) -> None:
    """
    Validate a raster array and its associated metadata.

    Parameters
    ----------
    raster_array : np.ndarray
        Two-dimensional raster data.
    metadata : dict
        Metadata returned by read_raster().

    Raises
    ------
    TypeError
        If the input array or metadata has an invalid type.
    ValueError
        If the raster dimensions or metadata are invalid.
    """

    if not isinstance(raster_array, np.ndarray):
        raise TypeError("Raster data must be a NumPy array.")

    if raster_array.ndim != 2:
        raise ValueError("Raster data must be a two-dimensional array.")

    if not np.issubdtype(raster_array.dtype, np.number):
        raise TypeError("Raster data must contain numeric values.")

    if not isinstance(metadata, dict):
        raise TypeError("Metadata must be provided as a dictionary.")

    required_keys = {
        "crs",
        "transform",
        "nodata",
        "width",
        "height",
        "count",
        "dtype",
        "profile"
    }

    missing_keys = required_keys.difference(metadata.keys())

    if missing_keys:
        raise ValueError(
            f"Missing required metadata keys: {sorted(missing_keys)}"
        )

    if raster_array.shape != (metadata["height"], metadata["width"]):
        raise ValueError(
            "Raster dimensions do not match the metadata."
        )

    if metadata["width"] <= 0 or metadata["height"] <= 0:
        raise ValueError("Raster dimensions must be positive.")

    if metadata["count"] <= 0:
        raise ValueError("Raster band count must be positive.")

    if metadata["transform"] is None:
        raise ValueError("Raster affine transform is missing.")

    if not isinstance(metadata["profile"], dict):
        raise TypeError("Raster profile must be a dictionary.")


def validate_window_size(window_size: int) -> None:
    """
    Validate a focal window size.

    A valid window size must be a positive odd integer.

    Parameters
    ----------
    window_size : int
        Size of the square focal window.

    Raises
    ------
    TypeError
        If window_size is not an integer.
    ValueError
        If window_size is not positive or odd.
    """

    if isinstance(window_size, bool) or not isinstance(window_size, (int, np.integer)):
        raise TypeError("Window size must be an integer.")

    if window_size <= 0:
        raise ValueError("Window size must be positive.")

    if window_size % 2 == 0:
        raise ValueError("Window size must be odd.")


def validate_raster_compatibility(
    reference_metadata: dict,
    other_metadata: dict
) -> None:
    """
    Check whether two rasters have compatible spatial properties.

    Parameters
    ----------
    reference_metadata : dict
        Metadata of the reference raster.
    other_metadata : dict
        Metadata of the raster being compared.

    Raises
    ------
    ValueError
        If raster dimensions, CRS or affine transforms differ.
    """

    spatial_keys = {"width", "height", "crs", "transform"}

    for metadata in (reference_metadata, other_metadata):
        if not isinstance(metadata, dict):
            raise TypeError("Raster metadata must be provided as a dictionary.")

        missing_keys = spatial_keys.difference(metadata.keys())

        if missing_keys:
            raise ValueError(
                f"Missing spatial metadata keys: {sorted(missing_keys)}"
            )

    if reference_metadata["width"] != other_metadata["width"]:
        raise ValueError("Raster widths do not match.")

    if reference_metadata["height"] != other_metadata["height"]:
        raise ValueError("Raster heights do not match.")

    if reference_metadata["crs"] != other_metadata["crs"]:
        raise ValueError("Raster coordinate reference systems do not match.")

    if reference_metadata["transform"] != other_metadata["transform"]:
        raise ValueError("Raster affine transforms do not match.")