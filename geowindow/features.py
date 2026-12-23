"""
Turn raster layers into the table that clustering needs.

Outline of the whole process:

    map -> mask -> table -> K-Means -> group numbers -> map

This file makes the mask and the table. The mask marks the pixels that
have a value in every layer. It is used twice: to choose the pixels that
go into the table, and later to put the group numbers back in place.

It also has two optional functions to use on a raster before anything
else: suggest_log says whether a logarithm may help, and log_transform
applies it.
"""

import numpy as np
from scipy.stats import skew


def suggest_log(
    raster: np.ndarray,
    nodata: float | int | None = None,
    threshold: float = 1.0
) -> bool:
    """
    Say whether a logarithm may help. It only advises: nothing is changed.

    In some maps, a few pixels are extremely high, such as city centres in
    night lights. They can take up a whole group, while nearly all other
    pixels end up together in another.

    We measure this with SKEWNESS: 0 means balanced, and a large positive
    number means that a few values are far above the rest. In our samples
    it is about 37 for night lights and 0.1 for elevation.

    Parameters
    ----------
    raster : np.ndarray
        Two-dimensional map, before any focal or relief calculation.
    nodata : float, int or None, default=None
        The code that marks missing pixels, usually metadata["nodata"].
    threshold : float, default=1.0
        Suggest a logarithm if the skewness is above this. 1 is a rule of
        thumb, not a law.

    Returns
    -------
    bool
        True if a logarithm may help. Always False if the map contains
        negative values, because log_transform does not accept those.
    """

    values = _missing_to_nan(raster, nodata)
    values = values[~np.isnan(values)]

    if values.size == 0:
        raise ValueError("The raster has no valid pixels.")

    # A logarithm is not possible (negative values) or not useful (all
    # values are the same, so there is no skewness to measure).
    if values.min() < 0 or values.min() == values.max():
        return False

    return bool(skew(values) > threshold)


def log_transform(
    raster: np.ndarray,
    nodata: float | int | None = None
) -> np.ndarray:
    """
    Take the logarithm, so that a few very high values no longer dominate.

    Example:    1 -> 0.7     10 -> 2.4     100 -> 4.6

    We calculate log(1 + value), because log(0) does not exist and a dark
    pixel can be 0. Every pixel keeps its place in the order from low to
    high: only the distances between the values change.

    Parameters
    ----------
    raster : np.ndarray
        Two-dimensional map without negative values.
    nodata : float, int or None, default=None
        The code that marks missing pixels, usually metadata["nodata"].

    Returns
    -------
    np.ndarray
        New float64 map, with NaN for missing pixels.

    Raises
    ------
    ValueError
        If there are negative values. If those are a NoData code, such as
        -9999, pass it as nodata.
    """

    values = _missing_to_nan(raster, nodata)

    # Comparing NaN with 0 gives False, so missing pixels cause no error.
    if (values < 0).any():
        raise ValueError(
            "A logarithm needs values of 0 or higher. If the negative "
            "values mark missing pixels, pass that code as nodata."
        )

    return np.log1p(values)


def _missing_to_nan(
    raster: np.ndarray,
    nodata: float | int | None
) -> np.ndarray:
    """Return a decimal copy of a map, with NaN for missing pixels."""

    _validate_layer("raster", raster)

    values = raster.astype(np.float64)
    values[~np.isfinite(values)] = np.nan

    if nodata is not None:
        values[raster == nodata] = np.nan

    return values


def _validate_layer(name: str, layer: np.ndarray) -> None:
    """Raise a clear error if a layer is not a 2D map of numbers."""

    if not isinstance(layer, np.ndarray):
        raise TypeError(f"Layer '{name}' must be a NumPy array.")

    # K-Means calculates distances, which only works with numbers.
    if not np.issubdtype(layer.dtype, np.number) or np.iscomplexobj(layer):
        raise TypeError(f"Layer '{name}' must contain real numbers.")

    # A map needs rows and columns of pixels.
    if layer.ndim != 2:
        raise ValueError(f"Layer '{name}' must be two-dimensional.")


def build_feature_matrix(
    layers: dict[str, np.ndarray],
    nodata: float | int | None = None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Combine raster layers into a table with one row per valid pixel.

    A pixel is valid only if every layer has a value there. Missing
    pixels can be NaN or a NoData code such as -9999.

    Parameters
    ----------
    layers : dict[str, np.ndarray]
        Layer names and their two-dimensional arrays, for example
        {"mean": mean_array, "relief": relief_array}. Any number of
        layers is allowed, but all must have the same shape.
    nodata : float, int or None, default=None
        The code that marks missing pixels, usually metadata["nodata"].
        Without it, a code such as -9999 is read as a real measurement.
        Careful: if the code is also a possible real value, such as 0,
        those real pixels are left out too.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, list[str]]
        A tuple containing:
        - feature_matrix: float64 array, one row per valid pixel and one
          column per layer. Rows follow the raster row by row.
        - valid_mask: Boolean raster, True where the pixel has a row.
        - feature_names: The layer names, in column order.

    Raises
    ------
    TypeError
        If layers is not a dictionary of real-valued NumPy arrays.
    ValueError
        If there are no layers, a layer is not two-dimensional, shapes
        differ, or no pixel is valid in every layer.
    """

    # STEP 1: check the inputs, so that mistakes give a clear error.

    # Layers come with names, so we always know which column is which.
    if not isinstance(layers, dict):
        raise TypeError("Layers must be provided as a dictionary.")

    if not layers:
        raise ValueError("At least one layer is required.")

    # Not known yet: the first layer will set it.
    expected_shape = None

    for name, layer in layers.items():
        _validate_layer(name, layer)

        # The first layer sets the expected size, and every other layer must
        # match it. Each table row must describe one place on the ground.
        # With different sizes we cannot tell which pixels belong together,
        # so we stop with an error instead of stretching or cutting a layer.
        if expected_shape is None:
            expected_shape = layer.shape
        elif layer.shape != expected_shape:
            raise ValueError(
                f"Layer '{name}' has shape {layer.shape}, "
                f"expected {expected_shape}."
            )

    # STEP 2: make the mask, a map of True (usable) and False (not usable).

    # Start by assuming that every pixel is usable.
    valid_mask = np.ones(expected_shape, dtype=bool)

    # Then keep only pixels with a real number in every layer ("&=" means
    # "and also"). We leave out the others instead of filling them in,
    # because a filled value would be an invented measurement.
    for layer in layers.values():
        valid_mask &= np.isfinite(layer)

        # Some files mark missing pixels with a code instead of NaN. It
        # looks like a normal number, so we must be told what it is.
        if nodata is not None:
            valid_mask &= layer != nodata

    # Without any usable pixel, the table would be empty.
    if not valid_mask.any():
        raise ValueError("No pixel has a value in every layer.")

    # STEP 3: build the table.

    # layer[valid_mask] lists the usable pixels of one layer in reading
    # order. column_stack puts these lists side by side as columns.
    feature_matrix = np.column_stack(
        [layer[valid_mask].astype(np.float64) for layer in layers.values()]
    )

    # STEP 4: return the table, the mask and the column names.

    # The table does not say where a pixel was, but the mask does. Position
    # stays out of the table because K-Means would use it to form groups.
    return feature_matrix, valid_mask, list(layers)
