"""
K-Means clustering, written for GeoWindow without scikit-learn.

Outline of this file:

    table -> scale -> starting groups -> improve groups -> number groups

It minimises the same total error as any K-Means: the sum of squared
distances between each pixel and its group's average. It differs from
scikit-learn in how it gets there:

1. Starting groups come from repeated splitting (PCA-Part), not chance.
2. Pixels move by Hartigan's rule, which counts how both group centres
   shift, instead of simply joining the nearest centre.
3. Moves are made in batches that shrink until the total error falls.

Sources are listed in NOTES.md.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

# Improvements smaller than this share of the total spread are treated
# as rounding noise.
_RELATIVE_TOLERANCE = 1e-12


@dataclass
class KMeansResult:
    """
    Result of a K-Means run.

    Attributes
    ----------
    labels : np.ndarray
        Group number of every row, from 0 to n_clusters - 1. Groups are
        numbered by increasing centre value of the first feature.
    centres : np.ndarray
        Average of each group in the original units, one row per group.
    inertia : float
        Total squared distance to the group centres. It is measured in
        scaled units if scaling was used.
    n_iterations : int
        Number of rounds in which pixels moved.
    converged : bool
        True if no single move could lower the error any further.
    """

    labels: np.ndarray
    centres: np.ndarray
    inertia: float
    n_iterations: int
    converged: bool


def kmeans(
    feature_matrix: np.ndarray,
    n_clusters: int,
    max_iterations: int = 300,
    scale: bool = True
) -> KMeansResult:
    """
    Group similar rows of a feature matrix.

    The same input always gives the same result.

    Parameters
    ----------
    feature_matrix : np.ndarray
        One row per pixel and one column per feature, without NaN.
    n_clusters : int
        Number of groups, at least 1.
    max_iterations : int, default=300
        Maximum number of rounds in which pixels may move.
    scale : bool, default=True
        Give every feature mean 0 and standard deviation 1 first, so that
        features with large numbers do not dominate the distances.

    Returns
    -------
    KMeansResult
        Labels, centres, inertia, number of iterations and convergence.

    Raises
    ------
    TypeError
        If an argument has an invalid type.
    ValueError
        If the matrix is not two-dimensional, is empty, contains missing
        values, or has too few different rows for n_clusters.
    """

    validate_feature_matrix(feature_matrix)
    validate_whole_number("n_clusters", n_clusters, minimum=1)
    validate_whole_number("max_iterations", max_iterations, minimum=1)

    # Every group needs at least one pixel.
    if n_clusters > feature_matrix.shape[0]:
        raise ValueError("n_clusters cannot exceed the number of rows.")

    # STEP 1: scale, so that every column counts equally.
    # We keep the original values too, to report centres in real units.
    features = feature_matrix.astype(np.float64)
    data = scale_features(features, scale)

    # STEP 2: make a sensible first guess of the groups.
    labels = _split_into_groups(data, n_clusters)

    # STEP 3: move pixels between groups while that lowers the total error
    # (Hartigan's rule, explained in _best_moves).
    labels, n_iterations, converged = _improve_groups(
        data, labels, n_clusters, max_iterations
    )

    # STEP 4: number the groups in a fixed order, lowest average first.
    labels = _renumber_groups(features, labels, n_clusters)

    # Centres are reported in real units (features). The error is reported
    # in the units that K-Means worked with (data). "Inertia" is the usual
    # name for the total error.
    return KMeansResult(
        labels=labels,
        centres=_group_centres(features, labels, n_clusters),
        inertia=_total_error(data, labels, n_clusters),
        n_iterations=n_iterations,
        converged=converged
    )


def validate_feature_matrix(feature_matrix: np.ndarray) -> None:
    """
    Raise a clear error if the table cannot be used.

    Also used by diagnostics.py, so that both check the table the same way.
    """

    # It must be a NumPy array of real numbers, so that we can calculate
    # distances.
    if not isinstance(feature_matrix, np.ndarray):
        raise TypeError("Feature matrix must be a NumPy array.")

    if (
        not np.issubdtype(feature_matrix.dtype, np.number)
        or np.iscomplexobj(feature_matrix)
    ):
        raise TypeError("Feature matrix must contain real numbers.")

    # It needs rows (pixels) and columns (layers).
    if feature_matrix.ndim != 2 or feature_matrix.size == 0:
        raise ValueError("Feature matrix must be a non-empty 2D array.")

    # Missing pixels should already have been left out in features.py.
    if not np.isfinite(feature_matrix).all():
        raise ValueError("Feature matrix must not contain NaN or infinity.")


def validate_whole_number(name: str, value: int, minimum: int) -> None:
    """
    Raise a clear error if a setting is not a whole number or is too small.

    Also used by diagnostics.py.
    """

    # Python counts True as the number 1, so we reject it separately.
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a whole number.")

    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")


def scale_features(features: np.ndarray, scale: bool) -> np.ndarray:
    """
    Put all columns on the same scale, so that each one counts equally.

    Also used by diagnostics.py, so that both always scale the same way.

    Without this, brightness (0 to 5000) would drown out relief (0 to 10),
    because K-Means adds up the differences of all columns.

    Example for one column:

        original values            10     20     30
        subtract the mean (20)    -10      0     10
        divide by the std (8.16)  -1.22    0      1.22

    A result of 1.22 means "1.22 standard deviations above average".
    The standard deviation (std) says how spread out the values are.
    """

    # Text such as "no" would silently count as True.
    if not isinstance(scale, bool):
        raise TypeError("scale must be True or False.")

    # CENTRE: subtract each column's mean, so that 0 means "average".
    # All pixels shift by the same amount, so the distances between them
    # stay the same. It also keeps rounding errors small for large values.
    # (axis=0 means "down the rows": one mean per column.)
    data = features - features.mean(axis=0)

    # SPECIAL CASE: a column with the same value everywhere.
    # It cannot tell pixels apart, so we set it to exactly 0. Its standard
    # deviation is 0 as well, and we must not divide by 0 below.
    # (np.ptp is "peak to peak": the maximum minus the minimum.)
    constant = np.ptp(features, axis=0) == 0
    data[:, constant] = 0.0

    # SCALE: divide each column by its standard deviation. Every column
    # then has the same spread. The user can skip this with scale=False,
    # for example when all columns share a unit and larger differences
    # should count more.
    if scale:
        deviation = features.std(axis=0)

        # Dividing by 1 changes nothing, so constant columns stay 0.
        deviation[constant] = 1.0
        data /= deviation

    return data


def _split_into_groups(data: np.ndarray, n_clusters: int) -> np.ndarray:
    """
    Create starting groups by "cutting the cake" (PCA-Part).

    Start with one big group. Find the group with the largest error, cut
    it in two, and repeat until there are enough groups. Nothing is
    random, so the same data always gives the same starting groups.

    Example with one column and two groups:

        all pixels         5  7  50  52     average = 28.5
        cut at 28.5        5  7 | 50  52
    """

    # The whole cake: every pixel starts in group 0.
    labels = np.zeros(data.shape[0], dtype=np.int64)

    # Keep one error per group. The data is centred, so its average is 0
    # and the squared values are already the squared distances to it.
    errors = [float((data ** 2).sum())]

    # An error this small is only rounding noise, so treat it as zero.
    smallest_error = _RELATIVE_TOLERANCE * errors[0]

    # Every cut adds one group: 1 cut gives 2 groups, 2 cuts give 3, ...
    for new_group in range(1, n_clusters):

        # CHOOSE THE PIECE: the group with the largest total error.
        group_to_cut = int(np.argmax(errors))

        # If even that group has no error, all its pixels are identical
        # and there is nothing left to cut.
        if errors[group_to_cut] <= smallest_error:
            raise ValueError(
                f"The data has too few different rows for "
                f"{n_clusters} clusters."
            )

        # Find the pixels in this group, and how far each one is from the
        # group's centre in every column.
        members = np.flatnonzero(labels == group_to_cut)
        offsets = data[members] - data[members].mean(axis=0)

        # FIND THE LONGEST DIRECTION: the one in which the pixels are most
        # spread out. eigh returns directions ordered from least to most
        # spread, so we need the last one. This is the "PCA" in PCA-Part.
        _, directions = np.linalg.eigh(offsets.T @ offsets)

        # CUT AT THE CENTRE: "@" gives each pixel's position along that
        # direction, where 0 is the centre. Pixels above 0 are on the far
        # side and form the new group. The others keep their old number.
        far_side = offsets @ directions[:, -1] > 0
        labels[members[far_side]] = new_group

        # Both pieces are now smaller, so calculate their errors again.
        # ("~" means "not": the pixels that stayed behind.)
        errors[group_to_cut] = _group_error(data[members[~far_side]])
        errors.append(_group_error(data[members[far_side]]))

    return labels


def _group_error(rows: np.ndarray) -> float:
    """
    Return the error of one group: how far its pixels are from its centre.

    Every distance is squared, and then they are added up. For 5 and 7 the
    centre is 6, so the error is 1 + 1 = 2.
    """

    return float(((rows - rows.mean(axis=0)) ** 2).sum())


def _improve_groups(
    data: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    max_iterations: int
) -> tuple[np.ndarray, int, bool]:
    """
    Move pixels between groups until no single move lowers the error.

    Returns the labels, the number of rounds and whether it finished.
    """

    # Ignore gains this small: they are only rounding noise.
    smallest_gain = _RELATIVE_TOLERANCE * float((data ** 2).sum())

    # The extra round (+ 1) only checks whether we have finished.
    for iteration in range(max_iterations + 1):

        # ASK: which pixels want to move, and where to?
        targets, gains = _best_moves(data, labels, n_clusters)
        movers = np.flatnonzero(gains > smallest_gain)

        # Nobody wants to move: we are done.
        if movers.size == 0:
            return labels, iteration, True

        # Some still want to move, but the allowed rounds are used up.
        if iteration == max_iterations:
            return labels, iteration, False

        # MOVE: put the pixels with the largest gain first, then move as
        # many as really helps.
        movers = movers[np.argsort(-gains[movers], kind="stable")]
        new_labels = _move_best_batch(
            data, labels, targets, movers, n_clusters
        )

        # Not even the best single move helped: only rounding noise is left.
        if new_labels is None:
            return labels, iteration, True

        labels = new_labels


def _best_moves(
    data: np.ndarray,
    labels: np.ndarray,
    n_clusters: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    HARTIGAN'S RULE: move a pixel only if the total error really falls,
    counting that both centres shift when it moves.

        leaving a group of a pixels saves   a / (a - 1) * distance²
        joining a group of b pixels costs   b / (b + 1) * distance²
        gain = saving - cost

    Example: should 6 move from {0, 6} to {11}? The centres are 3 and 11.
    Saving 2/1 * 3² = 18, cost 1/2 * 5² = 12.5, gain 5.5, so yes.

    Returns every pixel's best other group, and the gain of moving there.
    """

    counts = np.bincount(labels, minlength=n_clusters)
    centres = _group_centres(data, labels, n_clusters)

    # Squared distance of every pixel (row) to every centre (column).
    distances = cdist(data, centres, "sqeuclidean")
    pixels = np.arange(labels.size)

    # SAVING: what does each pixel save by leaving its own group? A pixel
    # that is alone is its own centre (distance 0), so it saves nothing.
    # (maximum avoids dividing by 0 for such a group.)
    leaving = counts / np.maximum(counts - 1, 1)
    saving = leaving[labels] * distances[pixels, labels]

    # COST: what would joining each group cost? A pixel cannot join the
    # group it is already in, so we make that infinitely expensive.
    costs = counts / (counts + 1) * distances
    costs[pixels, labels] = np.inf

    # GAIN: compare the saving with the cheapest other group.
    targets = costs.argmin(axis=1)

    return targets, saving - costs[pixels, targets]


def _move_best_batch(
    data: np.ndarray,
    labels: np.ndarray,
    targets: np.ndarray,
    movers: np.ndarray,
    n_clusters: int
) -> np.ndarray | None:
    """
    Move as many pixels at once as really lowers the total error.

    Every gain assumes that only ONE pixel moves. If many move together,
    the centres shift more than expected and the error can even rise. So
    we try, check, and halve the batch if it did not help:

        try 100 moves -> worse,  try 50 -> worse,  try 25 -> better, keep

    movers must be sorted, best first. Then halving keeps the best moves.
    Returns the new labels, or None if not even one move helped.
    """

    current_error = _total_error(data, labels, n_clusters)
    batch_size = movers.size

    while batch_size > 0:

        # TRY: move the batch on a copy, so that we can change our mind.
        batch = movers[:batch_size]
        new_labels = labels.copy()
        new_labels[batch] = targets[batch]

        # CHECK: no group may become empty, and the error must fall.
        counts = np.bincount(new_labels, minlength=n_clusters)

        if counts.min() > 0:
            if _total_error(data, new_labels, n_clusters) < current_error:
                return new_labels

        # HALVE: it did not help, so try only the best half.
        # ("//" divides and rounds down, so 1 becomes 0 and we stop.)
        batch_size //= 2

    return None


def _group_centres(
    data: np.ndarray,
    labels: np.ndarray,
    n_clusters: int
) -> np.ndarray:
    """Return the average of every group, one row per group."""

    return np.array([
        data[labels == group].mean(axis=0) for group in range(n_clusters)
    ])


def _total_error(
    data: np.ndarray,
    labels: np.ndarray,
    n_clusters: int
) -> float:
    """Return the errors of all groups added up. Lower is better."""

    return sum(
        _group_error(data[labels == group]) for group in range(n_clusters)
    )


def _renumber_groups(
    features: np.ndarray,
    labels: np.ndarray,
    n_clusters: int
) -> np.ndarray:
    """
    Renumber groups by increasing average of the first feature.

    If brightness is the first column, group 0 is always the darkest and
    the last group the brightest. Map colours then have a sensible order.
    The order of the layers therefore matters.

    Example: group 0 has average 51 and group 1 has average 6. They swap
    numbers, because 6 is lower. The pixels in each group do not change.
    """

    # Sort the old group numbers by their average, lowest first.
    centres = _group_centres(features, labels, n_clusters)
    order = np.argsort(centres[:, 0], kind="stable")

    # Make a translation list: new_numbers[old number] = new number.
    new_numbers = np.empty(n_clusters, dtype=np.int64)
    new_numbers[order] = np.arange(n_clusters)

    # Translate the group number of every pixel.
    return new_numbers[labels]
