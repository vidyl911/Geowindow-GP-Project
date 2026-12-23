"""
Help choose how many groups to ask K-Means for.

K-Means cannot tell us the right number of groups, usually called K. So we
try several numbers and compare the results.

CHECK 1, the elbow: at which K do extra groups stop helping much?
CHECK 2, the silhouette: do pixels fit their own group better than others?
CHECK 3, the map score: does the map have clear regions, or confetti?
"""

from collections.abc import Iterable

import numpy as np
from scipy.spatial.distance import cdist

from geowindow.clustering import (
    KMeansResult,
    kmeans,
    scale_features,
    validate_feature_matrix,
    validate_whole_number
)
from geowindow.export import NODATA

# The silhouette handles this many pixels at a time, to save memory.
_PIXELS_AT_A_TIME = 500


def kmeans_for_each_k(
    feature_matrix: np.ndarray,
    cluster_counts: Iterable[int],
    scale: bool = True
) -> dict[int, KMeansResult]:
    """
    Run K-Means once for every number of groups we want to compare.

    THE ELBOW: look at the total error (inertia) of each result. More
    groups normally mean a lower error, because every pixel can be closer
    to a centre. So the lowest error is not the best choice: with one group
    per pixel it would be 0, and the map would be useless. Look for the
    bend instead, where the error stops falling quickly.

    Example, for data with 3 clear groups:

        groups    1     2     3     4     5
        error    100    40    5     4     3
                              ^ the elbow: after 3, little is gained

    Parameters
    ----------
    feature_matrix : np.ndarray
        Table from build_feature_matrix().
    cluster_counts : Iterable[int]
        Numbers of groups to try, for example range(2, 9) for 2 to 8.
    scale : bool, default=True
        Passed on to kmeans(). Errors with and without scaling are in
        different units, so never compare them with each other.

    Returns
    -------
    dict[int, KMeansResult]
        The full K-Means result for every number of groups. For example,
        results[3].inertia is the total error with 3 groups.

    Raises
    ------
    TypeError
        If cluster_counts is a single number.
    ValueError
        If there are no numbers to try. kmeans() raises its own errors
        for an unusable table or number of groups.
    """

    if not isinstance(cluster_counts, Iterable):
        raise TypeError(
            "cluster_counts must be several numbers, such as range(2, 9)."
        )

    # Make a list first, so that we can check whether it is empty.
    cluster_counts = list(cluster_counts)

    if not cluster_counts:
        raise ValueError("At least one number of groups is required.")

    # Keep the full results and not only the errors. K-Means is the slow
    # part, so other checks can reuse these groups without running it again.
    return {
        n_clusters: kmeans(feature_matrix, n_clusters, scale=scale)
        for n_clusters in cluster_counts
    }


def _validate_labels(name: str, labels: np.ndarray) -> None:
    """Raise a clear error if group numbers are not whole numbers."""

    if (
        not isinstance(labels, np.ndarray)
        or not np.issubdtype(labels.dtype, np.integer)
    ):
        raise TypeError(f"{name} must be a NumPy array of whole numbers.")


def silhouette_score(
    feature_matrix: np.ndarray,
    labels: np.ndarray,
    sample_size: int = 5000,
    seed: int = 0,
    scale: bool = True
) -> float:
    """
    Score how well pixels fit their own group, from -1 to 1.

    THE SILHOUETTE: every pixel gets a score from two average distances:

        own    = to the other pixels in its own group
        other  = to the pixels in the closest other group
        score  = (other - own) / the larger of the two

    Example: pixel 5, with the groups {5, 7} and {50, 52}:

        own = 2,  other = 46,  score = (46 - 2) / 46 = 0.96

    Close to 1 is a great fit, around 0 is on the border, and below 0
    means that the pixel is closer to another group. The result is the
    average over all pixels in the sample.

    WHY A SAMPLE: every pixel is compared with every other one. For
    250,000 pixels that is over 60 billion distances, but for a sample of
    5,000 it is only 25 million.

    Parameters
    ----------
    feature_matrix : np.ndarray
        Table from build_feature_matrix().
    labels : np.ndarray
        Group number of every row, as returned by kmeans().
    sample_size : int, default=5000
        Number of pixels to use. Smaller tables are used completely.
    seed : int, default=0
        Decides which random pixels are picked. The same seed and table
        size always give the same pixels, so scores can be repeated and
        different numbers of groups are compared on the same pixels.
    scale : bool, default=True
        Use the same setting as for kmeans(), so that distances mean the
        same thing here as they did when the groups were made.

    Returns
    -------
    float
        Average score of the sampled pixels.

    Raises
    ------
    TypeError
        If an argument has an invalid type.
    ValueError
        If the table cannot be used, there is not one label per row, a
        setting is too small, or the sample has fewer than two groups.
    """

    # STEP 1: check the inputs.
    validate_feature_matrix(feature_matrix)
    validate_whole_number("sample_size", sample_size, minimum=2)
    validate_whole_number("seed", seed, minimum=0)
    _validate_labels("Labels", labels)

    if labels.shape != (feature_matrix.shape[0],):
        raise ValueError("There must be exactly one label for every row.")

    # A blank pixel (-1) is not a group.
    if (labels < 0).any():
        raise ValueError("Labels must not be negative.")

    # STEP 2: scale in the same way as K-Means did. We use all pixels for
    # this, before sampling, so that the scale is exactly the same.
    data = scale_features(feature_matrix.astype(np.float64), scale)

    # STEP 3: pick the random sample. The seed fixes the "dice", and
    # replace=False means that no pixel is picked twice.
    if labels.size > sample_size:
        dice = np.random.default_rng(seed)
        chosen = dice.choice(labels.size, sample_size, replace=False)
        data, labels = data[chosen], labels[chosen]

    # Renumber the groups in the sample as 0, 1, 2, ... because a tiny
    # group may be missing from it. "counts" is the size of each group.
    _, labels, counts = np.unique(
        labels, return_inverse=True, return_counts=True
    )

    if counts.size < 2:
        raise ValueError("The sample must contain at least two groups.")

    # One row per pixel and one column per group: 1 if the pixel is in that
    # group, otherwise 0. Used below to add up distances per group.
    membership = np.eye(counts.size)[labels]

    scores = np.zeros(labels.size)

    # STEP 4: score the pixels, a few hundred at a time.
    for start in range(0, labels.size, _PIXELS_AT_A_TIME):
        rows = slice(start, start + _PIXELS_AT_A_TIME)
        own_group = labels[rows]
        pixels = np.arange(own_group.size)

        # Distance from these pixels to every sampled pixel (cdist), then
        # added up per group.
        totals = cdist(data[rows], data) @ membership

        # OWN: divide by the group size minus 1, because a pixel is not
        # compared with itself. (max avoids dividing by 0.)
        others_in_group = counts[own_group] - 1
        own = totals[pixels, own_group] / np.maximum(others_in_group, 1)

        # OTHER: average distance to every group. The pixel's own group is
        # set to infinity, so that the minimum is the closest OTHER group.
        averages = totals / counts
        averages[pixels, own_group] = np.inf
        other = averages.min(axis=1)

        # SCORE: a pixel that is alone in its group gets 0 by convention.
        # So does a pixel for which both distances are 0.
        larger = np.maximum(own, other)
        usable = (others_in_group > 0) & (larger > 0)
        scores[rows][usable] = (other - own)[usable] / larger[usable]

    return float(scores.mean())


def map_score(label_raster: np.ndarray, distance: int = 1) -> float:
    """
    Score how often neighbouring pixels share a group, compared with luck.

    THE MAP SCORE: the other checks only see the table. This one looks at
    the map, where useful groups usually form regions.

        observed = share of neighbour pairs that are in the same group
        expected = share that would match by pure chance
        score    = (observed - expected) / (1 - expected)

    Example: 90% of the pairs match, and chance alone would give 50%:

        score = (0.90 - 0.50) / (1 - 0.50) = 0.8

    Around 0 is no better than chance, and close to 1 means large, clean
    regions. Exactly 1 is not possible for neighbouring regions, because
    pairs across a border never match. Below 0 means that neighbours
    differ more often than by chance, as on a chessboard.

    BE CAREFUL when comparing:

    - Window sizes: a large window blurs the map, so neighbours match more
      often automatically. Use the same distance for all maps, at least as
      large as the largest window, so that the windows do not overlap.
    - Numbers of groups: more groups mean more borders, which can lower
      the score. Use it together with the elbow and the silhouette.

    The idea comes from join counts, a known method in spatial statistics
    (see NOTES.md). The correction for chance works as in Scott's pi.

    Parameters
    ----------
    label_raster : np.ndarray
        Two-dimensional map from labels_to_raster().
    distance : int, default=1
        How many squares apart the compared pixels are. 1 compares direct
        neighbours.

    Returns
    -------
    float
        Score of the map, at most 1.

    Raises
    ------
    TypeError
        If the map does not contain whole numbers, or the distance is not
        a whole number.
    ValueError
        If the map is not two-dimensional, contains a negative number
        other than -1, the distance is below 1, no pixels are that far
        apart, or the compared pixels contain fewer than two groups.
    """

    # STEP 1: check the inputs.
    _validate_labels("Label raster", label_raster)
    validate_whole_number("distance", distance, minimum=1)

    if label_raster.ndim != 2:
        raise ValueError("Label raster must be two-dimensional.")

    # Another code, such as -9999, would be counted as a real group.
    if ((label_raster < 0) & (label_raster != NODATA)).any():
        raise ValueError(f"Blank pixels must be {NODATA}.")

    # STEP 2: make the pairs. We lay the map on top of a shifted copy of
    # itself, so that every pixel meets its neighbour:
    #
    #     map  0 0 1 1    first   0 0 1     (without the last column)
    #                     second  0 1 1     (without the first column)
    #
    # Only sides count as neighbours, not corners, because then every pair
    # is equally far apart. Shifting right and down is enough: left and up
    # would give the same pairs again.
    first = np.concatenate([
        label_raster[:, :-distance].ravel(),    # left pixel of each pair
        label_raster[:-distance, :].ravel()     # upper pixel of each pair
    ])
    second = np.concatenate([
        label_raster[:, distance:].ravel(),     # right pixel of each pair
        label_raster[distance:, :].ravel()      # lower pixel of each pair
    ])

    # Skip pairs with a blank square: we do not know its group.
    known = (first != NODATA) & (second != NODATA)
    first, second = first[known], second[known]

    if first.size == 0:
        raise ValueError(f"No two known pixels are {distance} apart.")

    # STEP 3: what share of the pairs would match by chance? If a group
    # covers 30% of the pixels, two random pixels are both in that group
    # 0.3 * 0.3 = 9% of the time. Add this up for all groups.
    _, counts = np.unique(
        np.concatenate([first, second]), return_counts=True
    )

    # With one group everything matches, so there is nothing to score.
    if counts.size < 2:
        raise ValueError("The compared pixels need at least two groups.")

    expected = ((counts / counts.sum()) ** 2).sum()

    # STEP 4: what share really matches, and how much better is that?
    observed = (first == second).mean()

    return float((observed - expected) / (1 - expected))
