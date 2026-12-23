# GeoWindow: shared notes

Working notes for Evalyn and Viplove. Update this file whenever a decision, an input or an output changes.

## 1. To discuss with Viplove

Nothing here is agreed yet. No code in Viplove's modules has been changed. The README has been edited, and every edit there is marked as tentative.

### A. Decide together

- [ ] **Subject: night lights** instead of elevation. Evalyn's preference. The reasons, and what is and is not original, are in section 6.
- [ ] **Datasets.** Three small samples are in `data/sample/` (section 6). Do we keep all three?
- [ ] **Our own K-Means instead of scikit-learn** (section 2). Our tests still use scikit-learn to check the silhouette.
- [ ] **Features are scaled before clustering** (section 3).
- [ ] **Mean or median, not both?** They are nearly the same measure, so using both counts brightness twice.
- [ ] **Take the logarithm of night lights first?** Most pixels are dark and a few are very bright. On the real Milan data with 4 groups, 75% of pixels landed in one group, and another group held fewer than 0.05%. After a logarithm, the groups held 15% to 34%. `suggest_log` now advises when to use one, based on skewness, and `log_transform` applies it. The user decides. The threshold of 1 is a rule of thumb.
- [ ] **Compare window sizes and numbers of groups?** For example, show `map_score` for every combination as a heatmap. The effect of window size on landforms has been studied before [6, 8]. This may overlap with Viplove's window-size work, so agree who does what.
- [ ] **README edits.** The table at the top of the README lists them all.
- [ ] **Who does what:** notebook, sample data, `tests.yml`, README, LICENSE.

### B. Questions about Viplove's files

- [ ] **`validate_raster` rejects what `read_raster` returns (most important).**
  - *Problem:* using them one after the other, as the README describes, stops with "Raster profile must be a dictionary", even for a good file.
  - *Cause:* `read_raster` returns rasterio's own `Profile` object. It works like a dictionary but is not one, and `validate_raster` only accepts a real dictionary.
  - *Why the tests miss it:* `test_validation.py` uses metadata made by hand, and `raster_io.py` has no tests. No test uses the two functions together.
  - *Suggested fix, not applied:* in `raster_io.py`, use `dict(src.profile)` instead of `src.profile.copy()`. We checked that this conversion makes the error go away. A test that reads a small file and then validates it would catch this in future.
  - *Until then:* the other steps work without `validate_raster`.
- [ ] **`raster_io.py` has no test file.** Every other module with code has one. Suggested tests for a new `tests/test_raster_io.py`: the values and metadata of a small file are read correctly, a band number that does not exist gives an error, a missing file gives an error, and the result passes `validate_raster`.
- [ ] **Should missing pixels be NaN?** `focal.py` and `relief.py` write the NoData code (such as -9999) into their results. For now, `build_feature_matrix` leaves out pixels with that code (`nodata` setting). This goes wrong if the code is also a real value: with a code of 0, flat areas (relief 0) are left out too. Returning NaN would solve it.
- [ ] **`validate_raster` accepts a raster without a CRS**, although the README says the CRS is checked.
- [ ] **`focal_median` needs a lot of memory:** about 1 GB for a 500 x 500 raster with an 11 x 11 window.
- [ ] **`tests.yml` is empty**, so GitHub reports a failed run after every push.
- [ ] **Notebook location.** The README places it in `notebooks/`, but it is in the main folder, and empty.

### C. Ideas for later

- **Fill small gaps.** A separate `fill_gaps` function could estimate missing pixels from nearby ones *before* the focal and relief calculations. Do not use the overall average: a large gap would become one flat area.
- **Stability check.** Compare maps made from different random samples of pixels.
- **"Does this place change when you zoom out?" map**, and **"find places like this."** Not preferred.

## 2. How our K-Means differs from scikit-learn's

Status: written in `clustering.py`, with tests. Evalyn approved the design; Viplove has not seen it yet.

| Step | scikit-learn `KMeans` (checked in 1.10.0) | Ours |
|---|---|---|
| Starting groups | Random: "greedy k-means++" picks starting pixels by weighted chance [1] | No randomness: repeatedly split the most spread-out group in two, across its direction of greatest spread (PCA-Part [2]) |
| Choosing a pixel's group | Nearest centre (Lloyd; Elkan is a faster route to the same rule) [1] | The group that lowers the total error most, counting how both centres shift when the pixel moves (Hartigan's rule [3, 4]) |
| Applying moves | All pixels move, then centres are recalculated | Best moves first, as a batch. If the total error does not fall, halve the batch and try again |
| Empty groups | Can occur; the centre is relocated to a far-away pixel | Cannot occur; a batch that empties a group is rejected |
| Stopping | Labels stop changing, centres barely move, or the iteration limit is reached | No single move lowers the error, or the iteration limit is reached |

**Hartigan's rule.** Moving pixel *x* from group A (*a* pixels) to group B (*b* pixels) lowers the total error when

    b / (b + 1) * dist²(x, centre B)  <  a / (a - 1) * dist²(x, centre A)

**What is not different.** Both minimise the same total squared distance and describe a group by its average. That is what makes it K-Means.

**What we should not claim.** None of the parts is our invention: Hartigan's rule and PCA-Part are published, and a different batched Hartigan method also exists [5]. Our contribution is the combination, the implementation and its use on rasters.

**Results of `clustering.py`** (made-up terrain, 22,500 pixels, 4 scaled measures, 12 cases):

- In 9 of 12 cases the total error was within 0.01% of the best of 10 scikit-learn runs. In the other 3 it was 0.4%, 3% and 7% higher.
- On 200 tiny random datasets, our rule improved a finished scikit-learn result in 181. Scikit-learn never improved one of ours.
- It is slower: about 0.05 to 0.5 s, against about 0.01 to 0.06 s per scikit-learn run. 250,000 pixels took about 3 s. These times are from before the code was simplified. On two larger tests, the simpler version gave the same groups and took about 25% longer.

## 3. Scaling

Decided: yes, inside `clustering.py`. Each measure becomes (value - mean) / standard deviation, so all measures count equally. A measure with the same value everywhere is set to 0 to avoid dividing by zero. Centres are converted back to the original units for reporting.

Why: on the made-up terrain, mean and median elevation held about 99% of the unscaled variance, so relief and standard deviation would hardly have counted.

This is the same formula as scikit-learn's `StandardScaler`, so it is not one of our differences.

## 4. Inputs and outputs

![Flow of the functions with their inputs and outputs](docs/function_flow.svg)

**Words used in the code**

| Word | Meaning |
|---|---|
| layer | one 2D map, such as brightness or relief |
| feature matrix | the table: one row per valid pixel, one column per layer |
| valid mask | True/False map of the pixels that have a row in the table |
| label | the group number of one pixel |
| K, `n_clusters` | the number of groups |
| inertia | the total error: squared distances of all pixels to their group's centre |
| NoData | the code that marks missing pixels in a file, such as -9999 |

**The whole process in code**

```python
from geowindow.diagnostics import kmeans_for_each_k, map_score, silhouette_score
from geowindow.export import labels_to_raster, write_geotiff
from geowindow.features import build_feature_matrix, log_transform, suggest_log
from geowindow.focal import focal_mean
from geowindow.raster_io import read_raster
from geowindow.relief import local_relief

raster, metadata = read_raster("input.tif")
nodata = metadata["nodata"]

# Optional: suggest_log answers True or False, and "if" acts on the answer.
if suggest_log(raster, nodata):
    raster = log_transform(raster, nodata)

layers = {
    "mean": focal_mean(raster, 5, nodata),
    "relief": local_relief(raster, 5, nodata)
}
table, valid_mask, names = build_feature_matrix(layers, nodata)

results = kmeans_for_each_k(table, range(2, 7))

for k, result in results.items():
    label_raster = labels_to_raster(result.labels, valid_mask)
    print(
        k,
        result.inertia,                             # check 1: elbow
        silhouette_score(table, result.labels),     # check 2
        map_score(label_raster, distance=5)         # check 3
    )

best = results[3]    # after looking at the checks
write_geotiff(labels_to_raster(best.labels, valid_mask), metadata, "map.tif")
```

**All functions**

| Function | Inputs | Output |
|---|---|---|
| `raster_io.read_raster` | `path`, `band=1` | `(raster_array, metadata)`; metadata has `crs`, `transform`, `nodata`, `width`, `height`, `count`, `dtype`, `profile` |
| `validation.validate_raster` | `raster_array`, `metadata` | None; raises an error if invalid |
| `validation.validate_window_size` | `window_size` | None; raises an error unless a positive odd integer |
| `validation.validate_raster_compatibility` | `reference_metadata`, `other_metadata` | None; raises an error if size, CRS or transform differ |
| `focal.focal_mean`, `focal_median`, `focal_std`, `focal_min`, `focal_max` | 2D `raster_array`, `window_size`, `nodata=None` | 2D float64 array, same shape; missing pixels hold the `nodata` code if one is given, otherwise NaN |
| `relief.local_relief` | 2D `raster_array`, `window_size`, `nodata=None` | 2D float64 array, same shape; missing pixels hold the `nodata` code if one is given, otherwise NaN |
| `features.suggest_log` | 2D raster, `nodata=None`, `threshold=1.0` | True if a few values are far above the rest, so that a logarithm may help |
| `features.log_transform` | 2D raster without negative values, `nodata=None` | 2D float64 array with log(1 + value), NaN where the input is missing |
| `features.build_feature_matrix` | dictionary of name -> 2D array, all the same shape; `nodata=None` | `(feature_matrix, valid_mask, feature_names)`: one row per valid pixel, one column per layer; the 2D mask is True where every layer has a value that is not NaN, infinite or `nodata` |
| `clustering.kmeans` | `feature_matrix`, `n_clusters`, `max_iterations=300`, `scale=True` | `KMeansResult` with `labels` (one per row, from 0, numbered by increasing average of the first feature), `centres` (original units), `inertia` (total error, in scaled units if scaled), `n_iterations`, `converged` |
| `export.labels_to_raster` | `labels`, `valid_mask` | 2D int32 array of group numbers, -1 where the mask is False |
| `export.write_geotiff` | 2D labels, `metadata`, `path`, `overwrite=False` | None; saves a GeoTIFF with the input's CRS, transform and size, and -1 as its NoData code. Raises an error if the file exists, unless `overwrite=True` |
| `diagnostics.kmeans_for_each_k` | `feature_matrix`, `cluster_counts` (such as `range(2, 9)`), `scale=True` | dictionary of number of groups -> `KMeansResult`; compare the `inertia` values to find the elbow |
| `diagnostics.silhouette_score` | `feature_matrix`, `labels`, `sample_size=5000`, `seed=0`, `scale=True` | one score from -1 to 1, higher is better; the same seed always picks the same pixels |
| `diagnostics.map_score` | 2D labels, `distance=1` | one score, corrected for chance: about 0 is random, close to 1 is large clean regions. Only sides count as neighbours. To compare window sizes, use one distance at least as large as the largest window |

## 5. Sources

1. [scikit-learn, KMeans documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html), plus the installed 1.10.0 source (`_kmeans.py`, `_k_means_common.pyx`) for the empty-group and stopping behaviour.
2. PCA-Part, by Su and Dy (2007), described in [Celebi and Kingravi, on deterministic K-Means starts](https://arxiv.org/pdf/1409.3854).
3. [Telgarsky and Vattani (2010), Hartigan's Method](https://proceedings.mlr.press/v9/telgarsky10a.html).
4. [Slonim, Aharoni and Crammer (2013), Hartigan's K-Means Versus Lloyd's K-Means](https://www.ijcai.org/Abstract/13/249). States that Hartigan's stopping points are a subset of Lloyd's.
5. [A Batched Hartigan's k-Means Clustering](https://arxiv.org/pdf/2611.01207) (arXiv preprint).
6. [Zwolinski and Stefanska (2015), Relevance of moving window size in landform classification by TPI](https://geomorphometry.org/uploads/pdf/pdf2015/ZwolinskiStefanska2015geomorphometry.pdf).
7. [PySAL, join counts guide](https://pysal.org/esda/stable/user-guide/join_counts.html).
8. [Where is Helvellyn? Fuzziness of multi-scale landscape morphometry](https://scilit.com/publications/b19820c412650f2daaff3cd3727a9039) (2004), Transactions of the Institute of British Geographers 29(1).
9. [Shenyang night-light study (2022)](https://www.mdpi.com/1660-4601/19/18/11835).
10. [Piloyan and Konečný (2017)](https://reference-global.com/article/10.1515/quageo-2017-0007), landforms in Armenia, grouped with K-Means from elevation data.
11. [Urban extent from VIIRS night lights (2020)](https://www.mdpi.com/2072-4292/12/22/3810), Remote Sensing 12(22).

## 6. Subject and data

### Why night lights instead of elevation? (tentative)

Local relief and moving windows are usually applied to elevation, to describe landforms. We apply the same tools to satellite images of the Earth at night. The "landscape" is then human activity: a city centre is a bright plateau, its edge a steep slope, and a village a small peak. Local relief shows where brightness changes quickly, such as at the edge of a city.

**Is it original?** Partly.

- *Not new:* K-Means has been used on elevation [10] and on night lights [9]. Night lights have also been used to map cities [11]. We should credit this work.
- *Our contribution:* our own K-Means, a map score that corrects for the effect of window size, and one tool tested on very different maps. We found no study with this exact combination, but our search was short, so we should not claim to be the first.

**Does the same code work for both?** Yes. The functions only see a grid of numbers, not what the numbers mean. We ran the same functions with the same settings on elevation, night lights, and snow and ice. Two choices depend on the subject: which layers to use, and whether to take a logarithm first (useful for night lights).

### Sample data

Three small maps in `data/sample/`, all in metres (EPSG:32632). Sources, licences and credits are in `data/sample/README.md`.

| File | Shows | Pixel size | Pixels |
|---|---|---|---|
| `night_lights_milan.tif` | brightness around Milan, October 2024 | 500 m | 300 x 260 |
| `elevation_engadin.tif` | elevation, Upper Engadin (Switzerland) | 40 m | 350 x 325 |
| `snow_ice_engadin.tif` | the same area on 5 April 2025: band 1 green, band 2 shortwave infrared | 40 m | 350 x 325 |

### First results (window 5, 4 groups)

- **Elevation:** the groups follow the landscape, such as the valley floor and steep high slopes.
- **Night lights:** with a logarithm, the Milan area stands out clearly from the smaller towns and the dark countryside.
- **Snow and ice:** snow is separated from bare or dark ground, but parts of the frozen lakes share a group with smooth snow. Telling ice from snow needs more work.
- **Number of groups:** the elbow and silhouette gave no clear best number on these maps. Real data is less tidy than our test data.
