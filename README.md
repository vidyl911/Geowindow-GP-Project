# GeoWindow
### A Reusable Python Library for Geospatial Raster Analysis

> ## ⚠️ Tentative changes: not agreed yet
>
> Evalyn proposes the changes below. **Viplove has not reviewed them, and any of them can still change or be undone.** In the text, each one is marked with ⚠️. Everything without that mark is as Viplove wrote it.
>
> | Section | Before | Now (tentative) | Why |
> |---|---|---|---|
> | 1, 3, 5 | K-Means from Scikit-learn | Our own K-Means | To make an original contribution |
> | 1 | No specific subject | Night lights | To give the project a clear purpose |
> | 1, 3, 5 | Compare numbers of clusters using inertia | Inertia (elbow), silhouette and a map score | One measure alone can mislead |
> | 5 | Feature scaling "considered where necessary" | Scaling on by default | So that every feature counts equally |
> | 5 | How to pass on NoData was not described | Pass the NoData code to `build_feature_matrix` | So that -9999 is not read as a measurement |
> | 5 | No logarithm | Optional: `suggest_log` advises, `log_transform` applies it | So that a few very bright pixels do not dominate |
> | 5 | Export did not describe blank pixels or existing files | Blank pixels are -1, and existing files are protected | To avoid confusion with cluster 0 and lost files |
> | 10 | No section about AI | A note on how AI was used | To be open about it |
>
> Remove this box and the ⚠️ marks once both of us agree.

## 1. Project Overview

GeoWindow is a reusable Python library designed for geospatial raster analysis. It implements focal neighbourhood statistics, local relief calculation, feature extraction, and K-Means clustering to identify spatial patterns within raster datasets.

The project focuses on developing an efficient and modular raster-processing workflow using Python, NumPy, Rasterio, and Scikit-learn.

⚠️ *Tentative:* Scikit-learn is replaced here: K-Means is our own implementation, using NumPy and SciPy. Scikit-learn is only used to check our results. The proposed subject is **night lights**: finding areas with similar brightness patterns in satellite images.

The library is designed to process raster datasets while maintaining spatial metadata consistency, handling NoData values safely, and supporting reproducible analysis.

### Project Objectives

1. **Raster Validation:** Validate raster dimensions, coordinate reference systems (CRS), affine transformations, and NoData values.
2. **Focal Statistics:** Calculate neighbourhood mean, median, and standard deviation using user-defined odd-sized moving windows.
3. **Local Relief:** Calculate local terrain or raster relief using neighbourhood maximum and minimum values.
4. **Feature Extraction:** Construct a multidimensional feature matrix from calculated raster layers.
5. **Spatial Clustering:** Apply K-Means clustering to group pixels based on their feature values.
6. **Cluster Diagnostics:** Evaluate different numbers of clusters (K) to understand clustering behaviour. ⚠️ *Tentative:* uses the elbow, the silhouette and a map score.
7. **Raster Export:** Export the resulting cluster classifications as GeoTIFF files while preserving spatial metadata.

## 2. Project Library Structure

```
Geowindow-GP-Project/
│
├── geowindow/
│   ├── __init__.py
│   ├── raster_io.py
│   ├── validation.py
│   ├── focal.py
│   ├── relief.py
│   ├── features.py
│   ├── clustering.py
│   ├── diagnostics.py
│   └── export.py
│
├── tests/
│   ├── __init__.py
│   ├── test_validation.py
│   ├── test_focal.py
│   ├── test_relief.py
│   ├── test_features.py
│   ├── test_clustering.py
│   ├── test_diagnostics.py
│   └── test_export.py
│
├── notebooks/
│   └── geowindow_demo.ipynb
│
├── data/
│   └── sample/
│
├── outputs/
│
├── README.md
├── environment.md
├── requirements.txt
└── .gitignore
```

## 3. Python Package Modules

The `geowindow/` directory contains the reusable implementation. Each Python file is responsible for a specific part of the processing workflow.

| Module | Responsibility |
|---|---|
| `raster_io.py` | Read raster datasets and retrieve raster arrays and metadata. |
| `validation.py` | Validate raster dimensions, CRS, affine transformations, and NoData information. |
| `focal.py` | Calculate focal mean, median, and standard deviation using moving windows. |
| `relief.py` | Calculate local relief from neighbourhood maximum and minimum values. |
| `features.py` | Combine raster-derived features into a pixel-based feature matrix and maintain valid-pixel masks. |
| `clustering.py` | Apply K-Means clustering to the extracted feature matrix and generate cluster labels. ⚠️ *Tentative:* our own K-Means. |
| `diagnostics.py` | Evaluate clustering performance across different K values using inertia and other diagnostics. ⚠️ *Tentative:* the others are the silhouette and a map score. |
| `export.py` | Convert cluster labels into a raster grid and export the result as a GeoTIFF. |

The `__init__.py` file initializes the Python package and can expose selected functions for convenient imports.

## 4. Testing Structure

The `tests/` directory contains independent unit tests for the package modules.

| Test file | Functionality tested |
|---|---|
| `test_validation.py` | Raster validation and metadata checks. |
| `test_focal.py` | Focal statistical calculations and NoData behaviour. |
| `test_relief.py` | Local relief calculations. |
| `test_features.py` | Feature matrix construction and valid-pixel masking. |
| `test_clustering.py` | K-Means execution and cluster label generation. |
| `test_diagnostics.py` | K-sensitivity analysis and clustering diagnostics. |
| `test_export.py` | GeoTIFF export and preservation of spatial metadata. |

Tests will use small synthetic raster datasets with known expected results wherever possible. This allows us to verify individual functions independently of external datasets.

## 5. Processing Workflow

GeoWindow follows a modular processing architecture. Each module performs a specific operation, and its outputs are passed to the next stage.

### Step 1 — Raster Input

`raster_io.py` loads the input raster using Rasterio and retrieves its array and spatial metadata.

### Step 2 — Raster Validation

`validation.py` checks whether the input raster has valid dimensions, CRS, affine transformation, and NoData information.

### Step 3 — Focal Statistics

`focal.py` calculates neighbourhood statistics using user-defined odd-sized moving windows.

The initial statistics include:
- Focal mean
- Focal median
- Focal standard deviation

NoData values must be excluded from statistical calculations.

### Step 4 — Local Relief

`relief.py` calculates local relief using the difference between neighbourhood maximum and minimum values.

### Step 5 — Feature Matrix Construction

`features.py` combines the selected raster layers into a two-dimensional feature matrix.

Each valid pixel represents one observation, while the calculated raster variables represent its features.

A valid-pixel mask is maintained so that excluded pixels can be restored to their original spatial positions later.

⚠️ *Tentative:* give `build_feature_matrix` the NoData code of the raster (`nodata=metadata["nodata"]`). Otherwise a code such as -9999 is read as a real measurement. For very uneven maps, such as night lights, `suggest_log` says whether a logarithm may help, and `log_transform` applies it before Step 3.

### Step 6 — K-Means Clustering

`clustering.py` applies K-Means to the feature matrix and assigns each valid pixel to a cluster.

Feature scaling will be considered where necessary to prevent variables with larger numerical ranges from dominating the clustering process.

⚠️ *Tentative:* scaling is on by default, and `scale=False` turns it off. We wrote this K-Means ourselves. It starts by repeatedly splitting the data (PCA-Part) instead of using random starting points, and then moves pixels by Hartigan's rule. Both are published methods.

### Step 7 — Clustering Diagnostics

`diagnostics.py` evaluates different K values using inertia and supporting visual diagnostics.

⚠️ *Tentative:* there are three checks:

- **Elbow:** at which K do extra clusters stop helping much?
- **Silhouette:** do pixels fit their own cluster better than the closest other one?
- **Map score:** do neighbouring pixels share a cluster more often than by chance?

### Step 8 — Raster Export

`export.py` reconstructs the cluster labels into the original raster dimensions and exports the classified raster as a GeoTIFF.

The output must preserve the input raster's CRS, affine transformation, and spatial dimensions.

⚠️ *Tentative:* pixels without data are saved as -1. An existing file is only replaced with `overwrite=True`.

## 6. Jupyter Notebook Demonstration

The `notebooks/geowindow_demo.ipynb` notebook demonstrates how the GeoWindow library operates from beginning to end.

The notebook does not contain the core algorithm implementations. Instead, it imports and executes functions from the `geowindow/` package.

The demonstration is organized into the following stages:

1. **Environment and Imports:** Import the required dependencies and GeoWindow functions.
2. **Input Data:** Load a sample raster and inspect its properties.
3. **Validation:** Execute raster validation functions.
4. **Focal Analysis:** Calculate and visualize neighbourhood statistics.
5. **Local Relief:** Calculate and visualize local relief.
6. **Feature Construction:** Build the feature matrix and inspect its dimensions.
7. **Clustering:** Apply K-Means and generate cluster assignments.
8. **Diagnostics:** Compare clustering results for different K values.
9. **Raster Export:** Export the final cluster map as a GeoTIFF.
10. **Result Visualization:** Display the original raster, derived layers, and final cluster map.

### How the Notebook Interacts with the Python Modules
The execution sequence is:

`Input Raster → Raster I/O → Validation → Focal Statistics and Relief → Feature Matrix → K-Means → Diagnostics → GeoTIFF Export`

The notebook imports the relevant functions, passes their outputs between processing stages, and displays the results.

This separation ensures that the algorithms remain reusable independently of the demonstration notebook.

## 7. Running the Project

### Environment Setup
Refer to [environment.md](environment.md) for instructions on creating and activating the Python virtual environment.

### Install Dependencies
```
pip install -r requirements.txt
```

### Run Unit Tests
```
python -m unittest discover -s tests -v
```

### Run the Demonstration
Open `notebooks/geowindow_demo.ipynb` in VS Code, select the GeoWindow Python environment as the notebook kernel, and execute the cells sequentially.

## 8. Expected Outputs

The demonstration will produce:

- Focal mean raster.
- Focal median raster.
- Focal standard deviation raster.
- Local relief raster.
- Pixel-based feature matrix.
- K-Means cluster assignments.
- Clustering diagnostic plots.
- Final classified GeoTIFF.

Generated files and visualizations will be stored in the `outputs/` directory.

## 9. Development Principles

GeoWindow follows these principles:

- Modular and reusable Python implementations.
- Vectorized numerical operations wherever practical.
- Explicit and consistent NoData handling.
- Preservation of raster spatial metadata.
- Deterministic and reproducible unit tests.
- Separation of library implementation, testing, and demonstration.

## 10. Use of AI

⚠️ *Tentative:* Claude (Anthropic) helped to write, comment and test `features.py`, `clustering.py`, `diagnostics.py` and `export.py`, and to write the notes, the diagram and the proposed changes to this README. It also prepared the sample data. Evalyn made the design decisions for these modules.

---
**GeoWindow — A modular and reproducible approach to geospatial raster analysis.**