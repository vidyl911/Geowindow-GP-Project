# GeoWindow
### A Reusable Python Library for Geospatial Raster Analysis

## 1. Project Overview

GeoWindow is a reusable Python library designed for geospatial raster analysis. It implements focal neighbourhood statistics, local relief calculation, feature extraction, and K-Means clustering to identify spatial patterns within raster datasets.

The project focuses on developing an efficient and modular raster-processing workflow using Python, NumPy, Rasterio, and Scikit-learn.

The library is designed to process raster datasets while maintaining spatial metadata consistency, handling NoData values safely, and supporting reproducible analysis.

### Project Objectives

1. **Raster Validation:** Validate raster dimensions, coordinate reference systems (CRS), affine transformations, and NoData values.
2. **Focal Statistics:** Calculate neighbourhood mean, median, and standard deviation using user-defined odd-sized moving windows.
3. **Local Relief:** Calculate local terrain or raster relief using neighbourhood maximum and minimum values.
4. **Feature Extraction:** Construct a multidimensional feature matrix from calculated raster layers.
5. **Spatial Clustering:** Apply K-Means clustering to group pixels based on their feature values.
6. **Cluster Diagnostics:** Evaluate different numbers of clusters (K) to understand clustering behaviour.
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
| `clustering.py` | Apply K-Means clustering to the extracted feature matrix and generate cluster labels. |
| `diagnostics.py` | Evaluate clustering performance across different K values using inertia and other diagnostics. |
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

### Step 6 — K-Means Clustering

`clustering.py` applies K-Means to the feature matrix and assigns each valid pixel to a cluster.

Feature scaling will be considered where necessary to prevent variables with larger numerical ranges from dominating the clustering process.

### Step 7 — Clustering Diagnostics

`diagnostics.py` evaluates different K values using inertia and supporting visual diagnostics.

### Step 8 — Raster Export

`export.py` reconstructs the cluster labels into the original raster dimensions and exports the classified raster as a GeoTIFF.

The output must preserve the input raster's CRS, affine transformation, and spatial dimensions.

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

---
**GeoWindow — A modular and reproducible approach to geospatial raster analysis.**