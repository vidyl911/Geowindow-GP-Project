# GeoWindow — Development Setup & Collaboration Guide

This document establishes the development environment, Git collaboration workflow, and coding conventions for the GeoWindow project.

Both team members must follow these guidelines to maintain consistency and ensure smooth integration of their contributions.

---

# 1. Development Environment

## 1.1 Required Software

Install the following software:

| Software | Purpose |
|---|---|
| Python 3.11.9 | Python development |
| Visual Studio Code | Development environment |
| Git | Version control |
| GitHub | Shared repository and collaboration |

## 1.2 VS Code Extensions

Install these extensions through `Ctrl + Shift + X`:

| Extension | Publisher | Purpose |
|---|---|---|
| Python | Microsoft | Python language support |
| Pylance | Microsoft | IntelliSense and code analysis |
| Jupyter | Microsoft | Notebook execution |

## 1.3 Verify Installations

Open the VS Code PowerShell terminal:

```
python --version
git --version
```

Expected Python version:

```
Python 3.11.9
```

---

# 2. Clone the GitHub Repository

Open the Geowindow GitHub repository and copy its HTTPS URL.

Clone the repository:

```
git clone <GITHUB_REPOSITORY_URL>
```

Navigate into the project:

```
cd Geowindow
```

Open the project in VS Code:

```
code .
```

---

# 3. Git Branching Strategy

The project uses three branches:

```text
main
│
├── dev/Viplove
│
└── dev/Evalyn
```

| Branch | Owner | Purpose |
|---|---|---|
| `main` | Viplove | Stable and integrated project |
| `dev/Viplove` | Viplove | Individual development |
| `dev/Evalyn` | Evalyn | Individual development |

Both development branches originate from `main`.

## 3.1 Switch to Your Assigned Branch

First, retrieve remote branch information:

```
git fetch origin
```

Viplove:

```
git switch --track origin/dev/Viplove
```

Evalyn:

```
git switch --track origin/dev/Evalyn
```

If the local branch already exists, use:

```
git switch dev/Viplove
```

or:

```
git switch dev/Evalyn
```

Verify the active branch:

```
git branch
```

The branch marked with `*` is your current working branch.

**Important:** All development must happen on your assigned branch. Do not commit directly to `main`.

---

# 4. Python Environment Setup

Each team member must create an independent virtual environment.

From the GeoWindow project root:

### Step 1 — Create the environment

```
py -3.11 -m venv .venv
```

### Step 2 — Activate it

```
.\.venv\Scripts\Activate.ps1
```

### Step 3 — Upgrade pip

```
python -m pip install --upgrade pip
```

### Step 4 — Install dependencies

```
pip install -r requirements.txt
```

### Step 5 — Register the Jupyter kernel

```
python -m ipykernel install --user --name geowindow --display-name "Python (GeoWindow)"
```

Open `notebooks/geowindow_demo.ipynb` and select **Python (GeoWindow)** as the kernel.

Refer to `environment.md` for the setup commands.

---

# 5. Understanding the GeoWindow Library

The project consists of three primary components:

| Component | Responsibility |
|---|---|
| `geowindow/` | Core Python implementation |
| `tests/` | Independent unit testing |
| `notebooks/` | End-to-end demonstration |

## 5.1 Core Python Modules

All reusable algorithms must be implemented inside the `geowindow/` package.

| Module | Responsibility |
|---|---|
| `raster_io.py` | Raster reading and metadata retrieval |
| `validation.py` | Raster validation, CRS, affine transform and NoData checks |
| `focal.py` | Focal mean, median and standard deviation |
| `relief.py` | Local relief calculation |
| `features.py` | Feature matrix construction and valid-pixel masking |
| `clustering.py` | K-Means clustering and cluster assignment |
| `diagnostics.py` | K-sensitivity analysis and clustering evaluation |
| `export.py` | Cluster raster reconstruction and GeoTIFF export |

Each module must have a clearly defined responsibility. Avoid duplicating functionality across modules.

## 5.2 Unit Testing

Each major module has a corresponding test file inside `tests/`.

| Implementation | Corresponding test |
|---|---|
| `validation.py` | `test_validation.py` |
| `focal.py` | `test_focal.py` |
| `relief.py` | `test_relief.py` |
| `features.py` | `test_features.py` |
| `clustering.py` | `test_clustering.py` |
| `diagnostics.py` | `test_diagnostics.py` |
| `export.py` | `test_export.py` |

Tests should use small synthetic raster datasets with predictable values and expected results.

Run all tests using:

```
python -m unittest discover -s tests -v
```

## 5.3 Jupyter Notebook Demonstration

The notebook `notebooks/geowindow_demo.ipynb` demonstrates the complete library workflow.

The notebook does not contain the core algorithm implementations.

Instead, it imports functions from the Python modules and executes them sequentially.

The intended processing sequence is:

1. Load input raster.
2. Validate raster properties.
3. Calculate focal statistics.
4. Calculate local relief.
5. Construct the feature matrix.
6. Apply K-Means clustering.
7. Evaluate different K values.
8. Export the final cluster raster.
9. Visualize the results.

Each stage uses the outputs of the preceding stages.

**Development rule:** Implement reusable functions in `.py` modules, verify them through unit tests, and demonstrate their functionality in the notebook.

---

# 6. Library Development Guidelines

Both team members must follow these conventions:

1. Implement algorithms inside their designated Python modules.
2. Keep functions modular and reusable.
3. Use meaningful function and variable names.
4. Include appropriate documentation and comments.
5. Handle NoData values and invalid inputs explicitly.
6. Preserve raster dimensions and spatial metadata wherever required.
7. Write corresponding unit tests for new functionality.
8. Avoid placing core processing logic directly inside notebook cells.
9. Coordinate changes to shared function interfaces before integration.

Before implementing a module, agree on its expected inputs, outputs, and function signatures with the other team member.

This prevents integration conflicts.

---

# 7. Daily Git Development Workflow

Before starting development:

```
git status
git pull
```

Make sure you are on your assigned branch.

After implementing changes:

```
git add .
git commit -m "Describe your changes"
git push
```

Example commit messages:

```
Implement raster validation functions
Add vectorized focal statistics
Implement local relief calculation
Add feature matrix construction
Implement K-Means clustering
Add clustering diagnostics
Implement GeoTIFF export
```

Commit related changes together rather than making one large commit containing unrelated work.

---

# 8. Pull Request and Review Workflow

All completed contributions must be reviewed before entering `main`.

### Step 1 — Push your development branch

```
git push
```

### Step 2 — Create a Pull Request

On GitHub:

1. Open the GeoWindow repository.
2. Select Pull Requests.
3. Click New Pull Request.
4. Select your development branch as the source.
5. Select `main` as the destination.
6. Provide a description of the implemented changes.
7. Submit the pull request.

### Step 3 — Code Review

Viplove is responsible for reviewing contributions before they are merged into `main`.

The review should check:

- Correctness of the implementation.
- Consistency with the agreed module interfaces.
- Unit test coverage and results.
- NoData and spatial metadata handling.
- Code readability and maintainability.
- Compatibility with the existing library.

If changes are required, they must be completed on the original development branch.

### Step 4 — Approval and Merge

Once the changes are reviewed and approved, Viplove merges the pull request into `main`.

Evalyn should not merge her own pull requests.

---

# 9. Keeping Development Branches Updated

After changes have been merged into `main`, both team members should synchronize their development branches.

First, retrieve the latest remote changes:
```
git fetch origin
```

**For Viplove:**
```
git switch dev/Viplove
git merge origin/main
```

**For Evalyn:**
```
git switch dev/Evalyn
git merge origin/main
```

Resolve any merge conflicts carefully, run the relevant unit tests, and push the updated development branch if necessary.

### Windows PROJ Environment Configuration

On some Windows systems, an existing `PROJ_LIB` environment variable configured by another application (such as PostgreSQL/PostGIS) may conflict with the PROJ resources bundled with Rasterio.

If Rasterio reports PROJ database or CRS-related errors, open a VS Code PowerShell terminal and run:

```powershell
$env:PROJ_LIB = $null
```

This removes the conflicting variable for the current terminal session only. Then rerun the GeoWindow tests or application.

Check the current value using:

```powershell
$env:PROJ_LIB
```

If the command returns an empty value, no `PROJ_LIB` override is active in that session.

This configuration does not modify PostgreSQL, PostGIS, or the system-wide Windows environment variables.

# 10. Final Collaboration Rules

1. Work exclusively on your assigned development branch.
2. Never commit directly to `main`.
3. Keep your local repository synchronized.
4. Implement algorithms in the appropriate Python modules.
5. Test functionality before submitting changes.
6. Coordinate shared function interfaces.
7. Submit pull requests targeting `main`.
8. Viplove reviews and approves changes before merging.
9. Keep the `main` branch stable and functional.

---

**GeoWindow Development Standard**

Python 3.11.9 | VS Code | Git | GitHub | `venv` | `pip`

**Branching Standard**

`main` | `dev/Viplove` | `dev/Evalyn`

**Integration Standard**

Independent development → Unit testing → Pull request → Viplove's review → Merge into `main`.