# GeoWindow — Environment Setup

## 1. Prerequisites

Ensure the following are installed:

- Python 3.11.9
- Git
- Visual Studio Code
- VS Code Python and Jupyter extensions

Verify Python:

```
python --version
```

## 2. Create Virtual Environment

From the root directory of the GeoWindow project:

```
py -3.11 -m venv .venv
```

## 3. Activate Environment

For Windows PowerShell:

```
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again.

## 4. Install Dependencies

Upgrade pip:

```
python -m pip install --upgrade pip
```

Install project dependencies:

```
pip install -r requirements.txt
```

## 5. Configure Jupyter Kernel

```
python -m ipykernel install --user --name geowindow --display-name "Python (GeoWindow)"
```

In VS Code, open `notebooks/geowindow_demo.ipynb` and select **Python (GeoWindow)** as the kernel.

## 6. Run Unit Tests

```
python -m unittest discover -s tests -v
```

## 7. Daily Development

Before starting work:

```
git pull
```

Activate the virtual environment if it is not already active:

```
.\.venv\Scripts\Activate.ps1
```

After making changes, run the relevant tests before committing and pushing your work.

---

**Environment standard:** Python 3.11.9, `venv`, and `pip`. Each team member maintains an independent local virtual environment using the shared `requirements.txt` file.