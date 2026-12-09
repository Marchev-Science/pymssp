<!--<img src="pyMSSP.png" alt="pyMSSP" width="120"/>-->

# pyMSSP

[![Zenodo DOI: 10.5281/zenodo.25024015](https://zenodo.org/badge/DOI/10.5281/zenodo.25024015.svg)](https://doi.org/10.5281/zenodo.25024015)

**pyMSSP** is a PyTorch-based implementation of a self-organizing, evolutionary symbolic regression framework inspired by the Group Method of Data Handling (GMDH). It iteratively combines pairs of features through pairwise linear regression, applying a library of nonlinear primitive transformations at each epoch to discover compact, interpretable predictive formulas.

---

## How It Works

At each training epoch the algorithm:

1. **Primitives** — each input feature is projected through 8 functional forms: `lin`, `lgn` (log), `xpy` (exp), `pow` (power law), `rex` (1/x), `rey` (1/y), `sqr` (square), `snx` (sine).
2. **Pairwise cross** — all pairs of current candidate features are combined via bivariate OLS (`y = b0 + b1·f1 + b2·f2`). Optionally a **power cross** variant fits the same regression in log-space, capturing multiplicative structure.
3. **Selection** — the best-scoring combinations (by MSE or another metric) are kept as input for the next epoch, with a configurable diversity ratio to avoid premature convergence.
4. **Model graph** — the full genealogical tree of which features were combined at each epoch is stored, enabling both prediction and graph visualisation of the discovered formula.

---

## Repository Structure

```
pymssp/
├── src/                        # Core library
│   ├── mssp.py                 # MSSP model (fit / predict / evaluate / plot_graph)
│   ├── ols.py                  # LinearRegression & PairwiseLinearRegression
│   ├── data.py                 # DataManager, Normalizer, Primitives
│   ├── graph.py                # ModelGraph / Node / PrimitiveNode (inference tree)
│   └── plot.py                 # Plotting utilities and MSSPPlot mixin
│
├── demos/                      # Step-by-step development notebooks
│   ├── demo_1.ipynb            # Core MSSP loop from scratch (linear + power cross)
│   ├── demo_2.ipynb            # Vectorized OLS implementation
│   ├── demo_3.ipynb            # CPU vs GPU benchmarking & VRAM overflow handling
│   ├── X_ep0.pt                # Saved tensor used by demo notebooks
│   └── y_ep0.pt                # Saved tensor used by demo notebooks
│
├── benchmarks/                 # Performance benchmarking scripts
│   └── ols_pairwise_vectorized_benchmark.py
│
├── matlab-code/                # Original MATLAB implementation
│   └── *.m
│
├── example_bikes.ipynb         # End-to-end example: bike-sharing demand regression
├── example_housing.ipynb       # End-to-end example: California housing prices
├── california_housing.ipynb    # Minimal California housing walkthrough
├── test_boosting.ipynb         # Boosting experiment with MSSP
├── bikes_data.csv              # Bike-sharing dataset
│
├── Pipfile                     # Dependency specification (pipenv)
├── Pipfile.lock
└── LICENSE
```

---

## Environment Setup

### Prerequisites

| Requirement | Version | Check |
|---|---|---|
| Python | 3.12 | `python --version` |
| pipenv | any | `pipenv --version` |
| CUDA toolkit *(optional, for GPU)* | 12.1 | `nvcc --version` |

**Install Python 3.12** if needed:
- Linux: `sudo apt install python3.12` or use [pyenv](https://github.com/pyenv/pyenv)
- macOS: `brew install python@3.12`
- Windows: download from [python.org](https://www.python.org/downloads/)

**Install pipenv** if needed:
```bash
pip install pipenv
```

---

### Step 1 — Clone the repository

```bash
git clone https://github.com/Marchev-Science/pymssp.git
cd pymssp
```

---

### Step 2 — Create the virtual environment

```bash
pipenv --python 3.12
```

This creates a dedicated virtualenv named `pymssp` (or similar) under pipenv's managed directory. It will not affect your system Python.

---

### Step 3 — Install all dependencies

```bash
pipenv install
```

This installs:

| Package | Purpose |
|---|---|
| `torch` | All tensor operations and GPU acceleration (CUDA 12.1 wheel) |
| `numpy` | Array utilities |
| `pandas` | DataFrame support for input data |
| `scikit-learn` | Used in example notebooks |
| `matplotlib` | Model graph visualisation |
| `networkx` | Graph construction for `plot_graph` |
| `psutil` | RAM introspection for memory-safe batch sizing |
| `ipykernel` *(dev)* | Jupyter kernel registration |

> **GPU note:** the `Pipfile` pulls the PyTorch wheel from the official CUDA 12.1 index automatically. No separate `pip install torch` is needed. If you have a different CUDA version, edit the `index` in `Pipfile` before running `pipenv install`.

---

### Step 4 — Activate the environment

```bash
pipenv shell
```

Your prompt will change to show the environment name. All `python` and `jupyter` commands now run inside the virtualenv.

To leave the environment:
```bash
exit
```

---

### Step 5 — Register the kernel for Jupyter (optional)

If you use Jupyter Notebook or JupyterLab, register the environment as a kernel so notebooks can select it:

```bash
python -m ipykernel install --user --name pymssp --display-name "Python (pymssp)"
```

Then restart your IDE or Jupyter server. When opening a notebook, select **Python (pymssp)** as the kernel.

![Environment selection](env.png)

---

### Step 6 — Verify the installation

Run this from the repository root to confirm everything works:

```bash
python -c "
from src.mssp import MSSP
import torch

X = torch.rand(200, 4) + 0.1   # positive values required for pow_cross
y = 2 * X[:, 0] + X[:, 1] ** 2

model = MSSP(n_best=10, epochs=2, random_seed=0)
model.fit(X, y)
mse, cv = model.evaluate(X, y)
print(f'OK — MSE: {mse:.4f}')
"
```

Expected output (values will vary):
```
loss (mse): ... epoch: 0 , time: ...s
loss (mse): ... epoch: 1 , time: ...s
Best loss: ... after training for 1 epochs
OK — MSE: ...
```

---

### Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run Python from the **repository root**, not from inside `src/` |
| `pipenv: command not found` | Run `pip install pipenv` then retry |
| `python3.12: command not found` | Install Python 3.12 or use `pipenv --python /path/to/python3.12` |
| CUDA out of memory | Reduce `n_best`, or pass smaller batches; the solver manages VRAM automatically but very large feature sets may still OOM |
| Notebook shows wrong kernel | Repeat Step 5 and restart the Jupyter server |

---

## Quick Start

```python
from src.mssp import MSSP
import torch

# --- prepare data ---
X = torch.randn(500, 6)
y = 3 * X[:, 0] ** 2 + 0.5 * torch.log(X[:, 2].abs() + 1) + torch.randn(500) * 0.1

# --- fit ---
model = MSSP(n_best=50, epochs=5, loss_fn="mse", random_seed=42)
model.fit(X, y)

# --- predict ---
y_pred = model.predict(X, top_k=1)

# --- evaluate ---
mse, cv = model.evaluate(X, y)
print(f"MSE: {mse:.4f}  CV: {cv:.4f}")
```

### With train / validation split

```python
model.fit(X_train, y_train, X_valid=X_valid, y_valid=y_valid)
```

### Cross-validation

```python
model = MSSP(n_best=50, epochs=5, cv=5)
model.fit(X_train, y_train)
```

---

## MSSP Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `n_best` | `int` | `100` | Number of candidate solutions kept per epoch |
| `epochs` | `int` | `10` | Maximum number of evolutionary epochs |
| `loss_fn` | `str` | `"mse"` | Scoring metric: `"mse"`, `"rmse"`, `"mae"`, `"mape"`, `"r2"` |
| `early_stopping` | `bool` | `True` | Stop when validation loss stops improving |
| `patience` | `int` | `5` | Epochs to wait before early stopping triggers |
| `random_seed` | `int\|None` | `None` | Reproducibility seed for PyTorch |
| `allow_diversity` | `bool` | `True` | Enable diversity injection in selection |
| `diversity_ratio` | `float` | `0.75` | Fraction of `n_best` filled randomly from the remaining pool |
| `dropna` | `bool` | `True` | Drop rows with NaN values |
| `pow_cross` | `bool` | `True` | Enable multiplicative (log-space) pairwise cross |
| `cv` | `int\|None` | `None` | Number of cross-validation folds (disables explicit validation split) |

---

## API

### `MSSP.fit(X, y, X_valid=None, y_valid=None)`

Trains the model. Accepts NumPy arrays, Pandas DataFrames, or PyTorch tensors.  
`y` must be strictly positive when `pow_cross=True`.

### `MSSP.predict(X, top_k=1, clip=None)`

Returns predictions averaged over the top `top_k` models.  
`clip=True` clamps out-of-distribution inputs to the training range (recommended with `pow_cross`).

### `MSSP.evaluate(X, y, top_k=1, clip=None)`

Returns `(mean_mse, coefficient_of_variation)`.

### `MSSP.plot_graph(top_k=1, ax=None, colnames=None)`

Visualises the discovered formula as a binary tree.

```python
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(14, 8))
model.plot_graph(top_k=1, ax=ax, colnames=feature_names)
plt.show()
```

---

## Example Notebooks

| Notebook | Description |
|---|---|
| `example_bikes.ipynb` | Regression on the bike-sharing dataset; compares MSSP against sklearn `LinearRegression` |
| `example_housing.ipynb` | California housing prices; includes train/validation/test split and model graph visualisation |
| `california_housing.ipynb` | Minimal housing example for quick experimentation |
| `test_boosting.ipynb` | Experiments with stacking multiple MSSP predictions |

All notebooks must be run from the **repository root** so that `from src.mssp import MSSP` resolves correctly.

---

## Benchmarks

`benchmarks/ols_pairwise_vectorized_benchmark.py` measures the time to solve all pairwise OLS problems across three strategies:

| Strategy | Description |
|---|---|
| Explicit | Python loop over every column pair |
| Vectorised CPU | Single Gram matrix `X.T @ X`, batched solve |
| Vectorised GPU | Gram accumulated row-by-row via CUDA, solve on device |

```bash
python benchmarks/ols_pairwise_vectorized_benchmark.py
```

---

## MATLAB Reference Implementation

The `matlab-code/` folder contains the original MATLAB implementation of the MSSP algorithm. See [`matlab-code/README.md`](matlab-code/README.md) for details.

---

## License

See [LICENSE](LICENSE).
