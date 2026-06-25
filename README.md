<img src="pyMSSP.png" alt="pyMSSP" width="120"/>

# pyMSSP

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

## Installation

Requires **Python 3.12** and [pipenv](https://pipenv.pypa.io/).

```bash
# 1. Clone the repository
git clone https://github.com/Marchev-Science/pymssp.git
cd pymssp

# 2. Create and activate the virtual environment
pipenv shell

# 3. Install dependencies
pipenv install
```

GPU acceleration requires a CUDA 12.1-compatible environment; the `Pipfile` pulls the matching PyTorch wheel automatically.

After installation, restart your IDE / Jupyter kernel and select the new virtual environment when prompted for a kernel.

![Environment selection](env.png)

> **Tip:** `pipenv --venv` prints the path to the environment if your IDE needs it.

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
