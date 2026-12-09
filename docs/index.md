---
layout: default
title: pyMSSP
---

# pyMSSP

**Self-organizing symbolic regression in PyTorch.** pyMSSP iteratively combines features with pairwise linear regression and nonlinear transformations to discover compact, interpretable predictive formulas.

[Get started](#quick-start) · [Examples](#examples) · [Source code](https://github.com/Marchev-Science/pymssp)

## What it does

At each epoch, pyMSSP transforms candidate features with nonlinear primitives, fits pairwise regressions, and keeps the best candidates for the next round. Its model graph records how features combine, so you can inspect and visualize the resulting formula.

- Supports PyTorch tensors, NumPy arrays, and pandas DataFrames.
- Offers optional multiplicative (log-space) pairwise fitting and candidate diversity.
- Evaluates with common regression metrics and supports validation data or cross-validation.
- Includes graph visualization and runnable example notebooks.

## Quick start

The repository is organized as source code under `src/`. Clone it and install its dependencies with Pipenv:

```bash
git clone https://github.com/Marchev-Science/pymssp.git
cd pymssp
pipenv --python 3.12
pipenv install
```

Fit and evaluate a model:

```python
from src.mssp import MSSP
import torch

X = torch.rand(200, 4) + 0.1
y = 2 * X[:, 0] + X[:, 1] ** 2

model = MSSP(n_best=10, epochs=2, random_seed=0)
model.fit(X, y)
y_pred = model.predict(X)
mse, cv = model.evaluate(X, y)
```

With the default `pow_cross=True`, target values must be strictly positive. See the [README installation notes](https://github.com/Marchev-Science/pymssp#environment-setup) for Python, CUDA, and Jupyter setup details.

## Examples

- [Bike sharing regression](https://github.com/Marchev-Science/pymssp/blob/main/example_bikes.ipynb)
- [California housing](https://github.com/Marchev-Science/pymssp/blob/main/example_housing.ipynb)
- [Minimal housing walkthrough](https://github.com/Marchev-Science/pymssp/blob/main/california_housing.ipynb)

Run notebooks from the repository root. Additional implementation walkthroughs are in [the demos folder](https://github.com/Marchev-Science/pymssp/tree/main/demos).

## API at a glance

```python
model = MSSP(n_best=50, epochs=5, loss_fn="mse", random_seed=42)
model.fit(X, y)
y_pred = model.predict(X, top_k=1)
mse, cv = model.evaluate(X, y)
```

`MSSP` also supports validation data in `fit`, cross-validation through `cv`, and graph plotting with `plot_graph`. See the [README API reference](https://github.com/Marchev-Science/pymssp#api).

## Project links

[Repository](https://github.com/Marchev-Science/pymssp) · [Issues](https://github.com/Marchev-Science/pymssp/issues) · [License](https://github.com/Marchev-Science/pymssp/blob/main/LICENSE)
