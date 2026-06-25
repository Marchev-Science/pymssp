# src — Core Library

This package contains the full pyMSSP implementation. All modules are imported via `from src.<module> import ...` when notebooks or scripts are run from the repository root.

---

## Modules

### `mssp.py` — MSSP model

The main entry point. `MSSP` inherits from `MSSPPlot` and orchestrates the evolutionary training loop.

**Key methods:**

| Method | Description |
|---|---|
| `fit(X, y, X_valid, y_valid)` | Train the model. Resets state on every call. |
| `predict(X, top_k, clip)` | Predict using the average of the top-`k` discovered models. |
| `evaluate(X, y, top_k, clip)` | Return `(mean_mse, cv)` over the top-`k` models. |
| `plot_graph(top_k, ax, colnames)` | Draw the formula tree (delegates to `plot.py`). |

**Internal flow per epoch:**

1. `compute_scores` — runs `_fit` for linear cross and (optionally) power cross.
2. `_fit` — calls `PairwiseLinearRegression.fit` then `.evaluate`; optionally log-transforms inputs/outputs for the power cross variant.
3. `_get_best_solutions` — selects `n_best` candidates with diversity injection.
4. `_on_epoch_end` — serialises coefficients, intercepts, and feature indices into `self.history`.
5. Early stopping checks `patience` epochs without improvement.

---

### `ols.py` — Ordinary Least Squares

#### `LinearRegression`

A minimal single-model OLS solver using the normal equations (`X.T @ X`)⁻¹ `X.T y`). Used inside `Primitives` to fit individual primitive transformations.

#### `PairwiseLinearRegression`

Fits `y = b0 + b1·xi + b2·xj` for every column pair simultaneously.

- **`fit(X, y)`** — builds the batched 3×3 normal-equation system for all `C(p, 2)` pairs and solves with `torch.linalg.lstsq`.
- **`predict(X)`** — applies stored coefficients to all pairs; processes in memory-safe batches.
- **`evaluate(X, y, metrics, return_preds, pow_cross)`** — returns a dict of score tensors (one entry per pair) for each requested metric.
- **Memory management** — `_calculate_batch_size` queries available RAM/VRAM before each batch to avoid OOM errors.

**Decorators (module-level):**

- `@ensure_x` — coerces `X` to a `float32` 2-D tensor.
- `@ensure_y` — coerces `y` to a flat `float32` tensor.

---

### `data.py` — Data preparation

#### `DataManager`

Thin orchestrator used by `MSSP`:

- `fit(X, y)` — normalises `X` then fits all eight primitive projections.
- `transform(X, apply_primitives, clip)` — applies the fitted normaliser and (optionally) the fitted primitives to new data.

#### `Normalizer`

Min-max scaler that maps each feature to `(ε, 1−ε)`. Supports `clip=True` to clamp out-of-range inputs before transforming.

#### `Primitives`

Fits eight univariate functional forms per input feature and stacks the resulting projections column-wise.

| Name | Formula |
|---|---|
| `lin` | `y = a0 + a1·x` |
| `lgn` | `y = a0 + a1·ln(x)` |
| `xpy` | `y = e^(a0 + a1·x)` |
| `pow` | `y = a0·x^a1` |
| `rex` | `y = a0 + a1/x` |
| `rey` | `y = 1/(a0 + a1·x)` |
| `sqr` | `y = (a0 + a1·x)²` |
| `snx` | `y = a0 + a1·sin(x)` |

Each form is fit by linearising the relationship and applying `LinearRegression`.

---

### `graph.py` — Inference tree

After training, `MSSP._build_model` constructs `ModelGraph` objects from the serialised `history`.

#### `ModelGraph`

Entry point for inference on a single discovered model. Builds a binary tree by replaying the history in reverse epoch order, then uses `torch.vmap` for vectorised prediction.

#### `Node`

An internal tree node corresponding to one epoch's pairwise cross. Stores the two feature indices, the OLS coefficients, and whether the cross was linear or power. Recursively builds child nodes down to epoch 0.

#### `PrimitiveNode`

A leaf node representing one primitive projection of a raw input feature. Applies the stored `fn_in` / `fn_out` transforms and the fitted linear coefficients.

---

### `plot.py` — Visualisation

#### `plot_model_graph(model_graph, ax, top_k, colnames)`

Standalone function. Converts a `ModelGraph` to a NetworkX `DiGraph` and renders it as a top-down binary tree with `matplotlib`.

#### `MSSPPlot`

Mixin class that `MSSP` inherits. Provides `plot_graph(top_k, ax, colnames)` as a convenience wrapper around `plot_model_graph`.

---

## Dependency Notes

| Library | Purpose |
|---|---|
| `torch` | All tensor operations, GPU acceleration, `vmap` |
| `psutil` | Query available RAM for batch-size calculation |
| `networkx` | Graph construction for model visualisation |
| `matplotlib` | Rendering model graphs |
