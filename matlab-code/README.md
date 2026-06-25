# matlab-code — Original MATLAB Implementation

This folder contains the original MATLAB implementation of the MSSP algorithm. The Python library in `src/` is a faithful re-implementation of the same design.

---

## Function Reference

### Modelling primitives

Each of the eight primitive functions fits a univariate regression for a single functional form and returns predictions, mean relative error, and coefficients.

| File | Formula | Notes |
|---|---|---|
| `lin.m` | `y = a0 + a1·x` | Linear |
| `lgn.m` | `y = a0 + a1·ln(x)` | Log-linear |
| `xpy.m` | `y = e^(a0 + a1·x)` | Exponential |
| `pow.m` | `y = a0·x^a1` | Power law |
| `rex.m` | `y = a0 + a1/x` | Reciprocal x |
| `rey.m` | `y = 1/(a0 + a1·x)` | Reciprocal y |
| `sqr.m` | `y = (a0 + a1·x)²` | Square |
| `snx.m` | `y = a0 + a1·sin(x)` | Sine |

`linxmod.m` is a convenience wrapper that calls all eight primitives for a single variable and collects results.

---

### Pairwise crossing

| File | Description |
|---|---|
| `xross.m` | Additive bivariate OLS: `y = b0 + b1·f1 + b2·f2` (linear cross) |
| `xrosspow.m` | Multiplicative bivariate OLS in log-space (power cross) |

---

### Population management

| File | Description |
|---|---|
| `genx.m` | Main generation function — exhaustive pairwise crossing for one epoch |
| `selec.m` | Bias selection: keeps the `n_best` solutions from the current generation |
| `ranking.m` | Ranks a list of scores low-to-high |
| `filterealc.m` | Removes columns containing NaN, Inf, or complex numbers |

---

### Feature engineering

| File | Description |
|---|---|
| `f_dat.m` | Assembles the primitive feature table from raw inputs |
| `lags.m` | Creates lag variables |
| `datefeatures.m` | Extracts calendar features from datetime vectors |
| `normalize_experiment_table.m` | Runs normalisation experiments across parameter combinations |
| `xnormalize.m` | Min-max normalisation with configurable output range |
| `xdenormalize.m` | Inverse of `xnormalize` |

---

### Model reconstruction and prediction

| File | Description |
|---|---|
| `gentree.m` | Reconstructs the genealogical tree of the selected model from the experiment log |
| `xtree.m` | Builds a visual tree object from the log table |
| `predict.m` / `forecst.m` | Apply the reconstructed model to new data (forecasting) |
| `parsetable.m` | Parses the log table for tree reconstruction |

---

### Regression helpers

| File | Description |
|---|---|
| `regra.m` | Runs MATLAB's `\` (backslash) regression |
| `initdata.m` | Loads and prepares input data |
| `intrapolx.m` | Extends dependent variable via LVPF (last value put forward) |
| `xtrapoly.m` | Polynomial extrapolation of the dependent variable |

---

### Evaluation and visualisation

| File | Description |
|---|---|
| `xvalid.m` | Computes mean relative error (MRE) on a hold-out set |
| `analysis.m` | Plots internal vs external MRE from an experiment log table |
| `predictionchart.m` | Scatter chart of predicted vs actual values |
| `regressfig.m` | Scatter plot helper for regression output |
| `sine_fiixed.m` | Standalone test/demo of the sine primitive |

---

## Correspondence with Python

| MATLAB | Python equivalent |
|---|---|
| `genx.m` | `MSSP.compute_scores` + `MSSP._fit` |
| `selec.m` | `MSSP._get_index_mask` + `MSSP._get_best_solutions` |
| `xross.m` / `xrosspow.m` | `PairwiseLinearRegression.fit` |
| `lin.m` … `snx.m` | `Primitives` methods in `src/data.py` |
| `xnormalize.m` / `xdenormalize.m` | `Normalizer` in `src/data.py` |
| `gentree.m` / `xtree.m` | `ModelGraph` / `Node` in `src/graph.py` |
| `predict.m` / `forecst.m` | `MSSP.predict` |
| `xvalid.m` | `PairwiseLinearRegression.evaluate` |
