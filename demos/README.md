# demos — Development Notebooks

These notebooks trace the step-by-step construction of the pyMSSP algorithm from first principles. They are intended for understanding how the library works internally, not for end-to-end usage (see the root-level example notebooks for that).

Run notebooks from inside the `demos/` directory; `X_ep0.pt` and `y_ep0.pt` are loaded with relative paths.

---

## Notebooks

### [demo_1.ipynb — Core MSSP loop](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/demos/demo_1.ipynb)

Implements the MSSP training epoch from scratch:

1. Loads `X_ep0.pt` / `y_ep0.pt` — initial primitive-transformed feature matrix from epoch 0.
2. Introduces a Python-loop baseline (`fit_ols_pairwise`) for all column pairs.
3. Builds the epoch function: fit → evaluate → select `n_best`.
4. Runs 5 epochs of **linear cross** to show feature evolution.
5. Extends to **power cross** (`ln(y) = b0 + b1·ln(f1) + b2·ln(f2)`) and combines both pools.

This notebook is the conceptual foundation for `src/mssp.py`.

---

### [demo_2.ipynb — Vectorised OLS](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/demos/demo_2.ipynb)

Demonstrates the transition from a Python loop to a fully vectorised pairwise OLS:

1. Starts with the explicit column-pair loop from `demo_1`.
2. Replaces it with a single Gram matrix `G = X.T @ X` and batched `torch.linalg.lstsq` across all pairs simultaneously.
3. Compares explicit vs. vectorised predictions to verify correctness.
4. Shows the vectorised prediction path `apply_vectorized_coefficients`.

The final vectorised design is the basis of `src/ols.py PairwiseLinearRegression`.

---

### [demo_3.ipynb — GPU acceleration & VRAM overflow](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/demos/demo_3.ipynb)

Benchmarks CPU vs GPU for the vectorised pairwise OLS and solves the VRAM overflow problem:

1. **CPU baseline** — vectorised Gram on CPU for varying dataset sizes.
2. **GPU naive** — full `X` moved to device; fails for very large matrices.
3. **VRAM overflow** — demonstrates OOM when the full matrix exceeds GPU memory.
4. **Incremental Gram** — accumulates `X.T @ X` in row-batches on CUDA while keeping `X` on host RAM; no OOM.

The incremental Gram approach is implemented in `src/ols.py PairwiseLinearRegression._incremental_gram_matrix`.

---

## Saved Tensors

| File | Description |
|---|---|
| `X_ep0.pt` | Feature matrix after epoch 0 primitives (used by all three demos) |
| `y_ep0.pt` | Target vector corresponding to `X_ep0.pt` |
