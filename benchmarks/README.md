# benchmarks — Performance Benchmarks

This folder contains scripts for measuring the performance of the pairwise OLS solver at the heart of pyMSSP.

---

## `ols_pairwise_vectorized_benchmark.py`

Compares three strategies for solving `y = b0 + b1·xi + b2·xj` for every column pair in a matrix `X`:

| Strategy | Description |
|---|---|
| **Explicit** | Python `for` loop over every `(i, j)` pair; builds a 3×3 system per pair |
| **Vectorised CPU** | Single `X.T @ X` Gram matrix on CPU; solves all pairs with one batched `lstsq` call |
| **Vectorised GPU** | Gram accumulated row-by-row from host RAM to CUDA; all pair-solving on GPU |

The GPU path uses the incremental Gram strategy (`_incremental_gram_host_to_cuda`) to handle datasets that exceed VRAM capacity — the same approach used in `src/ols.py`.

### Running

```bash
# from the repository root
python benchmarks/ols_pairwise_vectorized_benchmark.py
```

Requires a CUDA-capable GPU. If CUDA is unavailable, only the CPU vectorised path is timed.

### Configuration

At the top of the file:

```python
COLS = 100          # number of features (determines C(100,2) = 4950 pairs)
BYTES = 3 * 1024**3 # total RAM budget for the largest benchmark run
DTYPE = torch.float32
```

### Example output

```
X shape: (7864320, 100), ~2.92 GiB
Column pairs: 4950
Average CPU: 12.431s
Average GPU:  1.847s
Speedup CPU/GPU: 6.73x
```

---

## Relationship to `src/ols.py`

The benchmark is a standalone script; it does not import from `src/`. The `incremental_gram_host_to_cuda` function here is the prototype that was incorporated into `PairwiseLinearRegression._incremental_gram_matrix`.
