import torch
from itertools import combinations
import time

def fit_all_pairs_vectorized(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  
    G = X.T @ X
    g = X.T @ y
    sx = X.sum(dim=0)
    sy = y.sum()

    pairs = torch.tensor(list(combinations(range(X.shape[1]), 2)), dtype=torch.long, device=X.device)
    i, j = pairs[:, 0], pairs[:, 1]
    c = pairs.shape[0]

    A = torch.zeros((c, 3, 3), dtype=X.dtype, device=X.device)
    A[:, 0, 0] = float(X.shape[0],)
    A[:, 0, 1] = sx[i]
    A[:, 0, 2] = sx[j]
    A[:, 1, 0] = sx[i]
    A[:, 1, 1] = G[i, i]
    A[:, 1, 2] = G[i, j]
    A[:, 2, 0] = sx[j]
    A[:, 2, 1] = G[j, i]
    A[:, 2, 2] = G[j, j]

    b = torch.zeros((c, 3), dtype=X.dtype, device=X.device)
    b[:, 0] = sy
    b[:, 1] = g[i]
    b[:, 2] = g[j]

    betas = torch.linalg.lstsq(A, b)
    return betas.solution


def apply_vectorized_coefficients(X: torch.Tensor, coefs: torch.Tensor) -> torch.Tensor:
  p = X.shape[1]
  pairs = torch.tensor(list(combinations(range(p), 2)), dtype=torch.long, device=X.device)
  i, j = pairs[:, 0], pairs[:, 1]
  b0, b1, b2 = coefs[:, 0], coefs[:, 1], coefs[:, 2]
  return b0.unsqueeze(0) + X[:, i] * b1.unsqueeze(0) + X[:, j] * b2.unsqueeze(0)

def fit_ols_pairwise(X_ij: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    X = torch.cat(
        [
            torch.ones((X_ij.shape[0], 1), dtype=X_ij.dtype, device=X_ij.device),
            X_ij,
        ],
        dim=1,
    )
    XtX = X.T @ X
    Xty = X.T @ y
    beta =  torch.linalg.lstsq(XtX, Xty.unsqueeze(-1))
    return beta.solution.squeeze(-1)


def all_pairs_explicit_columns(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pairs = list(combinations(range(X.shape[1]), 2))
    out = torch.empty((len(pairs), 3), dtype=X.dtype, device=X.device)
    for k, (i, j) in enumerate(pairs):
        out[k] = fit_ols_pairwise(X[:, [i, j]], y)
    return out


def apply_pairwise_coefficients(X: torch.Tensor, coefs: torch.Tensor) -> torch.Tensor:
    p = X.shape[1]
    pairs = list(combinations(range(p), 2))
    n, c = X.shape[0], len(pairs)
    results = torch.empty((n, c), dtype=X.dtype, device=X.device)
    for k, (i, j) in enumerate(pairs):
        b0, b1, b2 = coefs[k]
        results[:, k] = b0 + b1 * X[:, i] + b2 * X[:, j]
    return results


evaluate = lambda preds, y:  torch.mean(torch.abs(preds - y.unsqueeze(1)), dim=0)

# def epoch(X, y, vectorized=False):
#     if vectorized:
#         coef = fit_all_pairs_vectorized(X, y)
#         preds = apply_vectorized_coefficients(X, coef)
#     else:
#         coef = all_pairs_explicit_columns(X, y)
#         preds = apply_pairwise_coefficients(X, coef)
        
#     errors = evaluate(preds, y)
#     mask = torch.argsort(errors)
#     print(errors.min())
#     return preds[:, mask[:100]]

def epoch(X, y, vectorized=False):
    t0 = time.perf_counter()
    
    t = time.perf_counter()
    if vectorized:
        coef = fit_all_pairs_vectorized(X, y)
    else:
        coef = all_pairs_explicit_columns(X, y)
    coef_time = time.perf_counter() - t

    t = time.perf_counter()
    if vectorized:
        preds = apply_vectorized_coefficients(X, coef)
    else:
        preds = apply_pairwise_coefficients(X, coef)
    pred_time = time.perf_counter() - t

    t = time.perf_counter()
    errors = evaluate(preds, y)
    error_time = time.perf_counter() - t

    t = time.perf_counter()
    mask = torch.argsort(errors)
    best = errors[mask[0]].item()
    sort_time = time.perf_counter() - t

    total = time.perf_counter() - t0

    print(
        f"""
Epoch (device: {X.device} - vectorized: {vectorized})
------
coef     : {coef_time:.3f}s
predict  : {pred_time:.3f}s
errors   : {error_time:.3f}s
sort     : {sort_time:.3f}s
total    : {total:.3f}s
best MAE : {best:.6f}
"""
    )

    return preds[:, mask[:100]]


def epoch_cpu(X, y, vectorized=False):
    t0 = time.perf_counter()

    t = time.perf_counter()
    if vectorized:
        coef = fit_all_pairs_vectorized(X, y)
    else:
        coef = all_pairs_explicit_columns(X, y)
    coef_time = time.perf_counter() - t

    t = time.perf_counter()
    if vectorized:
        preds = apply_vectorized_coefficients(X, coef)
    else:
        preds = apply_pairwise_coefficients(X, coef)
    pred_time = time.perf_counter() - t

    t = time.perf_counter()
    errors = evaluate(preds, y)
    error_time = time.perf_counter() - t

    t = time.perf_counter()
    _, mask = torch.topk(errors, 100, largest=False)
    best = errors[mask[0]].item()
    topk_time = time.perf_counter() - t

    total = time.perf_counter() - t0

    print(
        f"""
Epoch (CPU - vectorized: {vectorized})
------
coef     : {coef_time:.3f}s
predict  : {pred_time:.3f}s
errors   : {error_time:.3f}s
topk     : {topk_time:.3f}s
total    : {total:.3f}s
best MAE : {best:.6f}
"""
    )

    return preds[:, mask]

def epoch_gpu(X, y, vectorized=True):
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    torch.cuda.synchronize()
    t = time.perf_counter()
    coef = fit_all_pairs_vectorized(X, y) if vectorized else all_pairs_explicit_columns(X, y)
    torch.cuda.synchronize()
    coef_time = time.perf_counter() - t

    torch.cuda.synchronize()
    t = time.perf_counter()
    preds = (
        apply_vectorized_coefficients(X, coef)
        if vectorized
        else apply_pairwise_coefficients(X, coef)
    )
    torch.cuda.synchronize()
    pred_time = time.perf_counter() - t

    torch.cuda.synchronize()
    t = time.perf_counter()
    errors = evaluate(preds, y)
    torch.cuda.synchronize()
    error_time = time.perf_counter() - t

    torch.cuda.synchronize()
    t = time.perf_counter()
    _, mask = torch.topk(errors, 100, largest=False)
    best = errors[mask[0]].item()
    torch.cuda.synchronize()
    topk_time = time.perf_counter() - t

    torch.cuda.synchronize()
    total = time.perf_counter() - t0

    print(
        f"""
Epoch (GPU - vectorized: {vectorized})
------
coef     : {coef_time:.3f}s
predict  : {pred_time:.3f}s
errors   : {error_time:.3f}s
topk     : {topk_time:.3f}s
total    : {total:.3f}s
best MAE : {best:.6f}
"""
    )

    return preds[:, mask]


def run_experiment(device="cpu", vectorized=False, runs=5):
    X = torch.randn(100_000, 100, device=device)
    y = torch.randn(100_000, device=device)

    epoch = epoch_gpu if X.is_cuda else epoch_cpu

    for _ in range(runs):
        X = epoch(X, y, vectorized)

times = run_experiment('cpu', False)
print(times)





