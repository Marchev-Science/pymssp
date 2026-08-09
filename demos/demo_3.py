import multiprocessing as mp
import time

import psutil
import torch
from itertools import combinations

try:
    import pynvml
except ImportError:
    pynvml = None


# ============================================================
# PAIRWISE SYMBOLIC MODEL  (MSE variant of demo_2)
#
# demo_2 scored pairs with MAE, which is not expressible from
# sufficient statistics: |y - yhat| needs every residual, so
# the vectorized path had to build the (n, c) prediction
# matrix (or stream it in batches) just to rank the models.
#
# MSE is a quadratic form, so for a pair (i, j) with
# z = [1, x_i, x_j] and coefficients beta:
#
#     SSE = sum(y^2) - 2 * beta^T c + beta^T A beta
#
# where
#     A = sum(z z^T)   -> the same 3x3 system used for the fit
#     c = sum(z y)     -> the same right-hand side used for the fit
#
# Both A and c are already assembled from the Gram matrix in
# order to solve for beta. The only extra statistic MSE needs
# is the scalar syy = sum(y^2). That removes the entire second
# pass over the data and the (n, c) allocation with it.
# ============================================================


def _gpu_gram_batch_rows(p: int, element_size: int, memory_fraction: float) -> int:
    """Max host rows to copy per chunk, budgeted against free VRAM.

    The only row-proportional allocations in the accumulation loop are Xb
    (rows, p) and yb (rows,); G, g, sx, sy, syy and both GEMM outputs are
    O(p^2) or smaller and do not scale with the chunk. The true cost is
    therefore (p + 1) elements per row -- the 3 * p this used to charge
    over-budgeted by ~3x. 2 * p keeps roughly half the span as headroom for
    cuBLAS workspace and allocator fragmentation, which costs nothing:
    throughput is flat across chunk size because the loop is bound by PCIe
    bandwidth, not by how much of the card a chunk occupies.
    """
    free, _ = torch.cuda.mem_get_info()
    max_bytes = int(free * memory_fraction)
    return max(1, max_bytes // (2 * p * element_size))


def incremental_gram_host_to_cuda(
    X: torch.Tensor,
    y: torch.Tensor,
    cuda_device: torch.device,
    memory_fraction: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Accumulate G, g, sx, sy, syy on CUDA while X and y remain on CPU.

    syy = sum(y^2) is the one statistic demo_2 did not need. It costs a
    single scalar and is what makes the MSE of every pair computable
    without ever touching the data again.
    """
    if X.device.type != "cpu" or y.device.type != "cpu":
        raise ValueError("incremental_gram_host_to_cuda expects X and y on CPU")
    n, p = X.shape[0], X.shape[1]
    dtype = X.dtype
    G = torch.zeros((p, p), dtype=dtype, device=cuda_device)
    g = torch.zeros((p,), dtype=dtype, device=cuda_device)
    sx = torch.zeros((p,), dtype=dtype, device=cuda_device)
    sy = torch.zeros((), dtype=dtype, device=cuda_device)
    syy = torch.zeros((), dtype=dtype, device=cuda_device)
    element_size = X.element_size()
    start = 0
    while start < n:
        batch_rows = _gpu_gram_batch_rows(p, element_size, memory_fraction)
        batch_rows = min(batch_rows, n - start)
        end = start + batch_rows
        print(start, end)
        Xb = X[start:end].to(cuda_device, non_blocking=True)
        yb = y[start:end].to(cuda_device, non_blocking=True)
        G += Xb.T @ Xb
        g += Xb.T @ yb
        sx += Xb.sum(dim=0)
        sy += yb.sum()
        syy += yb.dot(yb)
        start = end
        # Drop the references BEFORE emptying the cache. empty_cache() only
        # releases blocks the allocator considers unused, so with Xb and yb
        # still bound it returned nothing and the next mem_get_info() saw
        # free VRAM short by exactly one Xb -- which is why the chunk sizes
        # oscillated downward instead of holding steady.
        del Xb, yb
        torch.cuda.empty_cache()
    return G, g, sx, sy, syy


def build_pair_systems(
    G: torch.Tensor,
    g: torch.Tensor,
    sx: torch.Tensor,
    sy: torch.Tensor,
    n: int,
    pairs: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble the (c, 3, 3) normal-equation systems A and rhs b.

    A[k] = sum(z z^T) and b[k] = sum(z y) for z = [1, x_i, x_j].
    These are exactly the sufficient statistics of the pair: they are
    enough to both solve for beta and score it.
    """
    i, j = pairs[:, 0], pairs[:, 1]
    c = pairs.shape[0]

    A = torch.zeros((c, 3, 3), dtype=dtype, device=device)
    A[:, 0, 0] = float(n)
    A[:, 0, 1] = sx[i]
    A[:, 0, 2] = sx[j]
    A[:, 1, 0] = sx[i]
    A[:, 1, 1] = G[i, i]
    A[:, 1, 2] = G[i, j]
    A[:, 2, 0] = sx[j]
    A[:, 2, 1] = G[j, i]
    A[:, 2, 2] = G[j, j]

    b = torch.zeros((c, 3), dtype=dtype, device=device)
    b[:, 0] = sy
    b[:, 1] = g[i]
    b[:, 2] = g[j]

    return A, b


def pair_mse_from_sufficient_stats(
    A: torch.Tensor,
    b: torch.Tensor,
    coefs: torch.Tensor,
    syy: torch.Tensor,
    n: int,
) -> torch.Tensor:
    """Per-pair MSE from (A, b, syy) alone -- no data pass, no (n, c) matrix.

        SSE = syy - 2 * beta^T b + beta^T A beta
        MSE = SSE / n

    The reduction runs in float64: syy and beta^T A beta are both O(n) in
    magnitude while their difference is O(n * mse), so in float32 the
    subtraction loses most of its significant digits on large n.
    """
    A64 = A.to(torch.float64)
    b64 = b.to(torch.float64)
    beta = coefs.to(torch.float64)

    quad = (beta * torch.einsum("cij,cj->ci", A64, beta)).sum(dim=1)
    cross = (beta * b64).sum(dim=1)

    sse = syy.to(torch.float64) - 2.0 * cross + quad

    # Cancellation can push an exactly-zero-residual fit a hair below zero.
    return (sse / n).clamp_min(0.0)


def fit_all_pairs_vectorized_incremental(
    X: torch.Tensor,
    y: torch.Tensor,
    cuda_device: torch.device = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream the Gram off the host, then solve every pair on device.

    Returns (coefs, A, b, syy, pairs). A/b/syy are handed back because the
    caller needs them to score the pairs -- they are the sufficient
    statistics, so scoring costs nothing beyond what the fit already paid.
    """
    if X.device.type != 'cpu':
        raise Exception("X must live in RAM for incremental matrix multiply")

    G, g, sx, sy, syy = incremental_gram_host_to_cuda(
        X, y, cuda_device, memory_fraction=0.9
    )

    pairs = torch.tensor(
        list(combinations(range(X.shape[1]), 2)),
        dtype=torch.long,
        device=cuda_device,
    )

    A, b = build_pair_systems(
        G, g, sx, sy, X.shape[0], pairs, X.dtype, cuda_device
    )

    betas = torch.linalg.lstsq(A, b)

    return betas.solution, A, b, syy, pairs


def _gpu_pred_batch_rows(
    p: int,
    k: int,
    element_size: int,
    memory_fraction: float,
    host_budget_bytes: int = 512 << 20,
) -> int:
    """Max host rows per predict chunk, budgeted against both device and host.

    Two distinct widths are in play and conflating them is a trap: the copied
    batch Xb is p columns wide (the whole row travels to the device) while the
    prediction buffer is k wide. Charging only k under-counts Xb by a factor
    of p/k, which blows up exactly when top_k is doing its job and k << p.

    The GEMM form of the predict step holds just those two buffers, so (p + k)
    is the true per-row cost; the 2k charged here is margin for cuBLAS
    workspace and allocator fragmentation. The gather form this replaced kept
    ~4 k-wide temporaries live instead.

    host_budget_bytes caps any staging buffer the D2H copy needs when the
    destination view is strided (k < p), so the predict pass adds a bounded
    slice of RAM on top of X rather than an unbounded one.
    """
    free, _ = torch.cuda.mem_get_info()
    device_rows = int(free * memory_fraction) // ((p + 2 * k) * element_size)
    host_rows = host_budget_bytes // (k * element_size)
    return max(1, min(device_rows, host_rows))


def predict_pairs_incremental(
    X: torch.Tensor,
    coefs: torch.Tensor,
    pairs: torch.Tensor,
    cuda_device: torch.device,
    memory_fraction: float = 0.9,
) -> torch.Tensor:
    """Overwrite X's leading k columns with the top-k predictions, in place.

    Returns an (n, k) view of X.

    The out-of-place version allocated a second (n, k) host buffer that had to
    coexist with X, since X is still being read to produce it. At k == p that
    is a clean 2 * X peak -- the exact allocation the incremental path exists
    to avoid, reintroduced at the last step.

    Row batching makes the overwrite safe. Batch [start:end] is copied to the
    device before anything is written back, and no later batch reads rows
    below `end`, so no read ever observes a clobbered row. The D2H copy_ below
    is synchronous, so the device is provably done with those rows before the
    host write lands.

    The (n, p) storage stays alive behind the returned view, so the process
    holds one X-sized buffer for good -- but never two.

    Each pair column reads exactly two of the p inputs, so the whole top-k
    emit is a sparse linear map. Materializing it as a dense (p, k) weight
    matrix turns the batch into a single GEMM:

        preds = b0 + Xb @ W,   W[i_t, t] = b1[t],  W[j_t, t] = b2[t]

    That is ~2x faster than gathering Xb[:, i] / Xb[:, j] and combining them
    elementwise, and holds half the VRAM: the gather form allocated four
    k-wide temporaries per batch, the GEMM allocates one output buffer. W
    costs p * k elements once, which is nothing next to a row batch.
    """
    if X.device.type != "cpu":
        raise ValueError("predict_pairs_incremental expects X on CPU")

    n, p = X.shape
    k = pairs.shape[0]
    if k > p:
        raise ValueError(
            f"in-place predict needs k <= p, got k={k}, p={p}; "
            "the emitted matrix would not fit inside X"
        )

    coefs = coefs.to(cuda_device)
    i, j = pairs[:, 0], pairs[:, 1]

    b0 = coefs[:, 0].unsqueeze(0)
    cols = torch.arange(k, device=cuda_device)
    W = torch.zeros((p, k), dtype=X.dtype, device=cuda_device)
    W[i, cols] = coefs[:, 1]
    W[j, cols] = coefs[:, 2]

    element_size = X.element_size()
    start = 0
    while start < n:
        batch_rows = min(
            _gpu_pred_batch_rows(p, k, element_size, memory_fraction),
            n - start,
        )
        end = start + batch_rows
        Xb = X[start:end].to(cuda_device, non_blocking=True)
        preds = torch.addmm(b0, Xb, W)
        # copy_ writes D2H straight into X's storage; assigning preds.cpu()
        # instead would allocate a full (rows, k) host temporary and then
        # memcpy it again into place.
        X[start:end, :k].copy_(preds)
        start = end
        del Xb, preds
        torch.cuda.empty_cache()

    return X[:, :k]


def epoch_incremental(
    X: torch.Tensor,
    y: torch.Tensor,
    top_k: int = 100,
    cuda_device: torch.device = "cuda",
) -> torch.Tensor:
    """Fully incremental epoch: gram -> closed-form MSE -> top-k predict.

    demo_2 needed three passes over the data (gram, MAE accumulation,
    top-k predict). Scoring by MSE folds the second pass into the first:
    the ranking comes straight out of the sufficient statistics, so only
    the gram pass and the final O(n * top_k) emit ever touch the rows.
    """
    # Pass 1: accumulate the Gram (+ syy) and solve every pairwise model.
    coef, A, b, syy, pairs = fit_all_pairs_vectorized_incremental(X, y, cuda_device)

    # No pass 2: MSE is closed-form in the statistics already on device.
    errors = pair_mse_from_sufficient_stats(A, b, coef, syy, X.shape[0])

    order = torch.argsort(errors)
    top = order[:top_k]

    print(f"best MSE: {errors[top[0]].item():.6f}", flush=True)

    # Pass 2: predict only the top-k columns, overwriting X's leading columns
    # in place -> (n, top_k) view. NOTE: this consumes X; the caller must not
    # reuse it afterwards.
    coef_top = coef[top]
    pairs_top = pairs[top]
    return predict_pairs_incremental(X, coef_top, pairs_top, cuda_device)


def fit_all_pairs_vectorized(
    X: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-shot (everything resident) fit; also returns the statistics."""

    G = X.T @ X
    g = X.T @ y
    sx = X.sum(dim=0)
    sy = y.sum()
    syy = y.dot(y)

    pairs = torch.tensor(
        list(combinations(range(X.shape[1]), 2)),
        dtype=torch.long,
        device=X.device,
    )

    A, b = build_pair_systems(
        G,
        g,
        sx,
        sy,
        X.shape[0],
        pairs,
        X.dtype,
        X.device,
    )

    betas = torch.linalg.lstsq(A, b)

    return betas.solution, A, b, syy, pairs


def apply_vectorized_coefficients(
    X: torch.Tensor,
    coefs: torch.Tensor,
    pairs: torch.Tensor,
) -> torch.Tensor:
    """Materialize predictions for the given pairs only -> (n, len(pairs))."""

    i, j = pairs[:, 0], pairs[:, 1]

    b0 = coefs[:, 0]
    b1 = coefs[:, 1]
    b2 = coefs[:, 2]

    return (
        b0.unsqueeze(0)
        + X[:, i] * b1.unsqueeze(0)
        + X[:, j] * b2.unsqueeze(0)
    )


def fit_ols_pairwise(
    X_ij: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:

    X = torch.cat(
        [
            torch.ones(
                (X_ij.shape[0], 1),
                dtype=X_ij.dtype,
                device=X_ij.device,
            ),
            X_ij,
        ],
        dim=1,
    )

    XtX = X.T @ X
    Xty = X.T @ y

    beta = torch.linalg.lstsq(
        XtX,
        Xty.unsqueeze(-1),
    )

    return beta.solution.squeeze(-1)


def all_pairs_explicit_columns(
    X: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit + score every pair in one pass, one pair at a time.

    Each iteration only ever holds an (n,) prediction vector, never the
    full (n, c) matrix: for p=100, c=4950, materializing that matrix (plus
    the squared-error temporary evaluate() used to build on top of it)
    cost ~40GB at n=1e6. Folding the MSE reduction into the fit loop
    mirrors what the vectorized/incremental paths already do for the same
    reason -- score from a per-pair reduction, not from a stored matrix.
    """

    pairs = list(combinations(range(X.shape[1]), 2))
    c = len(pairs)

    coefs = torch.empty(
        (c, 3),
        dtype=X.dtype,
        device=X.device,
    )

    errors = torch.empty(
        (c,),
        dtype=X.dtype,
        device=X.device,
    )

    for k, (i, j) in enumerate(pairs):

        beta = fit_ols_pairwise(
            X[:, [i, j]],
            y,
        )

        coefs[k] = beta

        pred = beta[0] + beta[1] * X[:, i] + beta[2] * X[:, j]
        errors[k] = torch.mean((pred - y) ** 2)

    pairs_tensor = torch.tensor(
        pairs,
        dtype=torch.long,
        device=X.device,
    )

    return coefs, errors, pairs_tensor


# ============================================================
# EPOCH
# ============================================================

def epoch(
    X: torch.Tensor,
    y: torch.Tensor,
    vectorized=False,
    incremental=False,
    top_k=100,
):

    if incremental:
        # X and y live on CPU; gram/predict stream through CUDA in batches.
        return epoch_incremental(X, y, top_k=top_k)

    if vectorized:

        coef, A, b, syy, pairs = fit_all_pairs_vectorized(
            X,
            y,
        )

        # Score from the sufficient statistics; the (n, c) prediction
        # matrix is never built.
        errors = pair_mse_from_sufficient_stats(
            A,
            b,
            coef,
            syy,
            X.shape[0],
        )

        mask = torch.argsort(errors)
        top = mask[:top_k]

        print(
            f"best MSE: {errors[top[0]].item():.6f}",
            flush=True,
        )

        # Only the surviving columns are materialized -> (n, top_k).
        return apply_vectorized_coefficients(
            X,
            coef[top],
            pairs[top],
        )

    coef, errors, pairs = all_pairs_explicit_columns(
        X,
        y,
    )

    mask = torch.argsort(errors)
    top = mask[:top_k]

    print(
        f"best MSE: {errors[top[0]].item():.6f}",
        flush=True,
    )

    # Only the surviving columns are materialized -> (n, top_k).
    return apply_vectorized_coefficients(
        X,
        coef[top],
        pairs[top],
    )


# ============================================================
# WORKER PROCESS
# ============================================================

def worker_process(
    device,
    vectorized,
    runs,
    start_event,
    done_event,
    incremental=False,
    dataset_size=100_000,
):
    """
    Process 1.

    The worker waits for the monitor to establish the
    pre-experiment memory baseline.

    The timer starts immediately after start_event is set.

    X/y are intentionally allocated AFTER the baseline.
    """

    # --------------------------------------------------------
    # Wait for monitor to establish baseline
    # --------------------------------------------------------

    start_event.wait()

    # --------------------------------------------------------
    # Experiment begins here
    # --------------------------------------------------------

    # Incremental mode keeps X/y in RAM and streams batches through CUDA,
    # so it must allocate on CPU regardless of the compute device.
    alloc_device = "cpu" if incremental else device

    X = torch.randn(dataset_size, 100, device=alloc_device)
    y = torch.randn(dataset_size, device=alloc_device)

    for _ in range(runs):

        X = epoch(
            X,
            y,
            vectorized=vectorized,
            incremental=incremental,
        )

    # --------------------------------------------------------
    # Important for CUDA
    #
    # PyTorch launches CUDA kernels asynchronously.
    # Synchronizing here ensures that the reported runtime
    # includes all GPU work.
    # --------------------------------------------------------

    if X.is_cuda or (incremental and torch.cuda.is_available()):
        torch.cuda.synchronize()

    # Tell parent/monitor that computation is complete.
    done_event.set()


# ============================================================
# MONITOR PROCESS
# ============================================================

def monitor_process(
    worker_pid,
    start_event,
    done_event,
    result_queue,
    gpu_indices,
    interval=0.01,
):
    """
    Process 2.

    Measures:

        peak RAM
        peak VRAM

    Both are reported as DELTAS relative to the
    pre-experiment baseline.
    """

    worker = psutil.Process(
        worker_pid
    )

    # --------------------------------------------------------
    # RAM BASELINE
    # --------------------------------------------------------

    baseline_ram = worker.memory_info().rss

    # --------------------------------------------------------
    # INITIALIZE NVML
    # --------------------------------------------------------

    nvml_handles = []

    if gpu_indices:

        if pynvml is None:
            raise RuntimeError(
                "pynvml is required for GPU monitoring.\n"
                "Install it with:\n"
                "pip install nvidia-ml-py"
            )

        pynvml.nvmlInit()

        for gpu_index in gpu_indices:

            handle = (
                pynvml.nvmlDeviceGetHandleByIndex(
                    gpu_index
                )
            )

            nvml_handles.append(handle)

    # --------------------------------------------------------
    # VRAM BASELINE
    # --------------------------------------------------------

    baseline_vram = 0

    for handle in nvml_handles:

        memory = (
            pynvml.nvmlDeviceGetMemoryInfo(
                handle
            )
        )

        baseline_vram += memory.used

    # --------------------------------------------------------
    # Tell worker that baseline is ready
    # --------------------------------------------------------

    start_event.set()

    # --------------------------------------------------------
    # PEAK VALUES
    # --------------------------------------------------------

    peak_ram = 0
    peak_vram = 0

    # --------------------------------------------------------
    # Monitor until computation is finished
    # --------------------------------------------------------

    while not done_event.is_set():

        try:

            # ------------------------------------------------
            # RAM
            # ------------------------------------------------

            current_ram = (
                worker.memory_info().rss
            )

            ram_delta = max(
                0,
                current_ram - baseline_ram,
            )

            peak_ram = max(
                peak_ram,
                ram_delta,
            )

            # ------------------------------------------------
            # VRAM
            # ------------------------------------------------

            current_vram = 0

            for handle in nvml_handles:

                memory = (
                    pynvml.nvmlDeviceGetMemoryInfo(
                        handle
                    )
                )

                current_vram += memory.used

            vram_delta = max(
                0,
                current_vram - baseline_vram,
            )

            peak_vram = max(
                peak_vram,
                vram_delta,
            )

            time.sleep(interval)

        except psutil.NoSuchProcess:

            break

    # --------------------------------------------------------
    # FINAL SAMPLE
    # --------------------------------------------------------

    try:

        current_ram = (
            worker.memory_info().rss
        )

        ram_delta = max(
            0,
            current_ram - baseline_ram,
        )

        peak_ram = max(
            peak_ram,
            ram_delta,
        )

    except psutil.NoSuchProcess:
        pass

    # --------------------------------------------------------
    # Final VRAM sample
    # --------------------------------------------------------

    current_vram = 0

    for handle in nvml_handles:

        memory = (
            pynvml.nvmlDeviceGetMemoryInfo(
                handle
            )
        )

        current_vram += memory.used

    vram_delta = max(
        0,
        current_vram - baseline_vram,
    )

    peak_vram = max(
        peak_vram,
        vram_delta,
    )

    # --------------------------------------------------------
    # Cleanup NVML
    # --------------------------------------------------------

    if nvml_handles:
        pynvml.nvmlShutdown()

    # --------------------------------------------------------
    # Return results
    # --------------------------------------------------------

    result_queue.put(
        {
            "peak_ram": peak_ram,
            "peak_vram": peak_vram,
        }
    )


# ============================================================
# EXPERIMENT
# ============================================================

def run_experiment(
    device="cuda",
    vectorized=True,
    runs=5,
    monitor_interval=0.01,
    incremental=False,
    dataset_size=100_000,
):
    """
    Returns:

        {
            "total_time": seconds,
            "peak_ram": GB,
            "peak_vram": GB,
        }

    RAM:
        peak worker RSS minus worker RSS before X/y allocation.

    VRAM:
        peak GPU memory used minus GPU memory used before
        X/y allocation.

    The timer starts immediately before the worker begins
    allocating X/y.
    """

    # --------------------------------------------------------
    # Validate device
    # --------------------------------------------------------

    if device.startswith("cuda"):

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but CUDA is unavailable."
            )

        if pynvml is None:
            raise RuntimeError(
                "GPU monitoring requires pynvml.\n"
                "Install with:\n"
                "pip install nvidia-ml-py"
            )

    # --------------------------------------------------------
    # GPU to monitor
    # --------------------------------------------------------

    gpu_indices = []

    if device.startswith("cuda"):

        if ":" in device:

            gpu_index = int(
                device.split(":")[1]
            )

        else:

            gpu_index = torch.cuda.current_device()

        gpu_indices.append(
            gpu_index
        )

    # --------------------------------------------------------
    # Synchronization
    # --------------------------------------------------------

    start_event = mp.Event()
    done_event = mp.Event()

    result_queue = mp.Queue()

    # --------------------------------------------------------
    # Worker
    # --------------------------------------------------------

    worker = mp.Process(
        target=worker_process,
        args=(
            device,
            vectorized,
            runs,
            start_event,
            done_event,
            incremental,
            dataset_size,
        ),
        name="symbolic-model-worker",
    )

    worker.start()

    # --------------------------------------------------------
    # Monitor
    # --------------------------------------------------------

    monitor = mp.Process(
        target=monitor_process,
        args=(
            worker.pid,
            start_event,
            done_event,
            result_queue,
            gpu_indices,
            monitor_interval,
        ),
        name="memory-monitor",
    )

    monitor.start()

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Wait until the monitor has established the baseline.
    #
    # The worker is blocked on start_event.
    #
    # Once the event is set, the worker starts allocating X/y.
    # --------------------------------------------------------

    start_event.wait()

    # --------------------------------------------------------
    # Start exact experiment timer
    # --------------------------------------------------------

    t0 = time.perf_counter()

    # --------------------------------------------------------
    # Wait for worker
    # --------------------------------------------------------

    worker.join()

    total_time = (
        time.perf_counter() - t0
    )

    # --------------------------------------------------------
    # Wait for monitor to collect final sample
    # --------------------------------------------------------

    monitor.join()

    # --------------------------------------------------------
    # Get memory results
    # --------------------------------------------------------

    memory = result_queue.get()

    # --------------------------------------------------------
    # Convert bytes -> GB
    # --------------------------------------------------------

    peak_ram = (
        memory["peak_ram"]
        / (1024 ** 3)
    )

    peak_vram = (
        memory["peak_vram"]
        / (1024 ** 3)
    )

    return {
        "total_time": total_time,
        "peak_ram": peak_ram,
        "peak_vram": peak_vram,
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # CUDA + multiprocessing should use spawn.
    mp.set_start_method(
        "spawn",
        force=True,
    )

    # device = (
    #     "cuda"
    #     if torch.cuda.is_available()
    #     else "cpu"
    # )

    report = run_experiment(
        device='cuda',
        # device='cpu',
        vectorized=True,
        runs=10,
        monitor_interval=0.01,
        incremental=True,
        # dataset_size=100_000
        # dataset_size=1_000_000
        dataset_size=18_000_000
    )

    print()
    print("================ REPORT ================")
    print(
        f"total_time : "
        f"{report['total_time']:.3f} s"
    )
    print(
        f"peak_ram   : "
        f"{report['peak_ram']:.3f} GB"
    )
    print(
        f"peak_vram  : "
        f"{report['peak_vram']:.3f} GB"
    )
    print("========================================")
