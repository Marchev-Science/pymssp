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
# PAIRWISE SYMBOLIC MODEL
# ============================================================


def _gpu_gram_batch_rows(p: int, element_size: int, memory_fraction: float) -> int:
    """Max host rows to copy per chunk; heuristic from ols.PairwiseLinearRegression."""
    free, _ = torch.cuda.mem_get_info()
    max_bytes = int(free * memory_fraction)
    return max(1, max_bytes // (3 * p * element_size))


def incremental_gram_host_to_cuda(
    X: torch.Tensor,
    y: torch.Tensor,
    cuda_device: torch.device,
    memory_fraction: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Accumulate G, g, sx, sy on CUDA while X and y remain on CPU."""
    if X.device.type != "cpu" or y.device.type != "cpu":
        raise ValueError("incremental_gram_host_to_cuda expects X and y on CPU")
    n, p = X.shape[0], X.shape[1]
    dtype = X.dtype
    G = torch.zeros((p, p), dtype=dtype, device=cuda_device)
    g = torch.zeros((p,), dtype=dtype, device=cuda_device)
    sx = torch.zeros((p,), dtype=dtype, device=cuda_device)
    sy = torch.zeros((), dtype=dtype, device=cuda_device)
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
        start = end
        torch.cuda.empty_cache()
    return G, g, sx, sy

def fit_all_pairs_vectorized_incremental(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if X.device.type != 'cpu':
        raise Exception("X must live in RAM for incremental matrix multiply")

    G, g, sx, sy = incremental_gram_host_to_cuda(X, y, 'cuda', memory_fraction=0.9)

    pairs = torch.tensor(list(combinations(range(X.shape[1]), 2)), dtype=torch.long, device='cuda')
    i, j = pairs[:, 0], pairs[:, 1]
    c = pairs.shape[0]

    A = torch.zeros((c, 3, 3), dtype=X.dtype, device='cuda')
    A[:, 0, 0] = float(X.shape[0])
    A[:, 0, 1] = sx[i]
    A[:, 0, 2] = sx[j]
    A[:, 1, 0] = sx[i]
    A[:, 1, 1] = G[i, i]
    A[:, 1, 2] = G[i, j]
    A[:, 2, 0] = sx[j]
    A[:, 2, 1] = G[j, i]
    A[:, 2, 2] = G[j, j]

    b = torch.zeros((c, 3), dtype=X.dtype, device='cuda')
    b[:, 0] = sy
    b[:, 1] = g[i]
    b[:, 2] = g[j]

    betas = torch.linalg.lstsq(A, b)
    return betas.solution.cpu()


def _gpu_pred_batch_rows(width: int, element_size: int, memory_fraction: float) -> int:
    """Max host rows per predict/eval chunk; sized against the (rows, width) buffers.

    The hot loop holds a handful of (rows, width) tensors on device
    (gathered columns, the prediction buffer, the abs-error buffer), so the
    per-row cost is ~4 * width elements. This bounds VRAM instead of letting
    the full (n, c) matrix materialize at once.
    """
    free, _ = torch.cuda.mem_get_info()
    max_bytes = int(free * memory_fraction)
    # return max(1, max_bytes // (4 * width * element_size))
    # return int(max(1, max_bytes // (2.5 * width * element_size)))
    return 3_000_000


def accumulate_pair_errors_incremental(
    X: torch.Tensor,
    y: torch.Tensor,
    coefs: torch.Tensor,
    pairs: torch.Tensor,
    cuda_device: torch.device,
    memory_fraction: float = 0.9,
) -> torch.Tensor:
    """Accumulate per-pair MAE over row batches while X and y stay on CPU.

    Returns errors of shape (c,) without ever materializing the full
    (n, c) prediction matrix.
    """
    if X.device.type != "cpu" or y.device.type != "cpu":
        raise ValueError("accumulate_pair_errors_incremental expects X and y on CPU")

    n = X.shape[0]
    c = pairs.shape[0]

    coefs = coefs.to(cuda_device)
    i, j = pairs[:, 0], pairs[:, 1]
    b0 = coefs[:, 0].unsqueeze(0)
    b1 = coefs[:, 1].unsqueeze(0)
    b2 = coefs[:, 2].unsqueeze(0)

    abs_err_sum = torch.zeros((c,), dtype=X.dtype, device=cuda_device)

    element_size = X.element_size()
    start = 0
    while start < n:
        print('errors', start)
        batch_rows = min(_gpu_pred_batch_rows(c, element_size, memory_fraction), n - start)
        end = start + batch_rows
        Xb = X[start:end].to(cuda_device, non_blocking=True)
        yb = y[start:end].to(cuda_device, non_blocking=True)
        preds = b0 + Xb[:, i] * b1 + Xb[:, j] * b2
        abs_err_sum += (preds - yb.unsqueeze(1)).abs().sum(dim=0)
        start = end
        torch.cuda.empty_cache()

    return abs_err_sum / n


def predict_pairs_incremental(
    X: torch.Tensor,
    coefs: torch.Tensor,
    pairs: torch.Tensor,
    cuda_device: torch.device,
    memory_fraction: float = 0.9,
) -> torch.Tensor:
    """Predict only the given pairs over row batches, returning an (n, k) CPU tensor.

    With k = top_k this keeps the emitted matrix small (n * k) instead of the
    full n * c, so the output dimension is preserved for the next epoch while
    memory stays bounded.
    """
    if X.device.type != "cpu":
        raise ValueError("predict_pairs_incremental expects X on CPU")

    n = X.shape[0]
    k = pairs.shape[0]

    coefs = coefs.to(cuda_device)
    i, j = pairs[:, 0], pairs[:, 1]
    b0 = coefs[:, 0].unsqueeze(0)
    b1 = coefs[:, 1].unsqueeze(0)
    b2 = coefs[:, 2].unsqueeze(0)

    out = torch.empty((n, k), dtype=X.dtype)  # stays on CPU

    element_size = X.element_size()
    start = 0
    while start < n:
        batch_rows = min(_gpu_pred_batch_rows(k, element_size, memory_fraction), n - start)
        end = start + batch_rows
        Xb = X[start:end].to(cuda_device, non_blocking=True)
        preds = b0 + Xb[:, i] * b1 + Xb[:, j] * b2
        out[start:end] = preds.cpu()
        start = end
        torch.cuda.empty_cache()

    return out


def epoch_incremental(
    X: torch.Tensor,
    y: torch.Tensor,
    top_k: int = 100,
    cuda_device: torch.device = "cuda",
) -> torch.Tensor:
    """Fully incremental epoch: gram -> per-pair MAE -> top-k predict.

    Complexity moves from O(n * c) resident memory to O(batch * c) plus a
    final O(n * top_k) emit, so VRAM/RAM no longer explode with n or p.
    """
    # Pass 1: accumulate the Gram and solve every pairwise model (c, 3) on CPU.
    coef = fit_all_pairs_vectorized_incremental(X, y)

    pairs = torch.tensor(
        list(combinations(range(X.shape[1]), 2)),
        dtype=torch.long,
        device=cuda_device,
    )
    print('daee')

    # Pass 2: accumulate MAE per pair without materializing (n, c).
    errors = accumulate_pair_errors_incremental(X, y, coef, pairs, cuda_device)

    order = torch.argsort(errors)
    top = order[:top_k]

    print(f"best MAE: {errors[top[0]].item():.6f}", flush=True)

    # Pass 3: predict only the top-k columns -> (n, top_k) on CPU.
    coef_top = coef.to(cuda_device)[top]
    pairs_top = pairs[top]
    return predict_pairs_incremental(X, coef_top, pairs_top, cuda_device)


def fit_all_pairs_vectorized(
    X: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:

    G = X.T @ X
    g = X.T @ y
    sx = X.sum(dim=0)
    sy = y.sum()

    pairs = torch.tensor(
        list(combinations(range(X.shape[1]), 2)),
        dtype=torch.long,
        device=X.device,
    )

    i, j = pairs[:, 0], pairs[:, 1]
    c = pairs.shape[0]

    A = torch.zeros(
        (c, 3, 3),
        dtype=X.dtype,
        device=X.device,
    )

    A[:, 0, 0] = X.shape[0]
    A[:, 0, 1] = sx[i]
    A[:, 0, 2] = sx[j]

    A[:, 1, 0] = sx[i]
    A[:, 1, 1] = G[i, i]
    A[:, 1, 2] = G[i, j]

    A[:, 2, 0] = sx[j]
    A[:, 2, 1] = G[j, i]
    A[:, 2, 2] = G[j, j]

    b = torch.zeros(
        (c, 3),
        dtype=X.dtype,
        device=X.device,
    )

    b[:, 0] = sy
    b[:, 1] = g[i]
    b[:, 2] = g[j]

    betas = torch.linalg.lstsq(A, b)

    return betas.solution


def apply_vectorized_coefficients(
    X: torch.Tensor,
    coefs: torch.Tensor,
) -> torch.Tensor:

    p = X.shape[1]

    pairs = torch.tensor(
        list(combinations(range(p), 2)),
        dtype=torch.long,
        device=X.device,
    )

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
) -> torch.Tensor:

    pairs = list(combinations(range(X.shape[1]), 2))

    out = torch.empty(
        (len(pairs), 3),
        dtype=X.dtype,
        device=X.device,
    )

    for k, (i, j) in enumerate(pairs):
        out[k] = fit_ols_pairwise(
            X[:, [i, j]],
            y,
        )

    return out


def apply_pairwise_coefficients(
    X: torch.Tensor,
    coefs: torch.Tensor,
) -> torch.Tensor:

    p = X.shape[1]

    pairs = list(combinations(range(p), 2))

    n, c = X.shape[0], len(pairs)

    results = torch.empty(
        (n, c),
        dtype=X.dtype,
        device=X.device,
    )

    for k, (i, j) in enumerate(pairs):

        b0, b1, b2 = coefs[k]

        results[:, k] = (
            b0
            + b1 * X[:, i]
            + b2 * X[:, j]
        )

    return results


def evaluate(
    preds: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:

    return torch.mean(
        torch.abs(
            preds - y.unsqueeze(1)
        ),
        dim=0,
    )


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

        coef = fit_all_pairs_vectorized(
            X,
            y,
        )

        preds = apply_vectorized_coefficients(
            X,
            coef,
        )

    else:

        coef = all_pairs_explicit_columns(
            X,
            y,
        )

        preds = apply_pairwise_coefficients(
            X,
            coef,
        )

    errors = evaluate(
        preds,
        y,
    )

    mask = torch.argsort(errors)

    best = errors[mask[0]].item()

    print(
        f"best MAE: {best:.6f}",
        flush=True,
    )

    return preds[:, mask[:100]]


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
        device='GPU',
        vectorized=False,
        runs=5,
        monitor_interval=0.01,
        incremental=True,
        # dataset_size=18790481
        dataset_size=10_000_000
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
