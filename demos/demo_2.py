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
):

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

    X = torch.randn(
        100_000,
        100,
        device=device,
    )

    y = torch.randn(
        100_000,
        device=device,
    )

    for _ in range(runs):

        X = epoch(
            X,
            y,
            vectorized=vectorized,
        )

    # --------------------------------------------------------
    # Important for CUDA
    #
    # PyTorch launches CUDA kernels asynchronously.
    # Synchronizing here ensures that the reported runtime
    # includes all GPU work.
    # --------------------------------------------------------

    if X.is_cuda:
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
        device='cpu',
        vectorized=False,
        runs=5,
        monitor_interval=0.01,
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
