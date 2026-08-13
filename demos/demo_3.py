import multiprocessing as mp
import time
from typing import NamedTuple, Optional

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
#
# ------------------------------------------------------------
# SECOND MODEL FAMILY: the linearized power law
#
# The multiplicative model
#
#     y = b0 * x_i^b1 * x_j^b2
#
# is linear in logs:
#
#     ln y = ln b0 + b1 * ln x_i + b2 * ln x_j
#
# which is the SAME normal-equation system with a different
# design. So it costs a second block of sufficient statistics
# accumulated off the same resident chunk -- no extra host
# memory, no extra PCIe traffic -- and then reuses
# build_pair_systems and pair_mse_from_sufficient_stats
# verbatim.
#
# Two things do NOT come for free:
#
#   1. The scores are not comparable. Linear MSE is in y units,
#      power MSE is in ln(y) units, and the power model's
#      y-space SSE is NOT a quadratic form in the log
#      statistics -- it cannot be recovered without a data
#      pass. So the families are ranked separately and each
#      takes its own slice of top_k. A single argsort over the
#      concatenation would be meaningless.
#
#   2. ln needs strictly positive inputs. Per-pair row masking
#      would break the shared Gram outright: different pairs
#      would need different row sets, so A[:, 0, 0] = n stops
#      being true. Instead each column gets one additive shift
#      that makes it positive, so every pair still legitimately
#      uses all n rows. See make_log_shift.
# ============================================================


# Sufficient statistics accumulate in float64. They are all O(p^2) or smaller
# -- G is (p, p) -- so the width costs ~80 KB total, while the data itself and
# every GEMM stay in float32.
_ACC_DTYPE = torch.float64

# Rows per reduction block inside a resident chunk. sgemm sums its k dimension
# in float32, so this bounds how many terms land in one float32 accumulator.
# Independent of the transfer chunk, which is sized for PCIe, not precision.
_GEMM_BLOCK_ROWS = 1 << 19  # 524,288

# Byte budget for the one (block, k) prediction slab the resident emit holds.
# Nothing crosses a device boundary there, so this bounds a single temporary
# rather than a transfer -- it only needs to be small next to X, not tuned.
_EMIT_BLOCK_BYTES = 256 << 20  # 256 MiB

# Where a non-positive column's minimum lands after shifting, as a fraction of
# that column's own range. This constant is the whole character of the power
# family: as it grows, ln(x + s) -> ln s + x/s and the model degenerates into
# the linear one, so the family stops contributing anything new; as it shrinks,
# the row holding the column minimum becomes an ever more extreme point in log
# space and dominates the fit. 1e-3 of range keeps genuine curvature without
# handing one observation the whole regression.
_LOG_SHIFT_FRAC = 1e-3

# Absolute floor, used only where the range-relative pad degenerates: constant
# or near-constant columns, where frac * range is 0.
_LOG_SHIFT_FLOOR = 1e-6

# Clamp on the log-space prediction before exp(). exp(80) ~ 5.5e34, comfortably
# inside float32, while exp(89) is already inf. Without this one extrapolated
# pair can emit an inf column, and the next epoch's Gram is then entirely NaN.
_LOG_PRED_CLAMP = 80.0


class Stats(NamedTuple):
    """Sufficient statistics of one design matrix against one target.

    The linear family fills these from (X, y); the power family fills a
    second, identical set from (ln(X + s_x), ln(y + s_y)). Everything
    downstream -- build_pair_systems, the lstsq, the MSE -- reads only this
    struct, which is why the second family needed no new algorithm.
    """

    G: torch.Tensor    # (p, p)  sum(x x^T)
    g: torch.Tensor    # (p,)    sum(x y)
    sx: torch.Tensor   # (p,)    sum(x)
    sy: torch.Tensor   # ()      sum(y)
    syy: torch.Tensor  # ()      sum(y^2)


class LogShift(NamedTuple):
    """Additive shifts that put the log design inside its domain."""

    x: torch.Tensor  # (p,) per-column shift; exactly 0 where already positive
    y: torch.Tensor  # ()   scalar shift for the target


def zero_stats(p: int, device: torch.device) -> Stats:
    """A fresh accumulator. O(p^2), so allocating a second one is free."""
    return Stats(
        G=torch.zeros((p, p), dtype=_ACC_DTYPE, device=device),
        g=torch.zeros((p,), dtype=_ACC_DTYPE, device=device),
        sx=torch.zeros((p,), dtype=_ACC_DTYPE, device=device),
        sy=torch.zeros((), dtype=_ACC_DTYPE, device=device),
        syy=torch.zeros((), dtype=_ACC_DTYPE, device=device),
    )


def accumulate_block(stats: Stats, Xs: torch.Tensor, ys: torch.Tensor) -> None:
    """Fold one row block into stats, in place.

    The block size is the caller's business -- see _GEMM_BLOCK_ROWS for why it
    has to be bounded. The float64 adds happen here, on the float32 GEMM
    output, so each partial carries only _GEMM_BLOCK_ROWS terms of error.
    """
    stats.G.add_((Xs.T @ Xs).to(_ACC_DTYPE))
    stats.g.add_((Xs.T @ ys).to(_ACC_DTYPE))
    stats.sx.add_(Xs.sum(dim=0, dtype=_ACC_DTYPE))
    stats.sy.add_(ys.sum(dtype=_ACC_DTYPE))
    stats.syy.add_((ys * ys).sum(dtype=_ACC_DTYPE))


def column_range(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-column (min, max) -- the bootstrap for the log shift.

    Only the first epoch pays for this. Every later epoch gets the same
    statistic for free out of the emit, which already holds each produced
    column on device before writing it back. On a 17M x 100 host tensor this
    is one ~6.8 GB streaming reduction: cheap next to a GEMM pass, but not
    free, which is exactly why it must not run again.
    """
    lo, hi = torch.aminmax(X, dim=0)
    return lo, hi


def make_log_shift(
    col_min: torch.Tensor,
    col_max: torch.Tensor,
    y: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> LogShift:
    """One additive shift per column, zero wherever the data is already positive.

    Shifting unconditionally would be wrong, not merely wasteful: re-basing a
    clean x in [2, 5] down to [range * frac, 3] destroys a genuine power law
    that the family exists to find. Only columns that actually violate the
    domain get moved, and they get moved by the least amount that leaves room
    for a well-conditioned log.

    The shift is part of the model. What gets fitted for a shifted column is
    the shifted power law y = b0 * (x_i + s_i)^b1 * (x_j + s_j)^b2, and the
    emit applies the same s_i, so the family stays self-consistent within an
    epoch. Shifts are rebuilt every epoch because X is replaced every epoch.
    """

    def _shift(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        pad = ((hi - lo) * _LOG_SHIFT_FRAC).clamp_min(_LOG_SHIFT_FLOOR)
        return torch.where(lo > 0, torch.zeros_like(lo), pad - lo)

    return LogShift(
        x=_shift(col_min, col_max).to(device=device, dtype=dtype),
        y=_shift(y.amin(), y.amax()).to(device=device, dtype=dtype),
    )


def log_design(Xs: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """ln(Xs + shift) as one fresh (rows, cols) tensor.

    The add is broadcast and fused into the allocation the log needs anyway,
    so the log design costs exactly one slab -- no separate shifted copy.

    The clamp guards a single pathological case: a near-constant column at a
    large negative value, where the pad falls back to _LOG_SHIFT_FLOOR and
    x + (floor - x) cancels to 0 in float32. That would put -inf in the Gram
    and take the whole epoch with it. Everywhere else the pad is 1e-3 of the
    column's own range and the clamp never fires.
    """
    return (Xs + shift).clamp_min_(_LOG_SHIFT_FLOOR).log_()


def _gpu_gram_batch_rows(
    p: int,
    element_size: int,
    memory_fraction: float,
    power: bool = False,
) -> int:
    """Max host rows to copy per chunk, budgeted against free VRAM.

    The only row-proportional allocations in the accumulation loop are Xb
    (rows, p) and yb (rows,); G, g, sx, sy, syy and both GEMM outputs are
    O(p^2) or smaller and do not scale with the chunk. So (p + 1) elements
    per row is the actual cost, and memory_fraction alone carries the safety
    margin. Charging a multiple of p on top -- this once used 3 * p -- just
    double-discounts the same headroom and silently caps the chunk at a third
    of what the stated fraction allows.

    The power family adds one (_GEMM_BLOCK_ROWS, p) log slab per sub-block.
    That is a second fixed cost, not a per-row one, so it belongs in the
    reserve below for exactly the reason the reserve exists -- folding it into
    the divisor would scale a bounded temporary with the whole transfer.
    """
    free, _ = torch.cuda.mem_get_info()
    max_bytes = int(free * memory_fraction)
    # The blocked reduction inside a chunk hands cuBLAS a transposed view, and
    # it materializes a couple of (_GEMM_BLOCK_ROWS, p) operands to do it.
    # That cost is fixed rather than per-row, so reserve it off the top --
    # folding it into the per-row divisor would scale it with the chunk and
    # silently shrink the transfer. Without this the chunk claimed the whole
    # budget and the real high-water mark landed at 98% of free VRAM.
    blocks = 3 if power else 2
    max_bytes -= blocks * _GEMM_BLOCK_ROWS * p * element_size
    return max(1, max_bytes // ((p + 1) * element_size))


def incremental_gram_host_to_cuda(
    X: torch.Tensor,
    y: torch.Tensor,
    cuda_device: torch.device,
    memory_fraction: float = 0.9,
    shift: Optional[LogShift] = None,
) -> tuple[Stats, Optional[Stats]]:
    """Accumulate G, g, sx, sy, syy on CUDA while X and y remain on CPU.

    When `shift` is given, a second, identical set of statistics is
    accumulated over the log design in the same loop. The chunk is already
    resident on the device at that point, so the power family costs GEMM time
    and one bounded log slab -- not a second transfer, and not a byte of host
    memory.

    syy = sum(y^2) is the one statistic demo_2 did not need. It costs a
    single scalar and is what makes the MSE of every pair computable
    without ever touching the data again.

    Two block sizes, deliberately decoupled:

      * the TRANSFER chunk fills ~memory_fraction of free VRAM, because the
        cost that matters there is PCIe round trips;
      * the ACCUMULATION block (_GEMM_BLOCK_ROWS) is small, because sgemm
        sums its k dimension in float32 internally. Over ~12M rows the
        diagonal of G reaches ~1e7, where the float32 ULP is ~1, so a
        single monolithic GEMM loses most of its significant digits --
        measured 9.9e-3 relative error, and enough to make the CPU and CUDA
        grams disagree by 2%.

    Casting the GEMM *output* to float64 cannot undo that; the damage is
    inside the reduction. Blocking the reduction and accumulating the
    partials in float64 fixes it (~1.7e-5), costs no extra memory (the
    sub-blocks are views of a chunk already resident on the device) and no
    extra transfer, so the VRAM budget above is untouched.
    """
    if X.device.type != "cpu" or y.device.type != "cpu":
        raise ValueError("incremental_gram_host_to_cuda expects X and y on CPU")
    n, p = X.shape[0], X.shape[1]
    lin = zero_stats(p, cuda_device)
    log = zero_stats(p, cuda_device) if shift is not None else None
    element_size = X.element_size()
    start = 0
    while start < n:
        batch_rows = _gpu_gram_batch_rows(
            p, element_size, memory_fraction, power=shift is not None
        )
        batch_rows = min(batch_rows, n - start)
        end = start + batch_rows
        Xb = X[start:end].to(cuda_device, non_blocking=True)
        yb = y[start:end].to(cuda_device, non_blocking=True)
        for bs in range(0, Xb.shape[0], _GEMM_BLOCK_ROWS):
            Xs = Xb[bs:bs + _GEMM_BLOCK_ROWS]
            ys = yb[bs:bs + _GEMM_BLOCK_ROWS]
            accumulate_block(lin, Xs, ys)
            if log is not None:
                Ls = log_design(Xs, shift.x)
                ls = log_design(ys, shift.y)
                accumulate_block(log, Ls, ls)
                # Free both slabs before the next sub-block allocates its own,
                # so the reserve in _gpu_gram_batch_rows covers one at a time
                # rather than one per iteration of this loop.
                del Ls, ls
        start = end
        # Drop the references BEFORE emptying the cache. empty_cache() only
        # releases blocks the allocator considers unused, so with Xb and yb
        # still bound it returned nothing and the next mem_get_info() saw
        # free VRAM short by exactly one Xb -- which is why the chunk sizes
        # oscillated downward instead of holding steady.
        del Xb, yb
        torch.cuda.empty_cache()
    return lin, log


def build_pair_systems(
    stats: Stats,
    n: int,
    pairs: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble the (c, 3, 3) normal-equation systems A and rhs b.

    A[k] = sum(z z^T) and b[k] = sum(z y) for z = [1, x_i, x_j].
    These are exactly the sufficient statistics of the pair: they are
    enough to both solve for beta and score it.

    Nothing here knows or cares which design produced `stats`. Fed the log
    block it assembles the power family's systems, and the solution comes
    back as [ln b0, b1, b2] -- which is why the second family needed no
    second solver.
    """
    G, g, sx, sy = stats.G, stats.g, stats.sx, stats.sy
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


def solve_family(
    stats: Stats,
    n: int,
    pairs: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit and score every pair of one family: (coefs, per-pair MSE).

    A and b are consumed here rather than handed back. They were only ever
    returned so the caller could score with them, and scoring is now one
    call away from the fit -- keeping two families' worth of (c, 3, 3)
    systems alive across the call boundary bought nothing.

    For the power family the returned MSE is in ln(y) units. That is not
    convertible to y units from these statistics, so it is only ever
    comparable against other power models. See select_top.
    """
    A, b = build_pair_systems(stats, n, pairs, dtype, device)
    coefs = torch.linalg.lstsq(A, b).solution
    errors = pair_mse_from_sufficient_stats(A, b, coefs, stats.syy, n)
    return coefs, errors


def select_top(
    err_lin: torch.Tensor,
    err_log: Optional[torch.Tensor],
    top_k: int,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Rank each family against itself and split top_k between them.

    The two error vectors live in different units, so they are never merged
    before sorting. With both families on, each takes half the budget; the
    linear family takes the odd one when top_k is odd.
    """
    if err_log is None:
        return torch.argsort(err_lin)[:top_k], None
    k_pow = top_k // 2
    k_lin = top_k - k_pow
    return torch.argsort(err_lin)[:k_lin], torch.argsort(err_log)[:k_pow]


def combine_selection(
    fit_lin: tuple[torch.Tensor, torch.Tensor],
    fit_log: Optional[tuple[torch.Tensor, torch.Tensor]],
    pairs: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pick the survivors of both families and stack them into one emit.

    Returns (coefs, pairs, n_lin) with the linear models first, so the emit
    only needs the single split point to know which form each row takes.

    The two reported MSEs are in different units and are printed as such.
    Reading them as if one were better than the other is the whole trap this
    split exists to avoid.
    """
    coef_lin, err_lin = fit_lin
    top_lin, top_pow = select_top(
        err_lin, None if fit_log is None else fit_log[1], top_k
    )

    print(f"best MSE  linear      : {err_lin[top_lin[0]].item():.6f}", flush=True)

    if fit_log is None or top_pow is None:
        return coef_lin[top_lin], pairs[top_lin], int(top_lin.numel())

    coef_log, err_log = fit_log
    print(
        f"best MSE  power [ln y]: {err_log[top_pow[0]].item():.6f}",
        flush=True,
    )

    coefs = torch.cat([coef_lin[top_lin], coef_log[top_pow]], dim=0)
    selected = torch.cat([pairs[top_lin], pairs[top_pow]], dim=0)
    return coefs, selected, int(top_lin.numel())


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
    shift: Optional[LogShift] = None,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    Optional[tuple[torch.Tensor, torch.Tensor]],
    torch.Tensor,
]:
    """Stream the Gram off the host, then solve every pair on device.

    Returns ((coefs, errors) for the linear family, the same for the power
    family or None, pairs). Both families are indexed by the same `pairs`
    tensor -- the pair list does not depend on the design, only the
    statistics do.
    """
    if X.device.type != 'cpu':
        raise Exception("X must live in RAM for incremental matrix multiply")

    lin, log = incremental_gram_host_to_cuda(
        X, y, cuda_device, memory_fraction=0.9, shift=shift
    )

    pairs = torch.tensor(
        list(combinations(range(X.shape[1]), 2)),
        dtype=torch.long,
        device=cuda_device,
    )

    # Keep the normal equations in the accumulator's width: the statistics
    # were gathered in float64 precisely so the solve and the MSE reduction
    # could use it. Narrowing to X.dtype here would throw that away.
    n = X.shape[0]
    fit_lin = solve_family(lin, n, pairs, _ACC_DTYPE, cuda_device)
    fit_log = (
        solve_family(log, n, pairs, _ACC_DTYPE, cuda_device)
        if log is not None
        else None
    )

    return fit_lin, fit_log, pairs


def emit_weights(
    coefs: torch.Tensor,
    pairs: torch.Tensor,
    p: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(intercept row, dense (p, k) weight matrix) for one family's emit.

    Each output column reads exactly two of the p inputs, so the emit is a
    sparse linear map; materializing it densely turns the whole batch into one
    GEMM. Both families use this -- the power family just feeds it the log
    design and exponentiates the result.
    """
    k = pairs.shape[0]
    cols = torch.arange(k, device=coefs.device)
    W = torch.zeros((p, k), dtype=coefs.dtype, device=coefs.device)
    W[pairs[:, 0], cols] = coefs[:, 1]
    W[pairs[:, 1], cols] = coefs[:, 2]
    return coefs[:, 0].unsqueeze(0), W


def emit_power(
    Lb: torch.Tensor,
    b0: torch.Tensor,
    W: torch.Tensor,
    y_shift: torch.Tensor,
) -> torch.Tensor:
    """exp(ln b0 + b1 ln x_i + b2 ln x_j) - s_y, from a prepared log block.

    Undoing the target shift here is what keeps the emitted column on the
    same scale as y, so the next epoch sees a feature comparable to what the
    linear family produces. The clamp before exp is not optional: an
    extrapolating pair can easily push the log-space prediction past 89,
    and one inf column poisons every statistic in the following epoch.
    """
    pred = torch.addmm(b0, Lb, W)
    pred.clamp_(-_LOG_PRED_CLAMP, _LOG_PRED_CLAMP)
    return pred.exp_().sub_(y_shift)


def _track_range(
    lo: torch.Tensor,
    hi: torch.Tensor,
    sl: slice,
    pred: torch.Tensor,
) -> None:
    """Fold one block of emitted columns into the running (min, max).

    This is what makes the next epoch's log shift free. The values are
    already on device and already computed; the alternative is a full extra
    reduction pass over X at the top of the next epoch.
    """
    lo[sl] = torch.minimum(lo[sl], pred.amin(dim=0))
    hi[sl] = torch.maximum(hi[sl], pred.amax(dim=0))


def _gpu_pred_batch_rows(
    p: int,
    k: int,
    element_size: int,
    memory_fraction: float,
    power: bool = False,
    host_budget_bytes: int = 512 << 20,
) -> int:
    """Max host rows per predict chunk, budgeted against both device and host.

    Two distinct widths are in play and conflating them is a trap: the copied
    batch Xb is p columns wide (the whole row travels to the device) while the
    prediction buffer is k wide. Charging only k under-counts Xb by a factor
    of p/k, which blows up exactly when top_k is doing its job and k << p.

    The GEMM form of the predict step holds exactly those two buffers, so
    (p + k) is the whole per-row cost and memory_fraction alone carries the
    safety margin. The gather form this replaced kept ~4 k-wide temporaries
    live instead.

    With the power family on there is a third row-proportional buffer: the
    (rows, p) log design the second GEMM reads. That one IS per-row here --
    unlike the Gram pass, the emit's block is the transfer chunk itself -- so
    it goes in the divisor, giving (2p + k).

    The host cap only applies when the destination is strided. There the D2H
    copy needs a contiguous staging buffer and that buffer is worth bounding
    -- this path exists to run with X already filling most of RAM. The
    single-family k == p case is the one exception: the destination is then
    all of X[start:end] and copy_ lands directly in its storage. Two families
    never hit that case even at k == p, because each writes a proper column
    sub-range and neither is contiguous.
    """
    free, _ = torch.cuda.mem_get_info()
    per_row = (2 * p + k) if power else (p + k)
    device_rows = int(free * memory_fraction) // (per_row * element_size)
    if k == p and not power:
        return max(1, device_rows)
    return max(1, min(device_rows, host_budget_bytes // (k * element_size)))


def predict_pairs_incremental(
    X: torch.Tensor,
    coefs: torch.Tensor,
    pairs: torch.Tensor,
    cuda_device: torch.device,
    memory_fraction: float = 0.9,
    n_lin: Optional[int] = None,
    shift: Optional[LogShift] = None,
) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
    """Overwrite X's leading k columns with the top-k predictions, in place.

    Returns ((n, k) view of X, per-column (min, max) of what was emitted).
    The ranges are None when the power family is off, since nothing needs
    them then.

    Rows [0:n_lin] of `coefs`/`pairs` are linear models and rows [n_lin:] are
    power models; with `shift` None the whole selection is linear. The two
    families write disjoint column ranges of the same block, and crucially
    BOTH predictions are computed before either is written back -- the log
    design is derived from the same rows the linear GEMM reads, so writing
    one family early would corrupt the other's input.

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

    # The fit carries coefficients in float64; narrow them here so the GEMM
    # runs at X's width. The emit is bandwidth-bound and its result is stored
    # back into a float32 X, so float64 arithmetic would cost throughput for
    # precision that the destination cannot hold.
    coefs = coefs.to(cuda_device, dtype=X.dtype)
    pairs = pairs.to(cuda_device)
    n_lin = k if n_lin is None else n_lin

    b0_lin, W_lin = emit_weights(coefs[:n_lin], pairs[:n_lin], p)
    if shift is None:
        b0_pow = W_pow = None
    else:
        b0_pow, W_pow = emit_weights(coefs[n_lin:], pairs[n_lin:], p)

    if shift is None:
        out_lo = out_hi = None
    else:
        out_lo = torch.full((k,), float("inf"), dtype=X.dtype, device=cuda_device)
        out_hi = torch.full((k,), float("-inf"), dtype=X.dtype, device=cuda_device)

    element_size = X.element_size()
    start = 0
    while start < n:
        batch_rows = min(
            _gpu_pred_batch_rows(
                p, k, element_size, memory_fraction, power=shift is not None
            ),
            n - start,
        )
        end = start + batch_rows
        Xb = X[start:end].to(cuda_device, non_blocking=True)

        pred_lin = torch.addmm(b0_lin, Xb, W_lin) if n_lin else None
        pred_pow = None
        if shift is not None and k > n_lin:
            Lb = log_design(Xb, shift.x)
            pred_pow = emit_power(Lb, b0_pow, W_pow, shift.y)
            del Lb

        # copy_ writes D2H straight into X's storage; assigning preds.cpu()
        # instead would allocate a full (rows, k) host temporary and then
        # memcpy it again into place.
        if pred_lin is not None:
            X[start:end, :n_lin].copy_(pred_lin)
            if out_lo is not None:
                _track_range(out_lo, out_hi, slice(0, n_lin), pred_lin)
        if pred_pow is not None:
            X[start:end, n_lin:k].copy_(pred_pow)
            _track_range(out_lo, out_hi, slice(n_lin, k), pred_pow)

        start = end
        del Xb, pred_lin, pred_pow
        torch.cuda.empty_cache()

    ranges = None if out_lo is None else (out_lo, out_hi)
    return X[:, :k], ranges


def epoch_incremental(
    X: torch.Tensor,
    y: torch.Tensor,
    top_k: int = 100,
    cuda_device: torch.device = "cuda",
    shift: Optional[LogShift] = None,
) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
    """Fully incremental epoch: gram -> closed-form MSE -> top-k predict.

    demo_2 needed three passes over the data (gram, MAE accumulation,
    top-k predict). Scoring by MSE folds the second pass into the first:
    the ranking comes straight out of the sufficient statistics, so only
    the gram pass and the final O(n * top_k) emit ever touch the rows.

    Adding the power family does not add a pass. Both stat blocks come off
    the same chunk in pass 1, and both prediction forms come out of the same
    block in pass 2.
    """
    # Pass 1: accumulate the Gram(s) (+ syy) and solve every pairwise model.
    fit_lin, fit_log, pairs = fit_all_pairs_vectorized_incremental(
        X, y, cuda_device, shift=shift
    )

    # No intermediate pass: MSE is closed-form in the statistics already on
    # device, for both families.
    coefs, selected, n_lin = combine_selection(fit_lin, fit_log, pairs, top_k)

    # Pass 2: predict only the surviving columns, overwriting X's leading
    # columns in place -> (n, k) view. NOTE: this consumes X; the caller must
    # not reuse it afterwards.
    return predict_pairs_incremental(
        X, coefs, selected, cuda_device, n_lin=n_lin, shift=shift
    )


def fit_all_pairs_vectorized(
    X: torch.Tensor,
    y: torch.Tensor,
    shift: Optional[LogShift] = None,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    Optional[tuple[torch.Tensor, torch.Tensor]],
    torch.Tensor,
]:
    """Single-shot (everything resident) fit of both families.

    The accumulation is blocked here now, where it used to be one monolithic
    `X.T @ X` in X's own dtype. Two reasons, and the second forced the first:

      * the log design has to be materialized to be multiplied, and at
        (n, p) that is a second whole X on the device -- precisely the
        allocation this file exists to avoid. Blocked, it is one bounded
        slab, the same trade the incremental path already makes.
      * once blocked, float64 partials are free, so this path stops being
        the less accurate of the two. That matters because its whole job is
        to be the reference the streamed path is checked against, and at
        12M+ rows a monolithic float32 reduction was off by ~1e-2 relative
        -- enough that a disagreement with the incremental path told you
        nothing about which one was wrong.
    """
    n, p = X.shape
    lin = zero_stats(p, X.device)
    log = zero_stats(p, X.device) if shift is not None else None

    for start in range(0, n, _GEMM_BLOCK_ROWS):
        end = min(start + _GEMM_BLOCK_ROWS, n)
        Xs = X[start:end]
        ys = y[start:end]
        accumulate_block(lin, Xs, ys)
        if log is not None:
            Ls = log_design(Xs, shift.x)
            ls = log_design(ys, shift.y)
            accumulate_block(log, Ls, ls)
            del Ls, ls

    pairs = torch.tensor(
        list(combinations(range(p), 2)),
        dtype=torch.long,
        device=X.device,
    )

    # Match the incremental path: the statistics were gathered in float64, so
    # the solve and the MSE reduction get to use it.
    fit_lin = solve_family(lin, n, pairs, _ACC_DTYPE, X.device)
    fit_log = (
        solve_family(log, n, pairs, _ACC_DTYPE, X.device)
        if log is not None
        else None
    )

    return fit_lin, fit_log, pairs


def apply_vectorized_coefficients(
    X: torch.Tensor,
    coefs: torch.Tensor,
    pairs: torch.Tensor,
    n_lin: Optional[int] = None,
    shift: Optional[LogShift] = None,
) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
    """Overwrite X's leading k columns with the top-k predictions, in place.

    Returns ((n, k) view of X, per-column (min, max) of the emitted columns),
    on whatever device X already lives on. As in predict_pairs_incremental,
    rows [0:n_lin] are linear models and rows [n_lin:] are power models.

    The expression this replaced,

        b0 + X[:, i] * b1 + X[:, j] * b2

    allocated a fresh (n, k) buffer for each gather, each product and each
    sum -- measured 3.0x X at the peak, which is what put an 18M-row CPU
    epoch at ~27 GiB against 15 GiB of RAM. Every other step of that epoch
    is O(p^2) and indifferent to n; this one line was the whole explosion.

    Two changes, both borrowed from predict_pairs_incremental:

      * each output column reads exactly two inputs, so the emit is a sparse
        linear map and collapses to one GEMM against a dense (p, k) weight
        matrix -- no gathered temporaries at all;
      * rows are processed in blocks and written back into X, so the only
        buffer that exists is one (block, k) prediction slab.

    Unlike the incremental path there is no host/device boundary here, so
    the blocking is purely to bound that slab -- nothing is being streamed.
    """
    n, p = X.shape
    k = pairs.shape[0]
    if k > p:
        raise ValueError(
            f"in-place emit needs k <= p, got k={k}, p={p}; "
            "the emitted matrix would not fit inside X"
        )

    pairs = pairs.to(X.device)
    coefs = coefs.to(device=X.device, dtype=X.dtype)
    n_lin = k if n_lin is None else n_lin

    b0_lin, W_lin = emit_weights(coefs[:n_lin], pairs[:n_lin], p)
    if shift is None:
        b0_pow = W_pow = None
        out_lo = out_hi = None
    else:
        b0_pow, W_pow = emit_weights(coefs[n_lin:], pairs[n_lin:], p)
        out_lo = torch.full((k,), float("inf"), dtype=X.dtype, device=X.device)
        out_hi = torch.full((k,), float("-inf"), dtype=X.dtype, device=X.device)

    # The power family adds a (block, p) log slab to the (block, k) of
    # predictions, so the byte budget has to charge (k + p) per row or the
    # slab silently doubles the peak this constant exists to bound.
    per_row = (k + p) if shift is not None else k
    block = max(1, _EMIT_BLOCK_BYTES // (per_row * X.element_size()))
    for start in range(0, n, block):
        end = min(start + block, n)
        # addmm reads the whole block into its own output before copy_ writes
        # any of it back, and no later block reads rows below `end`, so the
        # overwrite cannot corrupt a row that is still needed. With both
        # families live the same argument requires computing BOTH predictions
        # first: the log design reads the same rows the linear GEMM does.
        Xb = X[start:end]
        pred_lin = torch.addmm(b0_lin, Xb, W_lin) if n_lin else None
        pred_pow = None
        if shift is not None and k > n_lin:
            Lb = log_design(Xb, shift.x)
            pred_pow = emit_power(Lb, b0_pow, W_pow, shift.y)
            del Lb

        if pred_lin is not None:
            X[start:end, :n_lin].copy_(pred_lin)
            if out_lo is not None:
                _track_range(out_lo, out_hi, slice(0, n_lin), pred_lin)
        if pred_pow is not None:
            X[start:end, n_lin:k].copy_(pred_pow)
            _track_range(out_lo, out_hi, slice(n_lin, k), pred_pow)

    ranges = None if out_lo is None else (out_lo, out_hi)
    return X[:, :k], ranges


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
    shift: Optional[LogShift] = None,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    Optional[tuple[torch.Tensor, torch.Tensor]],
    torch.Tensor,
]:
    """Fit + score every pair in one pass, one pair at a time.

    Each iteration only ever holds an (n,) prediction vector, never the
    full (n, c) matrix: for p=100, c=4950, materializing that matrix (plus
    the squared-error temporary evaluate() used to build on top of it)
    cost ~40GB at n=1e6. Folding the MSE reduction into the fit loop
    mirrors what the vectorized/incremental paths already do for the same
    reason -- score from a per-pair reduction, not from a stored matrix.

    The power family is fitted the same way, on two log columns built per
    iteration. Materializing the whole (n, p) log design once would be
    faster and is exactly what this path refuses to do -- it is the honest
    reference the other two are checked against, so it keeps paying the
    per-pair cost rather than borrowing their tricks.
    """

    pairs = list(combinations(range(X.shape[1]), 2))
    c = len(pairs)

    def _empty_family() -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty((c, 3), dtype=X.dtype, device=X.device),
            torch.empty((c,), dtype=X.dtype, device=X.device),
        )

    coefs, errors = _empty_family()

    if shift is None:
        coefs_log = errors_log = None
        ylog = None
    else:
        coefs_log, errors_log = _empty_family()
        ylog = log_design(y, shift.y)

    for k, (i, j) in enumerate(pairs):

        beta = fit_ols_pairwise(
            X[:, [i, j]],
            y,
        )

        coefs[k] = beta

        pred = beta[0] + beta[1] * X[:, i] + beta[2] * X[:, j]
        errors[k] = torch.mean((pred - y) ** 2)

        if shift is None:
            continue

        li = log_design(X[:, i], shift.x[i])
        lj = log_design(X[:, j], shift.x[j])

        beta_log = fit_ols_pairwise(
            torch.stack([li, lj], dim=1),
            ylog,
        )

        coefs_log[k] = beta_log

        # Scored in log space, like the other two paths -- the y-space error
        # of a power model is not recoverable from a log-space fit.
        pred_log = beta_log[0] + beta_log[1] * li + beta_log[2] * lj
        errors_log[k] = torch.mean((pred_log - ylog) ** 2)

    pairs_tensor = torch.tensor(
        pairs,
        dtype=torch.long,
        device=X.device,
    )

    fit_log = None if shift is None else (coefs_log, errors_log)
    return (coefs, errors), fit_log, pairs_tensor


# ============================================================
# EPOCH
# ============================================================

def epoch(
    X: torch.Tensor,
    y: torch.Tensor,
    vectorized=False,
    incremental=False,
    top_k=100,
    power=False,
    col_stats=None,
    cuda_device: torch.device = "cuda",
):
    """One epoch. Returns (new X view, per-column ranges for the next epoch).

    `col_stats` is the (min, max) of X's columns. It is threaded in rather
    than measured because the previous epoch's emit already produced it for
    free -- see _track_range. Only the first epoch, which has no previous
    emit, pays for a real reduction over X.

    `col_stats` is None and stays None whenever power is off; nothing in the
    linear family needs it.
    """

    shift = None
    if power:
        # The shift has to be known BEFORE the accumulation pass, since the
        # log design is built inside it. That is the one thing this family
        # cannot derive on the fly.
        if col_stats is None:
            col_stats = column_range(X)
        device = cuda_device if incremental else X.device
        shift = make_log_shift(col_stats[0], col_stats[1], y, X.dtype, device)

    if incremental:
        # X and y live on CPU; gram/predict stream through CUDA in batches.
        return epoch_incremental(
            X, y, top_k=top_k, cuda_device=cuda_device, shift=shift
        )

    if vectorized:
        fit_lin, fit_log, pairs = fit_all_pairs_vectorized(X, y, shift=shift)
    else:
        fit_lin, fit_log, pairs = all_pairs_explicit_columns(X, y, shift=shift)

    coefs, selected, n_lin = combine_selection(fit_lin, fit_log, pairs, top_k)

    # Only the surviving columns are materialized -> (n, k).
    return apply_vectorized_coefficients(
        X,
        coefs,
        selected,
        n_lin=n_lin,
        shift=shift,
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
    power=False,
    top_k=100,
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

    # Column ranges for the log shift. None on the first epoch (nothing has
    # been emitted yet, so epoch() measures X once); every later epoch is
    # handed the ranges the previous emit already computed on device.
    col_stats = None

    for _ in range(runs):

        X, col_stats = epoch(
            X,
            y,
            vectorized=vectorized,
            incremental=incremental,
            top_k=top_k,
            power=power,
            col_stats=col_stats,
            cuda_device=device if str(device).startswith("cuda") else "cuda",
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
    power=False,
    top_k=100,
):
    """
    `power` adds the linearized power law y = b0 * x_i^b1 * x_j^b2 as a
    second model family. It costs a second Gram (same pass, same chunk) and
    splits top_k evenly between the two families, which are ranked
    separately because their errors are in different units.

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
            power,
            top_k,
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
        # device='cuda',
        device='cpu',
        vectorized=False,
        runs=1,
        monitor_interval=0.01,
        # incremental=True,
        # dataset_size=100_000,
        dataset_size=1_000_000,
        # dataset_size=18_000_000,
        power=True,
        top_k=100,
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
