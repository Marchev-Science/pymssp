import torch
from itertools import combinations
from typing import NamedTuple
import psutil

# Clamp on a log-space prediction before exp(). exp(80) ~ 5.5e34, comfortably
# inside float64, while exp(89) is already inf -- and one inf turns the whole
# reduction into NaN.
_LOG_PRED_CLAMP = 80.0

def ensure_x(func):
    def wrapper(self, X, *args, **kwargs):
        if not isinstance(X, torch.Tensor):
            X = torch.as_tensor(X, dtype=torch.float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.dtype != torch.float:
            X = X.float()
        return func(self, X, *args, **kwargs)
    return wrapper

def ensure_y(func):
    def wrapper(self, X, y, *args, **kwargs):
        if not isinstance(y, torch.Tensor):
            y = torch.as_tensor(y, dtype=torch.float)
        if y.ndim != 1:
            if y.ndim > 2:
                raise ValueError(f"Y must be a 1D or 2D tensor, received {y.ndim}D")
            if y.shape[1] != 1:
                raise ValueError(f"Y must be a 1D tensor, received {y.shape[1]} columns")
            y = y.flatten()
        if y.dtype != torch.float:
            y = y.float()
        return func(self, X, y, *args, **kwargs)
    return wrapper


class LinearRegression:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @ensure_y
    @ensure_x
    def fit(self, X, y):
        X_aug = torch.cat(
            [
                torch.ones(X.shape[0], 1).to(X.device), 
                X
            ], 
            dim=1
        ).float()

        theta = torch.linalg.inv(X_aug.T @ X_aug) @ X_aug.T @ y.float()
        theta = theta.squeeze()
        self.intercept_ = theta[0]
        self.coef_ = theta[1:]
        return self

    
    @ensure_x
    def predict(self, X):
        return self.intercept_ + X.to(self.device) @ self.coef_.to(self.device)

    def fit_predict(self, X, y):
        self.fit(X, y)
        return self.predict(X)


class PairwiseFit(NamedTuple):
    '''
    One fitted family: every pair's coefficients for a single design.

    Kept as a value rather than as attributes on the regressor so that
    several families -- solved from the same statistics pass -- can coexist
    instead of overwriting one another.
    '''

    coef_: torch.Tensor       # (C, 5) [x_i, x_j, x_i^2, x_j^2, x_i x_j]
    intercept_: torch.Tensor  # (C,)
    betas: torch.Tensor       # (C, 3) or (C, 6), the width actually fitted
    i: torch.Tensor           # (C,) first column of each pair
    j: torch.Tensor           # (C,) second column of each pair
    C: int
    quadratic: bool


class PairwiseLinearRegression:
    def __init__(self, metrics, memory_threshold=0.75):
        self._validate_memory_threshold(memory_threshold)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metrics = metrics if isinstance(metrics, list) else [metrics]

    def _validate_memory_threshold(self, memory_threshold):
        memory_threshold = memory_threshold or 0.75

        if not isinstance(memory_threshold, (int, float)):
            raise ValueError(f"Memory threshold must be a number, received {type(memory_threshold)}")
        
        if memory_threshold <= 0 or memory_threshold > 1:
            raise ValueError(f"Memory threshold must be between 0 and 1, received {memory_threshold}")

        self.memory_threshold = memory_threshold

    def _calculate_batch_size(self, element_size, per_row):
        '''
        Rows per batch, budgeted against free memory.

        `per_row` is how many tensor elements one row costs across every
        buffer alive at once -- not just the output width. Two ways the old
        `3 * dim` got this wrong: it ignored the copied batch entirely (which
        is p wide, so charging only the k-wide output under-counts by p/k,
        worst exactly when the mask is doing its job), and the constant 3 was
        a guess at the number of live temporaries rather than a count of them.
        '''
        if self.device.type == "cpu":
            free = psutil.virtual_memory().available
        else:
            free, _ = torch.cuda.mem_get_info()
        max_bytes = free * self.memory_threshold
        return max(1, int(max_bytes // (max(1, per_row) * element_size)))

    def _incremental_gram_matrix(self, X, y, quadratic=False):
        '''
        Sufficient statistics of (X, y), streamed in row batches.

        The linear family needs moments up to 2nd order. The quadratic family
        adds the design z = [1, x_i, x_j, x_i^2, x_j^2, x_i x_j], whose normal
        equations reach 4th-order cross moments -- every one of which is still
        a GEMM over the SAME resident batch, so the extra families cost
        arithmetic but not a second host->device transfer.
        '''
        n, p = X.shape

        def _z(*shape):
            return torch.zeros(shape, dtype=torch.float, device=self.device)

        s = {'G': _z(p, p), 'g': _z(p), 'sx': _z(p), 'sy': _z(1), 'syy': _z(1)}
        if quadratic:
            # S3 = E x^3; E x^2 is diag(G) and E x^4 is diag(P22), so neither
            # needs its own accumulator.
            s.update({
                'S3': _z(p),        # E x_i^3
                'P12': _z(p, p),    # E x_i x_j^2   (transpose gives E x_i^2 x_j)
                'P22': _z(p, p),    # E x_i^2 x_j^2 (diagonal gives E x_i^4)
                'P31': _z(p, p),    # E x_i^3 x_j   (transpose gives E x_i x_j^3)
                'Gy': _z(p, p),     # E y x_i x_j
                'g2': _z(p),        # E x_i^2 y
            })

        start = 0
        element_size = X.element_size()
        while start < n:
            # FIXME if no gpu -> no need to move to device, its already on ram. Use a view to the slice or something.
            # Xb (p) + yb (1), plus the X^2 and X^3 slabs the quadratic
            # moments materialize off the same batch.
            per_row = (3 * p + 1) if quadratic else (p + 1)
            batch_size = self._calculate_batch_size(element_size=element_size, per_row=per_row)
            Xb = X[start:start + batch_size].to(self.device, non_blocking=True)
            yb = y[start:start + batch_size].to(self.device, non_blocking=True)

            s['G'] += Xb.T @ Xb
            s['g'] += Xb.T @ yb
            s['sx'] += Xb.sum(0)
            s['sy'] += yb.sum()
            s['syy'] += (yb * yb).sum()

            if quadratic:
                X2 = Xb * Xb
                X3 = X2 * Xb
                s['S3'] += X3.sum(0)
                s['P12'] += Xb.T @ X2
                s['P22'] += X2.T @ X2
                s['P31'] += X3.T @ Xb
                s['Gy'] += (Xb * yb[:, None]).T @ Xb
                s['g2'] += X2.T @ yb
                del X2, X3

            torch.cuda.empty_cache()

            start += batch_size

        return s

    def _build_pair_systems(self, i, j, n, s):
        '''
        Normal-equation blocks A, b for each pair z = [1, x_i, x_j]. Shared by
        fit() (to solve beta) and the closed-form MSE (to score it) -- both
        only need this and syy, never the (n, C) prediction matrix.
        '''
        G, g, sx, sy = s['G'], s['g'], s['sx'], s['sy']
        C = len(i)
        A = torch.zeros((C, 3, 3), dtype=torch.float, device=self.device)
        A[:, 0, 0] = n
        A[:, 0, 1] = sx[i]
        A[:, 0, 2] = sx[j]

        A[:, 1, 0] = sx[i]
        A[:, 1, 1] = G[i, i]
        A[:, 1, 2] = G[i, j]

        A[:, 2, 0] = sx[j]
        A[:, 2, 1] = G[j, i]
        A[:, 2, 2] = G[j, j]

        b = torch.zeros((C, 3), dtype=torch.float, device=self.device)
        b[:, 0] = sy
        b[:, 1] = g[i]
        b[:, 2] = g[j]
        return A, b

    def _build_pair_systems_quadratic(self, i, j, n, s):
        '''
        Normal-equation blocks for z = [1, x_i, x_j, x_i^2, x_j^2, x_i x_j],
        i.e. the full quadratic surface over the pair:

            y = b0 + b1 x_i + b2 x_j + b3 x_i^2 + b4 x_j^2 + b5 x_i x_j

        A is symmetric, so only the upper triangle is written and the lower
        half is mirrored. Every entry is a lookup into statistics already
        accumulated -- the pair loop never touches the data.
        '''
        G, g, sx, sy = s['G'], s['g'], s['sx'], s['sy']
        S3, P12, P22, P31, Gy, g2 = (
            s['S3'], s['P12'], s['P22'], s['P31'], s['Gy'], s['g2']
        )
        S2 = torch.diagonal(G)
        S4 = torch.diagonal(P22)

        C = len(i)
        A = torch.zeros((C, 6, 6), dtype=torch.float, device=self.device)

        A[:, 0, 0] = n
        A[:, 0, 1] = sx[i]
        A[:, 0, 2] = sx[j]
        A[:, 0, 3] = S2[i]
        A[:, 0, 4] = S2[j]
        A[:, 0, 5] = G[i, j]

        A[:, 1, 1] = S2[i]
        A[:, 1, 2] = G[i, j]
        A[:, 1, 3] = S3[i]
        A[:, 1, 4] = P12[i, j]
        A[:, 1, 5] = P12[j, i]

        A[:, 2, 2] = S2[j]
        A[:, 2, 3] = P12[j, i]
        A[:, 2, 4] = S3[j]
        A[:, 2, 5] = P12[i, j]

        A[:, 3, 3] = S4[i]
        A[:, 3, 4] = P22[i, j]
        A[:, 3, 5] = P31[i, j]

        A[:, 4, 4] = S4[j]
        A[:, 4, 5] = P31[j, i]

        A[:, 5, 5] = P22[i, j]

        upper = torch.triu(torch.ones(6, 6, dtype=torch.bool, device=self.device), 1)
        A = A + (A * upper).transpose(1, 2)

        b = torch.zeros((C, 6), dtype=torch.float, device=self.device)
        b[:, 0] = sy
        b[:, 1] = g[i]
        b[:, 2] = g[j]
        b[:, 3] = g2[i]
        b[:, 4] = g2[j]
        b[:, 5] = Gy[i, j]
        return A, b

    def _pairs(self, p):
        pairs = torch.tensor(list(combinations(range(p), 2)), device=self.device)
        return pairs[:, 0], pairs[:, 1]

    def _mse_from_stats(self, s, fit, n):
        '''
        Per-pair MSE straight from sufficient statistics, without ever
        materializing the (n, C) prediction matrix predict() would need:

            SSE = sum(y^2) - 2 * beta^T b + beta^T A beta

        A and b are the same normal-equation blocks used to solve for beta;
        syy = sum(y^2) is the only extra statistic. The subtraction is done
        in float64 because syy and beta^T A beta are both O(n) while their
        difference is O(n * mse), so float32 loses precision on large n.

        Only valid for a family scored in the space it was fitted in: the
        power family's reported error is exp() of the fit, which is not a
        quadratic form in the log-space statistics.

        Degree-agnostic: the identity holds for the 6-term quadratic design
        exactly as it does for the 3-term linear one, since both are ordinary
        least squares over some design z -- only the width of A and b changes.
        '''
        if fit.quadratic:
            A, b = self._build_pair_systems_quadratic(fit.i, fit.j, n, s)
        else:
            A, b = self._build_pair_systems(fit.i, fit.j, n, s)

        A64 = A.to(torch.float64)
        b64 = b.to(torch.float64)
        betas = fit.betas.to(torch.float64)
        syy64 = s['syy'].to(torch.float64)

        quad = (betas * torch.einsum("cij,cj->ci", A64, betas)).sum(dim=1)
        cross = (betas * b64).sum(dim=1)
        sse = syy64 - 2.0 * cross + quad

        return (sse / n).clamp_min(0.0).float()

    def _solve(self, s, n, i, j, quadratic):
        '''
        Fit every pair from statistics that are already accumulated.

        Touches no data -- which is the whole point of the sufficient-statistic
        form, and what lets the linear and quadratic families come out of a
        single traversal: the 3x3 system is a strict sub-block of the
        statistics the 6x6 one needs.

        coef_ is always stored 5 wide, ordered
        [x_i, x_j, x_i^2, x_j^2, x_i x_j], with the last three left at zero
        for a linear fit, so one prediction formula serves both degrees.
        '''
        if quadratic:
            A, b = self._build_pair_systems_quadratic(i, j, n, s)
        else:
            A, b = self._build_pair_systems(i, j, n, s)

        width = A.shape[-1]
        try:
            # gelsd (SVD-based) handles rank-deficient batches directly; the
            # CPU default 'gelsy' hits a LAPACK argument bug on some torch
            # builds for exactly the singular pairs this is meant to catch.
            betas, *_ = torch.linalg.lstsq(A, b, driver='gelsd')
        except Exception:
            print('WARNING: Singular matrix, adding small perturbation')
            I = torch.eye(width, device=A.device).unsqueeze(0).expand(A.shape[0], width, width)
            eps = 1e-6 * A.abs().mean(dim=(1,2), keepdim=True)
            betas, *_ = torch.linalg.lstsq(A + eps * I, b, driver='gelsd')

        C = len(i)
        coef = torch.zeros((C, 5), dtype=torch.float, device=betas.device)
        coef[:, :width - 1] = betas[:, 1:].float()

        return PairwiseFit(
            coef_=coef,
            intercept_=betas[:, 0].float(),
            # Kept at the fitted width for the closed-form MSE, which
            # contracts beta against an A of the same width.
            betas=betas.float(),
            i=i,
            j=j,
            C=C,
            quadratic=quadratic,
        )

    @ensure_y
    @ensure_x
    def fit_families(self, X, y, degrees=(False,)):
        '''
        Fit one family per entry of `degrees` (False = plane, True = quadratic
        surface) from a SINGLE traversal of the data.

        The quadratic statistics are a superset of the linear ones, so asking
        for both costs one pass plus a few extra GEMMs off each resident
        batch -- not a second trip over the data. That distinction is the
        whole point: this pass is bound by host->device transfer, not by
        arithmetic, so extra GEMMs are close to free while extra passes are
        not.
        '''
        n, p = X.shape
        i, j = self._pairs(p)
        s = self._incremental_gram_matrix(X, y, quadratic=any(degrees))
        return [self._solve(s, n, i, j, q) for q in degrees]

    @ensure_y
    @ensure_x
    def score_families(self, X, y, fits):
        '''
        Closed-form MSE for several fits over one traversal of (X, y). Same
        sharing argument as fit_families -- the statistics do not depend on
        which family reads them.
        '''
        n = X.shape[0]
        s = self._incremental_gram_matrix(
            X, y, quadratic=any(f.quadratic for f in fits)
        )
        return [self._mse_from_stats(s, f, n) for f in fits]

    def _emit_weights(self, idx_i, idx_j, c_i, c_j, p):
        '''Dense (p, k) map sending column i to c_i and column j to c_j.'''
        k = idx_i.shape[0]
        W = torch.zeros((p, k), dtype=torch.float, device=self.device)
        cols = torch.arange(k, device=self.device)
        W[idx_i, cols] = c_i
        W[idx_j, cols] = c_j
        return W

    def _prepare_specs(self, specs, p):
        '''
        Resolve (fit, mask) pairs into per-family emit weights, once, outside
        any row loop.

        Each output column reads exactly two inputs, so the emit is a sparse
        linear map and collapses into a GEMM against a dense (p, k) weight
        matrix. The gather form this replaced built xi, xj and a temporary per
        product and per sum -- six k-wide allocations live at once, which is
        what made the emit the peak-memory step. W costs p*k once.
        '''
        prepared, widths = [], []
        for fit, mask in specs:
            idx_i, idx_j = fit.i, fit.j
            intercept, coef = fit.intercept_, fit.coef_
            if mask is not None:
                mask = mask.to(idx_i.device)
                idx_i, idx_j = idx_i[mask], idx_j[mask]
                intercept, coef = intercept[mask], coef[mask]

            widths.append(idx_i.shape[0])
            prepared.append((
                fit,
                idx_i,
                idx_j,
                intercept,
                coef,
                self._emit_weights(idx_i, idx_j, coef[:, 0], coef[:, 1], p),
                self._emit_weights(idx_i, idx_j, coef[:, 2], coef[:, 3], p)
                if fit.quadratic else None,
            ))
        return prepared, widths

    def _batch_rows(self, prepared, widths, p, element_size):
        '''Rows per batch, charging every buffer the emit holds at once.'''
        quad_k = sum(w for (f, *_), w in zip(prepared, widths) if f.quadratic)
        per_row = p + sum(widths) + ((p + 3 * quad_k) if quad_k else 0)
        return self._calculate_batch_size(element_size=element_size, per_row=per_row), bool(quad_k)

    def _emit_batch(self, entry, Xb, Xb2):
        '''One family's columns for one row batch.

        Only the quadratic cross term x_i x_j still gathers: it is a product
        of two inputs, so no matrix multiply of the design produces it.
        '''
        fit, idx_i, idx_j, intercept, coef, W_lin, W_sq = entry
        pred = torch.addmm(intercept[None, :], Xb, W_lin)
        if fit.quadratic:
            pred = pred + Xb2 @ W_sq + Xb[:, idx_i] * Xb[:, idx_j] * coef[:, 4]
        return pred

    @ensure_x
    def predict_families(self, X, specs):
        '''
        `specs` is a list of (fit, mask). Every family's columns are produced
        from the SAME row batch, so k families cost one traversal rather than
        k. `mask` selects which of that fit's pairs to emit, in that order, so
        only surviving columns are ever computed.
        '''
        n, p = X.shape
        prepared, widths = self._prepare_specs(specs, p)
        outs = [torch.empty((n, k), dtype=X.dtype) for k in widths]

        element_size = X.element_size()
        start = 0
        while start < n:
            batch_size, want_sq = self._batch_rows(prepared, widths, p, element_size)
            Xb = X[start:start + batch_size].to(self.device)
            Xb2 = (Xb * Xb) if want_sq else None

            for entry, out in zip(prepared, outs):
                out[start:start + batch_size] = self._emit_batch(entry, Xb, Xb2).cpu()

            start += batch_size
            del Xb, Xb2
            torch.cuda.empty_cache()

        return outs

    @ensure_y
    @ensure_x
    def score_exp_families(self, X, y, fits):
        '''
        y-space MSE for log-space fits: mean((exp(pred) - y)^2).

        This one genuinely cannot use sufficient statistics. The fitted
        exponents are continuous free parameters, so scoring would need
        sum(y * x_i^b1 * x_j^b2) for arbitrary reals b1, b2 -- the whole joint
        distribution, not finitely many moments. So it costs a traversal.

        What it does NOT cost is memory: the squared-error reduction is folded
        into the row loop, so only one (batch, C) slab exists at a time rather
        than the (n, C) matrix a predict-then-reduce would build. That matrix
        was ~20 GB at n=1e6, p=100.

        Accumulated in float64 because the clamp below still permits enormous
        residuals, and their squares overflow float32.
        '''
        n, p = X.shape
        prepared, widths = self._prepare_specs([(f, None) for f in fits], p)
        sse = [
            torch.zeros(w, dtype=torch.float64, device=self.device) for w in widths
        ]

        element_size = X.element_size()
        start = 0
        while start < n:
            batch_size, want_sq = self._batch_rows(prepared, widths, p, element_size)
            Xb = X[start:start + batch_size].to(self.device)
            yb = y[start:start + batch_size].to(self.device)
            Xb2 = (Xb * Xb) if want_sq else None

            for entry, acc in zip(prepared, sse):
                # An extrapolating pair can push the log-space prediction past
                # 89, where exp() is already inf and every later reduction is
                # NaN. Clamped, such a pair simply scores appallingly and is
                # ranked last, which is the honest outcome.
                pred = self._emit_batch(entry, Xb, Xb2).clamp(max=_LOG_PRED_CLAMP).exp()
                acc += ((pred - yb[:, None]) ** 2).sum(dim=0, dtype=torch.float64)

            start += batch_size
            del Xb, yb, Xb2
            torch.cuda.empty_cache()

        return [(a / n).float() for a in sse]

    @ensure_y
    @ensure_x
    def fit(self, X, y, quadratic=False):
        '''Single-family convenience wrapper around fit_families.'''
        fit = self.fit_families(X, y, degrees=(quadratic,))[0]
        self._fit_obj = fit
        self.coef_, self.intercept_ = fit.coef_, fit.intercept_
        self.betas, self.quadratic = fit.betas, fit.quadratic
        self.i, self.j, self.C = fit.i, fit.j, fit.C
        return self

    @ensure_x
    def predict(self, X, mask=None):
        '''Single-family convenience wrapper around predict_families.'''
        return self.predict_families(X, [(self._fit_obj, mask)])[0]

    @ensure_y
    @ensure_x
    def evaluate(self, X, y, metrics=None, return_preds=False, fit=None):
        '''
        Score `fit` against (X, y) IN THE SPACE IT WAS FITTED IN.

        There used to be a `pow_cross` flag here that exponentiated the
        prediction first. That was wrong: the caller passes the power
        family's target as ln(y), so exp()ing the prediction compared a
        y-space prediction against a log-space target. An exactly recovered
        power law scored 352.0 instead of 0 under it, and ranked last of its
        candidates -- the selection was close to anti-correlated with quality.
        The power family is now scored in log space, which is both coherent
        and what its coefficients were actually fitted to minimize.
        '''
        if metrics is None:
            metrics = self.metrics

        fit = self._fit_obj if fit is None else fit

        # Closed-form MSE from sufficient statistics, no (n, C) prediction
        # matrix -- available to every family now that each is scored in its
        # own space. See _mse_from_stats.
        if metrics == ["mse"] and not return_preds:
            return {"mse": self.score_families(X, y, [fit])[0]}

        res = {}
        y_pred = self.predict_families(X, [(fit, None)])[0]

        for metric in metrics:
            if metric == "rmse":
                scores = torch.sqrt(((y_pred - y[:, None])**2).mean(dim=0))
            elif metric == "mse":
                scores = ((y_pred - y[:, None])**2).mean(dim=0)
            elif metric == "mae":
                scores = (y_pred - y[:, None]).abs().mean(dim=0)
            elif metric == "r2":
                y_mean = y.mean(dim=0)
                ss_tot = ((y - y_mean[None, :])**2).sum(dim=0)
                ss_res = ((y_pred - y[:, None])**2).sum(dim=0)
                scores = 1 - ss_res / ss_tot
            elif metric == "mape":
                scores = ((y_pred - y[:, None]).abs() / y[:, None]).mean(dim=0)
            elif metric == "accuracy":
                scores = (y_pred.round() == y[:, None]).mean(dim=0)
            elif metric == "precision":
                scores = (y_pred.round() == y[:, None]).sum(dim=0) / (y_pred.round() == y[:, None]).sum(dim=0)
            elif metric == "recall":
                scores = (y_pred.round() == y[:, None]).sum(dim=0) / (y[:, None] == y[:, None]).sum(dim=0)
            elif metric == "f1":
                precision = (y_pred.round() == y[:, None]).sum(dim=0) / (y_pred.round() == y[:, None]).sum(dim=0)
                recall = (y_pred.round() == y[:, None]).sum(dim=0) / (y[:, None] == y[:, None]).sum(dim=0)
                scores = 2 * (precision * recall) / (precision + recall)
            else:
                raise ValueError(f"Invalid metric: {metric}")

            res[metric] = scores
            
        if return_preds:
            return res, y_pred

        return res


