from src.data import DataManager
from src.ols import PairwiseLinearRegression, ensure_x, ensure_y
from src.graph import ModelGraph
from src.plot import MSSPPlot
import torch
import time

class MSSP(MSSPPlot):
    def __init__(
        self, 
        n_best=100, 
        epochs=10, 
        loss_fn="mse", 
        early_stopping=True, 
        patience=5, 
        random_seed=None,
        allow_diversity=True,
        diversity_ratio=0.75,
        dropna=True,
        pow_cross=True,
        quad_cross=True,
        cv=None
    ):
        if not isinstance(n_best, int) or n_best <= 0:
            raise ValueError(f"N best must be a positive integer, received {n_best} of type {type(n_best)}")
        self.n_best = n_best
        
        if cv:
            if not isinstance(cv, int):
                raise Exception("CV should either be None or an int")

        if random_seed is not None:
            torch.manual_seed(random_seed)
            torch.cuda.manual_seed(random_seed)

        self.loss_fn = loss_fn
        self.epochs = epochs
        self.early_stopping = early_stopping
        self.patience = patience
        self.diversity_ratio = diversity_ratio
        self.dropna = dropna
        self.pow_cross = pow_cross
        self.quad_cross = quad_cross
        self.built = False
        self.cv = cv

    def _init_objects(self):
        self.data_manager = DataManager()
        self.ols = PairwiseLinearRegression(metrics=self.loss_fn)
        self.history = []
        self.built = False
        self.model = []


    def register(self, data):
        self.history.append(data)


    def _normalize(self, X, X_valid=None):
        if X_valid is None:
            return (X - X.min(dim=0)[0]) / (X.max(dim=0)[0] - X.min(dim=0)[0] + 1e-6) + 1e-6, None
        max = torch.max(X.max(dim=0)[0], X_valid.max(dim=0)[0])
        min = torch.min(X.min(dim=0)[0], X_valid.min(dim=0)[0])
        X = (X - min) / (max - min + 1e-6) + 1e-6
        X_valid = (X_valid - min) / (max - min + 1e-6) + 1e-6
        return X, X_valid


    def _on_epoch_end(self, fit, mask, ep, pow_cross, shift=None):
        if pow_cross:
            family = 'pow_cross_selection'
        elif fit.quadratic:
            family = 'quad_cross_selection'
        else:
            family = 'lin_cross_selection'

        msg = {
            'mask': mask.clone().cpu(),
            'epoch': ep,
            'coef': fit.coef_[mask, :].clone().cpu(),
            'intercept': fit.intercept_[mask].clone().cpu(),
            'i': fit.i[mask].clone().cpu(),
            'j': fit.j[mask].clone().cpu(),
            'type': family,
        }
        if shift is not None:
            msg['shift'] = shift.clone().cpu()

        self.register(msg)


    def _log_shift(self, X, X_valid=None):
        '''
        Per-column additive shift so log(X + shift) never sees a non-positive
        value. Zero wherever a column is already positive, so genuine
        positive features are fit unshifted -- shifting them would distort a
        real power law. Needed because X here isn't guaranteed positive: it's
        either raw Primitives output (sin, signed-slope linear fits, ...) or,
        from epoch 1 on, the previous epoch's linear-family predictions,
        which carry no sign guarantee either.
        '''
        if X_valid is not None:
            col_min = torch.min(X.min(dim=0)[0], X_valid.min(dim=0)[0])
            col_max = torch.max(X.max(dim=0)[0], X_valid.max(dim=0)[0])
        else:
            col_min = X.min(dim=0)[0]
            col_max = X.max(dim=0)[0]
        pad = ((col_max - col_min) * 1e-3).clamp_min(1e-6)
        return torch.where(col_min > 0, torch.zeros_like(col_min), pad - col_min)


    def _fit_group(self, X, y, X_valid, y_valid, ep, degrees, y_score=None, y_score_valid=None, pow_cross=False, is_cv_fold=False, masks=None):
        '''
        Fit, score and emit every family that shares one design.

        A "group" is a set of families reading the same columns -- the raw
        design carries lin and quad, the log design carries pow. Because the
        statistics do not depend on which family consumes them, the whole
        group costs one traversal to fit, one to score and one to emit, no
        matter how many families it holds. Adding the quadratic family to the
        raw group is therefore a few extra GEMMs, not a second pass over the
        data.

        Returns one (X, X_valid, scores) triple per entry of `degrees`.
        '''
        shift = None
        if pow_cross:
            shift = self._log_shift(X, X_valid)
            X = torch.log(X + shift)
            if X_valid is not None:
                X_valid = torch.log(X_valid + shift)
            # NOTE: y is already y_cross = log(y) for this family, on both the
            # cv and non-cv paths. Logging again here gave log(log(y)), which
            # is NaN wherever y < e and made every cv score non-finite.

        fits = self.ols.fit_families(X, y, degrees=degrees)

        score_X = X if X_valid is None else X_valid
        # Every family is scored against the ORIGINAL y, so all of them share
        # one yardstick and can compete directly. The power family is fitted
        # on ln(y) but judged, like the rest, on how well exp() of that fit
        # reproduces y.
        score_y = (y if y_score is None else y_score) if X_valid is None else (
            y_valid if y_score_valid is None else y_score_valid
        )

        if pow_cross:
            # Needs a traversal -- see score_exp_families -- but folds the
            # reduction into it, so no (n, C) matrix is ever built.
            scores = self.ols.score_exp_families(score_X, score_y, fits)
        elif self.loss_fn == 'mse':
            # Fitted and scored in the same space, so the closed form applies.
            scores = self.ols.score_families(score_X, score_y, fits)
        else:
            # The closed form only yields MSE; other metrics need predictions.
            scores = [
                self.ols.evaluate(score_X, score_y, fit=f)[self.loss_fn]
                for f in fits
            ]

        if masks is None:
            masks = [None] * len(fits)
        masks = [
            self._get_index_mask(sc) if m is None else m
            for m, sc in zip(masks, scores)
        ]

        '''
        Masks are integer masks, passed straight into predict so only the
        surviving columns are ever computed -- and every family in the group
        is emitted from the same row batch.
        '''
        specs = list(zip(fits, masks))
        Xs = self.ols.predict_families(X, specs)
        Xs_valid = (
            [None] * len(fits) if X_valid is None
            else self.ols.predict_families(X_valid, specs)
        )

        if pow_cross:
            Xs = [torch.exp(x) for x in Xs]
            if X_valid is not None:
                Xs_valid = [torch.exp(x) for x in Xs_valid]

        out = []
        for fit, mask, sc, xf, xv in zip(fits, masks, scores, Xs, Xs_valid):
            '''
            If is a cv fold, all the scores are required + no _on_epoch_end
            '''
            if not is_cv_fold:
                self._on_epoch_end(fit, mask, ep, pow_cross, shift)
                sc = sc[mask]
            out.append((xf, xv, sc))

        return out


    def _get_best_solutions(self, X, X_valid, scores, epoch):
        '''
        Pick the epoch's survivors from one pool.

        Every family is scored as y-space MSE against the original target, so
        all candidates are directly comparable and a single ranking is the
        honest one -- whichever family actually fits better takes the slots.

        Reserving a fixed share per family was tried and measured worse: it
        caps a dominant family at its quota and backfills with weaker
        candidates. On both quadratic and power-law test data, enabling the
        power family under fixed quotas scored worse than disabling it
        outright, which is the signature of dilution rather than of a family
        that does not help.
        '''
        mask = self._get_index_mask(scores.clone().cpu())
        self.register({
            'mask': mask,
            'epoch': epoch,
            'type': 'best_selection',
        })
        if X_valid is not None:
            X_valid = X_valid[:, mask]
        return X[:, mask], X_valid


    def _get_index_mask(self, scores, n_best=None):
        '''
        Get ranks of scores low to high and sort scores.

        `n_best` defaults to the full budget; callers selecting within one
        family pass that family's share instead.
        '''
        n_best = self.n_best if n_best is None else n_best
        indexes = torch.argsort(scores)
        scores = scores[indexes]

        '''
        Check whether there are bad scores (log can introduse).
        This is important as if not excluded, the random mask might choose them.
        '''
        bad_mask = ~torch.isfinite(scores)
        if bad_mask.any():
            i = bad_mask.nonzero()[0, 0]
            indexes = indexes[:i]

        '''
        Mask the n_best for next generation. Introduce some randomness.
        Mask is an integer mask indicating the index of the element (it's not boolean)
        '''
        mask = indexes[:int(n_best * (1 - self.diversity_ratio))]
        indexes = indexes[int(n_best * (1 - self.diversity_ratio)):]
        if indexes.shape[0] != 0:
            mask_rand = indexes[torch.randperm(len(indexes))[:int(n_best * self.diversity_ratio)]]
            mask = torch.cat([mask, mask_rand])
        return mask


    def _family_groups(self):
        '''
        Families that share a design, grouped so each group costs one
        traversal regardless of how many families it holds. Each entry is
        (degrees, pow_cross), where `degrees` lists the quadratic flag per
        family.

        'quad' fits the full quadratic surface over a pair. It strictly
        contains 'lin', which is kept anyway: composing quadratics doubles
        polynomial degree every epoch, so the linear family is what lets the
        search decline to escalate. Sharing the raw design's statistics is
        what makes carrying both genuinely cheap.

        Flattened, this order is how candidates are concatenated, and
        ModelGraph reconstructs a model by locating an index in that same
        concatenation -- so appending is safe, reordering is not.
        '''
        degrees = [False] + ([True] if self.quad_cross else [])
        groups = [(degrees, False)]
        if self.pow_cross:
            groups.append(([False], True))
        return groups


    def _families(self):
        '''Groups flattened to one entry per family, in concatenation order.'''
        return [
            {'pow_cross': pow_cross, 'quadratic': q}
            for degrees, pow_cross in self._family_groups()
            for q in degrees
        ]


    def compute_scores(self, X, X_valid, y, y_valid, y_cross, y_cross_valid, ep, is_cv_fold=False, mask=None):
        '''
        Fitting all pairwise and getting the n_best + a portion of random candidates for each family.
        '''
        fitted = []
        taken = 0
        for degrees, pow_cross in self._family_groups():
            target = y_cross if pow_cross else y
            target_valid = y_cross_valid if pow_cross else y_valid
            masks = None if mask is None else list(mask[taken:taken + len(degrees)])
            fitted.extend(self._fit_group(
                X, target,
                X_valid=X_valid, y_valid=target_valid, ep=ep,
                degrees=degrees,
                # The raw y, for scoring, regardless of what the family fits.
                y_score=y, y_score_valid=y_valid,
                pow_cross=pow_cross,
                is_cv_fold=is_cv_fold, masks=masks,
            ))
            taken += len(degrees)

        '''
        Getting n_best + a portion of random candidates from the overall population.
        '''
        # Where each family's block starts in the concatenation. Families can
        # end up with different widths -- _get_index_mask truncates at the
        # first non-finite score -- so the split points have to be recorded
        # rather than assumed uniform.
        self._score_widths = [s.shape[0] for _, _, s in fitted]

        scores = torch.cat([s for _, _, s in fitted])

        if is_cv_fold: #used inside cv
            return scores

        X = torch.cat([x for x, _, _ in fitted], dim=1)
        X_valid = (
            None if X_valid is None
            else torch.cat([xv for _, xv, _ in fitted], dim=1)
        )

        return scores, X, X_valid
    
    
    def _cv_folds(self, len_x):
        indexes = torch.randperm(len_x)
        folds = torch.linspace(0, len_x, steps=self.cv + 1, dtype=int)
        for i, start in enumerate(folds[:-1], 1):
            i_te = indexes[start: folds[i]]
            mask = torch.ones(len_x, dtype=torch.bool)
            mask[i_te] = False
            i_tr = torch.nonzero(mask).flatten()
            yield i_tr, i_te


    def _get_cv_scores(self, X, y, y_cross, ep):
        scores = []
        for i_tr, i_va in self._cv_folds(X.shape[0]):
            # y_cross is None whenever pow_cross is off; only the power family
            # reads it, so it stays None rather than being indexed.
            yc_tr = None if y_cross is None else y_cross[i_tr]
            yc_va = None if y_cross is None else y_cross[i_va]
            score = self.compute_scores(X[i_tr], X[i_va], y[i_tr], y[i_va], yc_tr, yc_va, ep, is_cv_fold=True)
            scores.append(score)
        return torch.stack(scores, dim=0).mean(dim=0)


    def _get_cv_masks(self, scores):
        '''
        compute_scores concatenates one equal-length score block per family,
        so the CV scores split evenly back into those blocks. Each family is
        ranked against itself -- selecting across the concatenation would let
        one family's scale crowd the others out.
        '''
        n_families = len(self._families())
        blocks = scores.chunk(n_families)

        masks = [self._get_index_mask(s.clone().cpu()) for s in blocks]
        selected = torch.cat([s[m] for s, m in zip(blocks, masks)])
        return masks, selected


    @ensure_y
    @ensure_x
    def fit(self, X, y, X_valid=None, y_valid=None):
        '''
        Init inside fit so a subsequent call to the method resets the state and history is correct.
        '''
        self._init_objects()

        X, params = self.data_manager.fit(X, y)
        
        self.register({
            'type': 'primitives',
            'epoch': -1,
            'params': params
        })

        X_valid, y_valid = self._validate_X_y_valid(X_valid, y_valid)
        
        y_cross, y_cross_valid = None, None
        if self.pow_cross:
            if y.min() <= 0:
                # TODO normalize y in data manager aswell, when predicting apply inverse transform to return in original dimension
                raise Exception("Negative values in the target, handle appropriate for pow cross method.")
            y_cross = torch.log(y)
            y_cross_valid = torch.log(y_valid) if y_valid is not None else y_cross


        best_loss, patience_counter = float('inf'), 0
        for ep in range(self.epochs):
            st = time.time()

            if self.cv:
                scores = self._get_cv_scores(X, y, y_cross, ep)
                masks, scores = self._get_cv_masks(scores)
                _, X, X_valid = self.compute_scores(X, X_valid, y, y_valid, y_cross, y_cross_valid, ep, mask=masks)
            else:
                scores, X, X_valid = self.compute_scores(X, X_valid, y, y_valid, y_cross, y_cross_valid, ep)

            X, X_valid = self._get_best_solutions(X, X_valid, scores, ep)


            '''
            Early stopping logic.
            '''
            scores = scores[~torch.isnan(scores)] # or normalize?
            loss_epoch = scores.min()

            # print(f'loss ({self.loss_fn}): {loss_epoch.item():.4f}', "epoch:", ep, f", time: {time.time() - st:.2f}s")
            print(f'loss ({self.loss_fn}): {loss_epoch.item()}', "epoch:", ep, f", time: {time.time() - st:.2f}s")

            if not self.early_stopping:
                best_loss = min(best_loss, loss_epoch)
                continue

            if loss_epoch < best_loss:
                best_loss = loss_epoch
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        print(f"Best loss: {best_loss} after training for {ep} epochs")


    def _validate_X_y_valid(self, X_valid, y_valid):
        if X_valid is None and y_valid is None:
            return None, None
        
        if self.cv:
            raise Exception("When validation data is provided, cv should be set to False")

        if not all(val is not None for val in [X_valid, y_valid]):
            raise ValueError("X_valid and y_valid must be provided together")
        
        if not isinstance(X_valid, torch.Tensor):
            X_valid = torch.as_tensor(X_valid, dtype=torch.float)

        if not isinstance(y_valid, torch.Tensor):
            y_valid = torch.as_tensor(y_valid, dtype=torch.float)

        if X_valid.ndim != 2:
            raise ValueError(f"X_valid must be a 2D tensor, received {X_valid.ndim}D")

        X_valid = self.data_manager.transform(X_valid)

        return X_valid, y_valid


    @ensure_x
    def predict(self, X, top_k=1, clip=None):
        self._build_model(top_k)
        if clip is None:
            clip = self.pow_cross
        X = self.data_manager.transform(X, apply_primitives=False, clip=clip)

        preds = []
        for m in self.model[:top_k]:
            p = m.predict(X)
            preds.append(p.reshape(-1))

        return torch.stack(preds, dim=0).mean(dim=0)


    @ensure_x
    def evaluate(self, X, y, top_k=1, clip=None):
        y_pred = self.predict(X, top_k=top_k, clip=clip)
        mse = ((y_pred - y)**2)
        return mse.mean(), mse.std() / mse.mean()


    def _build_model(self, top_k):
        '''
        Validations
        '''
        if not isinstance(top_k, int):
            raise TypeError(f"top_k should be int, got {type(top_k)}")

        if top_k < 0 or top_k > self.n_best:
            raise ValueError(f"top_k should be an int between 1 and n_best ({self.n_best})")

        '''
        Required number already built, no need to rebuild models.
        '''
        if (lm := len(self.model)) == top_k:
            return
        
        '''
        If there are already multiple models built, only build required to get up to top_k, no need to rebuild models.
        '''
        self.model.extend([ModelGraph(self.history, i) for i in range(lm, top_k)])