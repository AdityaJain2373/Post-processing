from sklearn.isotonic import IsotonicRegression
import numpy as np
import warnings
import cvxpy as cp

class PrivateHDEFairPostProcessor:
    def fit(self,
            scores,
            groups,
            alpha=0.0,
            bound=None,
            n_bins=10,
            eps=np.inf,
            rng=None,
            solver=None,
            hist_smoothing=1e-8):
        """
        Robust fit for PrivateHDEFairPostProcessor.
        - scores: 1D array-like (train targets)
        - groups: 1D array-like integer group labels (0..G-1)
        - alpha: KS budget (>=0)
        - bound: (min, max) for scores
        - n_bins: number of histogram bins
        - solver: optional cvxpy solver string
        - hist_smoothing: tiny pseudo-count to stabilize empty bins
        """
        if rng is None:
            rng = np.random.default_rng()
        self.rng_ = rng

        self.alpha_ = float(alpha)
        groups = np.asarray(groups, dtype=int)
        scores = np.asarray(scores, dtype=float)

        self.n_groups_ = int(1 + np.max(groups))
        if bound is None:
            warnings.warn("Bound is not set, using min and max of scores.")
            bound = (float(np.min(scores)), float(np.max(scores)))
        self.bound_ = tuple(bound)

        n = len(scores)
        self.n_bins_ = int(n_bins)
        # guard against degenerate bound
        if self.bound_[1] <= self.bound_[0]:
            raise ValueError("Invalid bound: upper bound must be > lower bound.")
        self.bin_width_ = (self.bound_[1] - self.bound_[0]) / float(self.n_bins_)

        # Score -> bin index (clipped)
        def score_to_bin(s):
            b = np.floor((np.asarray(s) - self.bound_[0]) / self.bin_width_).astype(int)
            return np.clip(b, 0, self.n_bins_ - 1)
        self.score_to_bin_ = score_to_bin

        # Compute raw counts per group x bin
        bins = score_to_bin(scores)
        counts = np.zeros((self.n_groups_, self.n_bins_), dtype=float)
        for a in range(self.n_groups_):
            mask = (groups == a)
            if np.any(mask):
                counts[a, :] = np.bincount(bins[mask], minlength=self.n_bins_)

        # group totals (raw counts)
        group_totals = counts.sum(axis=1)  # raw counts per group
        # group weights (fraction of samples in each group), clipped to avoid zero division
        self.w_ = np.clip(group_totals / max(1, n), 1e-12, None)

        # Convert counts -> per-group histogram (probability over bins).
        # Add tiny smoothing to avoid zeros which destabilize LP/normalization.
        counts_smoothed = counts + hist_smoothing
        hist_by_group = counts_smoothed / counts_smoothed.sum(axis=1, keepdims=True)

        # Convert per-group histogram to CDF and project to non-decreasing [0,1] using isotonic reg.
        cdf_by_group = np.cumsum(hist_by_group, axis=1)
        ir = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)

        for a in range(self.n_groups_):
            x = np.arange(self.n_bins_)
            y = cdf_by_group[a]
            # monotone projection
            y_iso = ir.fit_transform(x, y)
            y_iso = np.clip(y_iso, 0.0, 1.0)
            y_iso[-1] = 1.0
            cdf_by_group[a] = y_iso

        # convert projected CDF back to histogram (bin mass)
        self.hist_by_group_ = np.diff(cdf_by_group, prepend=0, axis=1)
        # numerical safety: renormalize rows to sum 1
        self.hist_by_group_ = self.hist_by_group_ / self.hist_by_group_.sum(axis=1, keepdims=True)

        # Build LP and get back variable objects
        problem, var_dict = self.linprog_(self.hist_by_group_, alpha=self.alpha_, w=self.w_)

        # Solve
        if solver is None:
            _ret = problem.solve()
        else:
            _ret = problem.solve(solver=solver)

        # Check status
        if problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"LP solver failed or returned non-optimal status: {problem.status}")

        # Extract variable values
        gamma_vals = [g.value for g in var_dict["gamma_by_group"]]
        q_val = var_dict["q"].value
        barycenter_val = var_dict["barycenter"].value

        # Stack gamma -> shape (n_groups, n_bins, n_bins)
        self.gamma_by_group_ = np.stack(gamma_vals, axis=0)

        # Normalize each row to form conditional distributions; fallback identity for zero rows
        g_norm = np.zeros_like(self.gamma_by_group_, dtype=float)
        for a in range(self.n_groups_):
            for i in range(self.n_bins_):
                row = self.gamma_by_group_[a, i, :].astype(float)
                s = np.nansum(row)
                if s <= 0 or np.isnan(s):
                    # fallback to identity mapping
                    r = np.zeros_like(row)
                    r[i] = 1.0
                    g_norm[a, i, :] = r
                else:
                    g_norm[a, i, :] = row / s
        self.g_ = g_norm

        # store outputs
        self.q_by_group_ = q_val
        self.barycenter_ = barycenter_val

        return self

        # --- replace your linprog_ with this ---
    def linprog_(self, hist_by_group, alpha, w):
        alpha = cp.Parameter(value=alpha, name="alpha")
        n_bins = self.n_bins_ or hist_by_group.shape[1]
        n_groups = self.n_groups_ or hist_by_group.shape[0]

        # Variables
        gamma_by_group = [
            cp.Variable((n_bins, n_bins), name=f"gamma_{a}", nonneg=True)
            for a in range(n_groups)
        ]
        barycenter = cp.Variable(n_bins, name="barycenter", nonneg=True)
        q = cp.Variable((n_groups, n_bins), name="q", nonneg=True)
        slack = cp.Variable((n_groups, n_bins), name="slack", nonneg=True)

        # Transportation costs (index-squared)
        costs = (np.arange(n_bins, dtype=float)[:, None] - np.arange(n_bins, dtype=float))**2
        cost = cp.sum([cp.sum(cp.multiply(gamma_by_group[a], costs)) * w[a]
                    for a in range(n_groups)])

        constraints = []

        # row sums equal p_{a,s}
        for a in range(n_groups):
            constraints.append(cp.sum(gamma_by_group[a], axis=1) == hist_by_group[a])

        # column sums equal q[a]
        for a in range(n_groups):
            constraints.append(cp.sum(gamma_by_group[a], axis=0) == q[a])

        # KS-like constraints on cumulative sums: |cumsum(q[a] - barycenter)| <= slack[a]
        for a in range(n_groups):
            constraints.append(cp.abs(cp.cumsum(q[a] - barycenter)) <= slack[a])

        # slack upper bound
        constraints.append(slack <= alpha / 2.0)

        # *** IMPORTANT: enforce distributions ***
        constraints.append(cp.sum(barycenter) == 1.0)         # barycenter is a distribution
        for a in range(n_groups):
            constraints.append(cp.sum(q[a]) == 1.0)          # each q[a] is a distribution

        problem = cp.Problem(cp.Minimize(cost), constraints)

        # return both problem and variables so fit() can read values after solve
        var_dict = {
            "gamma_by_group": gamma_by_group,
            "barycenter": barycenter,
            "q": q,
            "slack": slack
        }
        return problem, var_dict


    def predict(self, scores, groups):
        """
        Apply optimal transports to scores -> returns new continuous scores (bin centers).
        """
        bins = self.score_to_bin_(scores)
        groups = np.asarray(groups, dtype=int)
        new_bins = np.empty_like(bins)

        for a in np.unique(groups):
            mask_a = (groups == a)
            bins_a = bins[mask_a]
            if bins_a.size == 0:
                continue
            # for each observed original bin in this group
            for i in np.unique(bins_a):
                mask = (bins == i) & (groups == a)
                p = self.g_[a, i, :].astype(float)
                # ensure valid distribution (sums to 1)
                psum = p.sum()
                if psum <= 0 or np.any(np.isnan(p)):
                    p = np.zeros_like(p)
                    p[i] = 1.0
                else:
                    p = p / p.sum()
                # choose new bin (multinomial sampling)
                new_bins[mask] = self.rng_.choice(self.n_bins_, size=np.sum(mask), p=p)

        # convert bin indices back to continuous score (midpoint)
        return new_bins * self.bin_width_ + self.bound_[0] + self.bin_width_ / 2.0
