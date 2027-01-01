"""DU-FLP (v2c locked release) | Spectral-Aligned Dual-Channel Feature-Localized Plasticity.

Float64, one independent trajectory per model instance, strict prequential test-then-train.
Core allocation hyperparameters (3): tau_z = 1.8, decay = 0.95, kappa = 6.0.
Shared base-learner settings: K = 16, alpha0 = 0.40, cond_beta = 0.5, power_iters = 4,
gamma = 1e-4, steps = 3, clip = 6.0.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


VALID_MODES = (
    "local",        # Proposed (DU-FLP Local): dual gate + Max-Decay memory + utility + Owner-Max
    "global",       # Control (DU-FLP Global): state-dependent mean candidate column rate
    "fixed",        # Control (DU-FLP-Fixed, Mid): uniform multiplier 0.5*(1+kappa)*eta_{0,t}
    "owner_mean",   # Ablation (Owner-Mean): mean inheritance on pairwise interactions
    "replay",       # Counterfactual (Replay): exact batch-wise mean column rate of 'local'
    "permute",      # Counterfactual (Permute): random feature permutation of 'local' rates + Owner-Max
    "fixed_base",   # Control (DU-FLP-Fixed Base): uniform background rate eta_{0,t}
    "fixed_upper",  # Control (DU-FLP-Fixed Upper): uniform upper rate kappa*eta_{0,t}
    "w1_only",      # Ablation (W1-Gate): marginal W1 gate only; utility U still uses z_cond
    "no_w1",        # Ablation (w/o W1): conditional residual gate only (z = z_cond), keeps memory & U
    "no_utility",   # Ablation (w/o Utility): U == 1 (pi = a)
    "no_memory",    # Ablation (Utility-Only): removes gate & memory (pi = U)
    "no_history",   # Ablation (w/o History Memory): removes Max-Decay persistence only (pi = e_gate * U)
)


@dataclass(frozen=True)
class Config:
    """Locked-in DU-FLP configuration (3 core allocation hyperparameters + shared fixed settings)."""
    # 3 core allocation hyperparameters
    tau_z: float = 1.8
    decay: float = 0.95
    kappa: float = 6.0
    # Calibration horizon & shared curvature-aligned base-learner settings
    K: int = 16
    alpha0: float = 0.40
    gamma: float = 1e-4
    steps: int = 3
    clip: float = 6.0
    cond_beta: float = 0.5
    power_iters: int = 4

    def __post_init__(self) -> None:
        if not all(np.isfinite(x) for x in vars(self).values()):
            raise ValueError("Non-finite setting in Config")
        if not (
            self.tau_z > 0.0
            and 0.0 < self.decay < 1.0
            and self.kappa > 1.0
            and isinstance(self.K, int) and self.K >= 2
            and self.alpha0 > 0.0
            and self.gamma >= 0.0
            and isinstance(self.steps, int) and self.steps >= 1
            and self.clip > 0.0
            and 0.0 <= self.cond_beta < 1.0
            and isinstance(self.power_iters, int) and self.power_iters >= 1
        ):
            raise ValueError(f"Invalid DU-FLP settings: {self}")


def empirical_w1(left_sorted: np.ndarray, right_sorted: np.ndarray) -> np.ndarray:
    """Exact 1D empirical first Wasserstein distance across columns (equal or unequal lengths)."""
    n, m = left_sorted.shape[0], right_sorted.shape[0]
    if n == m:
        return np.abs(left_sorted - right_sorted).mean(axis=0)
    cuts = np.union1d(
        np.arange(n + 1, dtype=np.int64) * m,
        np.arange(m + 1, dtype=np.int64) * n,
    )
    gaps = np.abs(left_sorted[cuts[:-1] // m] - right_sorted[cuts[:-1] // n])
    return (np.diff(cuts) @ gaps) / float(n * m)


class WelfordStandardizer:
    """Causal unlabeled online standardization (Chan's parallel Welford update)."""

    def __init__(self, d: int, scale_cutoff: float = 1e-8) -> None:
        self.d = int(d)
        self.scale_cutoff = float(scale_cutoff)
        self.seen = 0
        self.mean = np.zeros(self.d, dtype=np.float64)
        self.m2 = np.zeros(self.d, dtype=np.float64)
        self.scale = np.ones(self.d, dtype=np.float64)

    def update_and_transform(self, raw_x: np.ndarray) -> np.ndarray:
        n = raw_x.shape[0]
        b_mean = raw_x.mean(axis=0)
        b_var = raw_x.var(axis=0)  # ddof=0 (population variance)
        if self.seen == 0:
            self.mean = b_mean.copy()
            self.m2 = b_var * n
            self.seen = n
        else:
            new_seen = self.seen + n
            dm = b_mean - self.mean
            self.mean = self.mean + dm * (n / float(new_seen))
            self.m2 = self.m2 + b_var * n + (dm * dm) * (self.seen * n / float(new_seen))
            self.seen = new_seen
        sd = np.sqrt(self.m2 / float(self.seen))
        self.scale = np.where(sd >= self.scale_cutoff, sd, 1.0)
        return (raw_x - self.mean) / self.scale


class SpectralCurvatureTracker:
    """Warm-started power iteration + EMA for proxy batch Gram spectral norm lambda_max(Phi^T Phi / n)."""

    def __init__(self, p: int, decay: float, power_iters: int = 4, floor: float = 1e-3) -> None:
        self.p = int(p)
        self.decay = float(decay)
        self.power_iters = int(power_iters)
        self.floor = float(floor)
        self.v_vec: np.ndarray | None = None
        self.ema_lmax: float | None = None

    def observe(self, phi: np.ndarray) -> tuple[float, float]:
        """Returns (batch_lmax_hat, denom_spec = max(ema_lmax, batch_lmax_hat)) using unlabeled Phi only."""
        n, p = phi.shape
        if self.v_vec is None or self.v_vec.shape[0] != p:
            v = np.ones(p, dtype=np.float64) / np.sqrt(float(p))
        else:
            v = self.v_vec
        val = self.floor
        for _ in range(self.power_iters):
            u = phi @ v
            nu = float(np.linalg.norm(u))
            if nu < 1e-12:
                val = self.floor
                break
            u /= nu
            v = phi.T @ u
            nv = float(np.linalg.norm(v))
            if nv < 1e-12:
                val = self.floor
                break
            v /= nv
            val = (nv * nv) / float(n)
        self.v_vec = v
        lmax_b = max(val, self.floor)
        if self.ema_lmax is None:
            self.ema_lmax = lmax_b
        else:
            self.ema_lmax = self.decay * self.ema_lmax + (1.0 - self.decay) * lmax_b
        denom_spec = max(self.ema_lmax, lmax_b)
        return lmax_b, denom_spec


class MarginalDrift:
    """Affine-invariant raw-scale W1 drift channel with K-pair frozen reference."""

    def __init__(self, d: int, cfg: Config) -> None:
        self.d = int(d)
        self.cfg = cfg
        self.previous: tuple[np.ndarray, np.ndarray] | None = None
        self.history: list[np.ndarray] = []
        self.cal_sizes: list[int] = []
        self.mu: np.ndarray | None = None
        self.sample_sd: np.ndarray | None = None
        self.sigma: np.ndarray | None = None

    def observe(self, raw_x: np.ndarray, warm: bool) -> tuple[np.ndarray, np.ndarray]:
        """Returns (delta, z_marg) from unlabeled raw batch features."""
        ordered = np.sort(raw_x, axis=0)
        sd = raw_x.std(axis=0, ddof=0)  # population std
        delta = np.full(self.d, np.nan, dtype=np.float64)
        z_marg = np.zeros(self.d, dtype=np.float64)

        if self.previous is not None:
            prev_sorted, prev_sd = self.previous
            delta = empirical_w1(prev_sorted, ordered) / (0.5 * (prev_sd + sd) + 1e-8)
            if warm:
                self.history.append(delta)
                self.cal_sizes.append(raw_x.shape[0])
                if len(self.history) == self.cfg.K:
                    self.mu = np.mean(self.history, axis=0)
                    self.sample_sd = np.std(self.history, axis=0, ddof=1)
                    ref_b = max(1.0, float(np.median(self.cal_sizes)))
                    floor = max(1.0 / np.sqrt(ref_b), 0.1 * float(np.median(self.sample_sd)))
                    self.sigma = np.maximum(self.sample_sd, floor)
                    self.history.clear()
                    self.cal_sizes.clear()
            else:
                assert self.mu is not None and self.sigma is not None
                z_marg = (delta - self.mu) / (self.sigma + 1e-8)

        self.previous = (ordered, sd)
        return delta, z_marg


class Ownership:
    """Balanced centered second-order map, lexicographic pair ownership, and O(p) aggregations."""

    def __init__(self, d: int) -> None:
        self.d = int(d)
        self.i, self.j = np.triu_indices(self.d, k=1)
        self.n_pairs = int(self.i.size)
        self.p = 2 * self.d + self.n_pairs
        self.n_quad = self.p - self.d
        self.inv_sqrt_d = 1.0 / np.sqrt(float(self.d))
        self.inv_sqrt_quad = 1.0 / np.sqrt(float(max(1, self.n_quad)))
        self.inv_sqrt_2 = 1.0 / np.sqrt(2.0)

    def expand(self, x_std: np.ndarray, clip: float) -> tuple[np.ndarray, int]:
        """Centered balanced second-order map with soft row-norm cap <= 2.0."""
        v = np.clip(x_std, -clip, clip)
        clip_count = int((np.abs(x_std) > clip).sum())
        n = x_std.shape[0]

        phi = np.empty((n, self.p), dtype=np.float64)
        phi[:, : self.d] = v * self.inv_sqrt_d
        phi[:, self.d : 2 * self.d] = ((v * v - 1.0) * self.inv_sqrt_2) * self.inv_sqrt_quad
        if self.n_pairs > 0:
            pairs = phi[:, 2 * self.d :]
            if self.d >= 24:
                start = 0
                for j in range(self.d - 1):
                    end = start + (self.d - j - 1)
                    np.multiply(v[:, j : j + 1], v[:, j + 1 :], out=pairs[:, start:end])
                    pairs[:, start:end] *= self.inv_sqrt_quad
                    start = end
            else:
                pairs[:] = (v[:, self.i] * v[:, self.j]) * self.inv_sqrt_quad

        row_norm = np.sqrt(np.einsum("ij,ij->i", phi, phi))
        phi /= np.maximum(1.0, row_norm / 2.0)[:, None]
        return phi, clip_count

    def aggregate_residual_norms(self, c_norm: np.ndarray) -> np.ndarray:
        """O(p) owner aggregation: max(linear, squared, RMS(owned pairs))."""
        d = self.d
        c_lin = c_norm[:d]
        c_sq = c_norm[d : 2 * d]
        if self.n_pairs == 0:
            return np.maximum(c_lin, c_sq)
        pair_sq = c_norm[2 * d :] ** 2
        total_sq = np.bincount(self.i, weights=pair_sq, minlength=d)
        total_sq += np.bincount(self.j, weights=pair_sq, minlength=d)
        c_pair_rms = np.sqrt(total_sq / float(max(1, d - 1)))
        return np.maximum(np.maximum(c_lin, c_sq), c_pair_rms)

    def inherit(self, u: np.ndarray, mean: bool = False) -> np.ndarray:
        """Owner-Max (default) or Owner-Mean column rate inheritance."""
        if self.n_pairs == 0:
            return np.concatenate((u, u))
        lhs, rhs = u[self.i], u[self.j]
        pairs = 0.5 * (lhs + rhs) if mean else np.maximum(lhs, rhs)
        return np.concatenate((u, u, pairs))


def softmax(phi: np.ndarray, W: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable softmax probabilities and log-probabilities."""
    logits = phi @ W.T + b
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    denom = exp.sum(axis=1, keepdims=True)
    return exp / denom, logits - np.log(denom)


class DUFLP:
    """Strict prequential DU-FLP learner (call predict(X_raw) then update(y)).

    Supports all 13 canonical controls and single-factor ablations via `rate_mode` in VALID_MODES.
    """

    def __init__(
        self,
        n_features: int,
        classes,
        rate_mode: str = "local",
        config: Config | None = None,
        seed: int = 42,
    ) -> None:
        self.cfg = config or Config()
        self.mode = str(rate_mode)
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unknown rate_mode {self.mode!r}; expected one of {VALID_MODES}")

        self.classes = np.asarray(tuple(classes))
        self.index = {label: idx for idx, label in enumerate(self.classes)}
        C, d = len(self.classes), int(n_features)
        if C < 2 or C != len(self.index) or d < 1:
            raise ValueError("Expected at least 2 unique ordered classes and d >= 1")

        self.owner = Ownership(d)
        self.scaler = WelfordStandardizer(d)
        self.spectral = SpectralCurvatureTracker(
            self.owner.p, decay=self.cfg.decay, power_iters=self.cfg.power_iters
        )
        self.drift = MarginalDrift(d, self.cfg)

        # Extreme-value multi-feature gate threshold & Fisher normalizer for conditional channel
        self.tau_eff = float(np.sqrt(self.cfg.tau_z ** 2 + 2.0 * np.log(max(1, d))))
        df = float(C - 1)
        self.fisher_a = float(np.sqrt(2.0 * df))
        self.fisher_b = float(np.sqrt(2.0 * df - 1.0))
        self.bias_rate_const = float(min(0.25 * self.cfg.alpha0, 0.25))

        # Classifier parameters & persistent states
        self.W = np.zeros((C, self.owner.p), dtype=np.float64)
        self.b = np.zeros(C, dtype=np.float64)
        self.a = np.zeros(d, dtype=np.float64)
        self.ema_c = np.zeros((C, self.owner.p), dtype=np.float64)
        self.ema_v = 0.0

        # Evaluation & control state
        self.cm = np.zeros((C, C), dtype=np.int64)
        self.post_cm = np.zeros_like(self.cm)
        self.t = 0
        self._rng = np.random.default_rng(seed)
        self.pending = None
        self.diagnostics: dict | None = None

    @property
    def center(self) -> np.ndarray:
        """Current causal standardization mean (compatibility property for run.py)."""
        return self.scaler.mean

    @property
    def scale(self) -> np.ndarray:
        """Current causal standardization scale (compatibility property for run.py)."""
        return self.scaler.scale

    @np.errstate(over="raise", invalid="raise", divide="raise")
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Phase I (unlabeled): standardize, expand, align curvature, predict & observe W1."""
        if self.pending is not None:
            raise RuntimeError("Release labels for the previous batch before calling predict() again")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.owner.d or X.shape[0] == 0 or not np.isfinite(X).all():
            raise ValueError("Invalid raw feature batch X")

        t = self.t + 1
        warm = t <= (self.cfg.K + 1)

        x_std = self.scaler.update_and_transform(X)
        phi, clip_count = self.owner.expand(x_std, self.cfg.clip)
        lmax_b, denom_spec = self.spectral.observe(phi)
        eta0_t = self.cfg.alpha0 / denom_spec

        # Pre-update prediction strictly before any label access
        prob, logp = softmax(phi, self.W, self.b)
        pred = prob.argmax(axis=1)

        # Unlabeled marginal W1 drift channel (raw scale, affine-invariant)
        delta, z_marg = self.drift.observe(X, warm)

        self.pending = (
            X.copy(),
            phi,
            pred,
            prob,
            logp,
            warm,
            t,
            delta,
            z_marg,
            lmax_b,
            denom_spec,
            eta0_t,
            clip_count,
        )
        return self.classes[pred].copy()

    @np.errstate(over="raise", invalid="raise", divide="raise")
    def update(
        self,
        labels,
        y=None,
        *,
        override_rates: float | np.ndarray | None = None,
        override_feature_rates: np.ndarray | None = None,
    ) -> dict:
        """Phase II (post-scoring): score once, compute conditional signal & local rates, update."""
        if self.pending is None:
            raise RuntimeError("Call predict(X) before update(y)")
        (
            raw,
            phi,
            pred,
            prob,
            logp,
            warm,
            t,
            delta,
            z_marg,
            lmax_b,
            denom_spec,
            eta0_t,
            clip_count,
        ) = self.pending

        if y is not None:
            if not np.array_equal(raw, labels):
                raise ValueError("Prediction and update batches differ")
            labels = y

        labels = np.asarray(labels)
        n, C = phi.shape[0], len(self.classes)
        d, p = self.owner.d, self.owner.p
        if labels.shape != (n,):
            raise ValueError(f"Expected {n} labels, got shape {labels.shape}")
        try:
            yi = np.array([self.index[v] for v in labels.tolist()], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Unknown class label {exc}") from exc

        # 1. Score stored pre-update predictions ONCE prior to any training or residual use
        batch_cm = np.bincount(C * yi + pred, minlength=C * C).reshape(C, C)
        self.cm += batch_cm
        if not warm:
            self.post_cm += batch_cm
        self.pending = None

        # 2. Post-scoring conditional residual-feature alignment channel (updated from t = 1)
        rows = np.arange(n)
        loss_step0 = float(-logp[rows, yi].mean() + 0.5 * self.cfg.gamma * (self.W ** 2).sum())
        E0 = prob.copy()
        E0[rows, yi] -= 1.0  # shape (n, C)

        phi_mu = phi.mean(axis=0)
        phi_sd = phi.std(axis=0)  # ddof=0 (population std)
        phi_norm = np.divide(phi - phi_mu, phi_sd, out=np.zeros_like(phi), where=phi_sd > 1e-8)

        C_mat = (E0.T @ phi_norm) / float(n)  # shape (C, p)
        rho0_sq = max(float((E0 * E0).sum(axis=1).mean()), 1e-4) / float(n)

        beta = self.cfg.cond_beta
        if beta > 0.0:
            self.ema_c = beta * self.ema_c + (1.0 - beta) * C_mat
            self.ema_v = (beta * beta) * self.ema_v + ((1.0 - beta) ** 2) * rho0_sq
        else:
            self.ema_c = C_mat
            self.ema_v = rho0_sq

        c_norm = np.sqrt((self.ema_c * self.ema_c).sum(axis=0))  # shape (p,)
        rho = self.owner.aggregate_residual_norms(c_norm)        # shape (d,)
        t_stat = rho / (np.sqrt(self.ema_v) + 1e-12)
        z_cond = self.fisher_a * t_stat - self.fisher_b

        # 3. Drift-utility fusion and column-rate allocation
        cfg = self.cfg
        bias_rate = self.bias_rate_const

        if warm:
            z_dual = np.full(d, np.nan, dtype=np.float64)
            e_gate = np.zeros(d, dtype=np.float64)
            U = np.ones(d, dtype=np.float64)
            pi = np.zeros(d, dtype=np.float64)
            mid_rate = 0.5 * (1.0 + cfg.kappa) * eta0_t
            proposed = np.full(d, eta0_t, dtype=np.float64)
            effective = np.full(d, mid_rate, dtype=np.float64)
            candidate_max = np.full(p, mid_rate, dtype=np.float64)
            rates = candidate_max.copy()
        else:
            if self.mode == "w1_only":
                z_dual = z_marg.copy()
            elif self.mode == "no_w1":
                z_dual = z_cond.copy()
            else:
                z_dual = np.maximum(z_marg, z_cond)

            e_gate = np.tanh(np.maximum(0.0, z_dual - self.tau_eff))
            if self.mode == "no_history":
                self.a = e_gate.copy()
            else:
                self.a = np.maximum(e_gate, cfg.decay * self.a)

            s_excess = np.maximum(0.0, z_cond - 1.0)
            anchor = max(float(np.median(s_excess)), 2.0)
            U = np.minimum(1.0, (2.0 * s_excess) / (s_excess + anchor))

            if self.mode == "no_utility":
                pi = self.a.copy()
            elif self.mode == "no_memory":
                pi = U.copy()
            elif self.mode == "no_history":
                pi = e_gate * U
            else:
                pi = self.a * U

            proposed = eta0_t * (1.0 + (cfg.kappa - 1.0) * pi)
            effective = proposed.copy()
            candidate_max = self.owner.inherit(effective, mean=False)

            if self.mode in ("local", "w1_only", "no_w1", "no_utility", "no_memory", "no_history"):
                rates = candidate_max.copy()
            elif self.mode == "owner_mean":
                rates = self.owner.inherit(effective, mean=True)
            elif self.mode == "global":
                rates = np.full(p, float(candidate_max.mean()), dtype=np.float64)
            elif self.mode == "fixed_base":
                rates = np.full(p, eta0_t, dtype=np.float64)
            elif self.mode == "fixed":
                rates = np.full(p, 0.5 * (1.0 + cfg.kappa) * eta0_t, dtype=np.float64)
            elif self.mode == "fixed_upper":
                rates = np.full(p, cfg.kappa * eta0_t, dtype=np.float64)
            elif self.mode == "replay":
                if override_rates is None:
                    raise ValueError("mode='replay' requires override_rates from 'local'")
                rates = np.full(p, float(np.mean(override_rates)), dtype=np.float64)
            elif self.mode == "permute":
                if override_feature_rates is None:
                    raise ValueError("mode='permute' requires override_feature_rates from 'local'")
                perm_idx = self._rng.permutation(d)
                eta_perm = np.asarray(override_feature_rates, dtype=np.float64)[perm_idx]
                rates = self.owner.inherit(eta_perm, mean=False)
            else:
                raise AssertionError(f"Unhandled mode {self.mode}")

        # 4. Verify Proposition 1 (Strict Rate Bounds & Proxy Curvature Bound) & Proposition 2 (Extent)
        lo, hi = eta0_t, cfg.kappa * eta0_t
        if not (lo - 1e-12 <= float(rates.min()) <= float(rates.max()) <= hi + 1e-12):
            raise ArithmeticError("Proposition 1 rate bounds violated")
        if float(rates.max()) * (0.5 * lmax_b) > 0.5 * cfg.kappa * cfg.alpha0 + 1e-9:
            raise ArithmeticError("Proposition 1 proxy curvature bound violated")

        h_active = int((effective > eta0_t).sum())
        n_above_cand = int((candidate_max > eta0_t).sum())
        if not warm and n_above_cand != h_active * (2 * d + 3 - h_active) // 2:
            raise ArithmeticError("Proposition 2 Owner-Max active column count failed")

        # 5. S internal full-batch GD steps (L2 penalty on W only, bias unregularized)
        losses: list[float] = []
        grad_norms: list[float] = []
        for step in range(cfg.steps):
            if step == 0:
                losses.append(loss_step0)
                P_err = E0
            else:
                prob_s, logp_s = softmax(phi, self.W, self.b)
                losses.append(float(-logp_s[rows, yi].mean() + 0.5 * cfg.gamma * (self.W ** 2).sum()))
                P_err = prob_s
                P_err[rows, yi] -= 1.0

            grad_W = (P_err.T @ phi) / float(n) + cfg.gamma * self.W
            grad_b = P_err.mean(axis=0)
            grad_norms.append(float(np.sqrt((grad_W ** 2).sum())))

            self.W -= grad_W * rates[None, :]
            self.b -= bias_rate * grad_b

        if not np.isfinite(self.W).all() or not np.isfinite(self.b).all():
            raise FloatingPointError(f"Non-finite model parameters at batch {t}")

        self.t += 1
        max_mean_gap = (
            float(np.abs(effective[self.owner.i] - effective[self.owner.j]).sum() / (2.0 * p))
            if self.owner.n_pairs > 0
            else 0.0
        )

        self.diagnostics = dict(
            batch=t,
            calibration=warm,
            delta=delta,
            z_marg=z_marg,
            z_cond=z_cond,
            z=z_dual,
            evidence=e_gate,
            memory=self.a.copy(),
            rho=rho,
            utility=U,
            pi=pi,
            proposed=proposed,
            effective=effective,
            candidate=candidate_max,
            rates=rates.copy(),
            alpha_mean=float(rates.mean() * denom_spec),
            bias_rate=bias_rate,
            eta0_t=eta0_t,
            lmax=lmax_b,
            denom_spec=denom_spec,
            h=h_active,
            N=n_above_cand,
            actual_N=int((rates > eta0_t + 1e-12).sum()),
            clip_count=clip_count,
            phi_sq_max=float(np.einsum("ij,ij->i", phi, phi).max()),
            max_mean_gap=max_mean_gap,
            batch_cm=batch_cm,
            losses=losses,
            grad_norms=grad_norms,
        )
        return self.diagnostics