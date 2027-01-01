"""Tukey-gated exponentially-forgotten Brand incremental SVD for River / NumPy streams."""
import math
from typing import Dict, Hashable, List, Optional
import numpy as np

try:
    from river.base import AnomalyDetector as _BaseModel
except ImportError:
    class _BaseModel:
        pass


class RobustStreamingPCA(_BaseModel):
    """Online O(d*r) subspace tracker immune to heavy-tailed spikes and abrupt concept drift.

    Compatible with River's `learn_one(dict)` / `transform_one(dict)` interface and NumPy arrays.
    """

    def __init__(
        self,
        n_components: int = 5,
        shadow_dim: int = 3,
        forgetting: float = 0.992,
        huber_k: float = 2.0,
        tukey_k: float = 3.0,
        reorth_every: int = 64,
        update_every: int = 16,
    ):
        self.n_components = int(n_components)
        self.shadow_dim = int(shadow_dim)
        self.r = self.n_components + self.shadow_dim
        self.forgetting = float(forgetting)
        self.huber_k = float(huber_k)
        self.tukey_k = float(tukey_k)
        self.reorth_every = int(reorth_every)
        self.update_every = max(1, int(update_every))

        self._keys: Optional[List[Hashable]] = None
        self._d: int = 0
        self._U: Optional[np.ndarray] = None
        self._s: Optional[np.ndarray] = None
        self._buf: Optional[np.ndarray] = None
        self._buf_n: int = 0
        self._vec: Optional[np.ndarray] = None
        self._cur: int = 0
        self._t: int = 0
        self._ema_norm: Optional[float] = None
        self._warmup_norms: List[float] = []

    def _to_vec(self, x: Dict[Hashable, float]) -> np.ndarray:
        if self._keys is None:
            self._keys = list(x.keys())
            self._d = len(self._keys)
            self._vec = np.empty(self._d, dtype=np.float64)
        # Fast C-level extraction when dict has exact expected length (standard River stream)
        if len(x) == self._d:
            return np.fromiter(x.values(), dtype=np.float64, count=self._d)
        v = self._vec
        get = x.get
        for i, k in enumerate(self._keys):
            v[i] = get(k, 0.0)
        return v

    def _init_state(self, d: int) -> None:
        self._U = np.zeros((d, self.r), dtype=np.float64)
        self._s = np.zeros(self.r, dtype=np.float64)
        self._buf = np.empty((d, self.update_every), dtype=np.float64)

    def _flush_buffer(self) -> None:
        b = self._buf_n
        if b == 0:
            return
        B = self._buf[:, :b]
        self._buf_n = 0

        if self._cur < self.r:
            # Bootstrap subspace directly from buffered block
            M = np.hstack([self._U[:, : self._cur] * self._s[: self._cur], B]) if self._cur > 0 else B
            Uk, sk, _ = np.linalg.svd(M, full_matrices=False)
            c = min(self.r, Uk.shape[1])
            self._U[:, :c] = Uk[:, :c]
            self._s[:c] = sk[:c]
            self._cur = c
            return

        # Exponential forgetting for the whole block of b inliers
        self._s *= self.forgetting ** (0.5 * b)
        P = self._U.T @ B               # (r, b)
        E = B - self._U @ P             # (d, b)
        Q_e, R_e = np.linalg.qr(E, mode="reduced")  # Q_e: (d, q), R_e: (q, b)
        q = Q_e.shape[1]
        K = np.zeros((self.r + q, self.r + b), dtype=np.float64)
        np.fill_diagonal(K[: self.r, : self.r], self._s)
        K[: self.r, self.r :] = P
        K[self.r :, self.r :] = R_e

        Uk, sk, _ = np.linalg.svd(K, full_matrices=False)
        self._U = self._U @ Uk[: self.r, : self.r] + Q_e @ Uk[self.r :, : self.r]
        self._s = sk[: self.r]
        self._t += b
        if self._t % self.reorth_every < b:
            self._U, _ = np.linalg.qr(self._U)

    def update(self, x: np.ndarray) -> "RobustStreamingPCA":
        x = np.asarray(x, dtype=np.float64).ravel()
        d = x.shape[0]
        if self._U is None:
            self._init_state(d)

        nx = math.sqrt(float(np.dot(x, x)))
        if nx < 1e-12:
            return self

        if self._ema_norm is None:
            self._warmup_norms.append(nx)
            if len(self._warmup_norms) >= 16:
                self._ema_norm = float(np.median(self._warmup_norms))
                self._warmup_norms.clear()
        else:
            if nx > self.tukey_k * self._ema_norm:
                return self
            if nx > self.huber_k * self._ema_norm:
                scale = self.huber_k * self._ema_norm / nx
                self._buf[:, self._buf_n] = x * scale
            else:
                self._ema_norm = 0.95 * self._ema_norm + 0.05 * nx
                self._buf[:, self._buf_n] = x
            self._buf_n += 1
            if self._buf_n >= self.update_every:
                self._flush_buffer()
            return self

        self._buf[:, self._buf_n] = x
        self._buf_n += 1
        if self._buf_n >= self.update_every:
            self._flush_buffer()
        return self

    @property
    def components_(self) -> np.ndarray:
        """Return active (d, n_components) orthonormal basis."""
        if self._U is None:
            raise RuntimeError("Model has not been fitted yet.")
        if self._buf_n > 0:
            self._flush_buffer()
        k = min(self.n_components, max(self._cur, 1))
        return self._U[:, :k]

    def learn_one(self, x: Dict[Hashable, float]) -> "RobustStreamingPCA":
        return self.update(self._to_vec(x))

    def transform_one(self, x: Dict[Hashable, float]) -> Dict[str, float]:
        v = self._to_vec(x)
        if self._U is None or self._cur == 0:
            return {f"pc_{i}": 0.0 for i in range(self.n_components)}
        k = min(self.n_components, self._cur)
        proj = self._U[:, :k].T @ v
        return {f"pc_{i}": float(proj[i]) if i < k else 0.0 for i in range(self.n_components)}

    def score_one(self, x: Dict[Hashable, float]) -> float:
        """River AnomalyDetector interface: normalized out-of-subspace residual ||x - U U^T x|| / ||x|| in [0, 1]."""
        v = self._to_vec(x)
        nv2 = float(np.dot(v, v))
        if nv2 < 1e-24 or self._U is None or self._cur == 0:
            return 0.0
        k = min(self.n_components, self._cur)
        U = self._U[:, :k]
        p = U.T @ v
        # Pythagorean identity: ||v - U p||^2 = ||v||^2 - ||p||^2 (saves a d*k matvec + subtraction!)
        res2 = max(0.0, nv2 - float(np.dot(p, p)))
        return math.sqrt(res2 / nv2)

    def anomaly_score_one(self, x: Dict[Hashable, float]) -> float:
        return self.score_one(x)

    def learn_many(self, X: np.ndarray) -> "RobustStreamingPCA":
        for row in np.asarray(X, dtype=np.float64):
            self.update(row)
        return self

    def transform_many(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.components_
