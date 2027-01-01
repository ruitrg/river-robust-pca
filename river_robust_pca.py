"""Tukey-gated exponentially-forgotten Brand incremental SVD for River / NumPy streams."""
import math
from typing import Dict, Hashable, List, Optional
import numpy as np

try:
    from river.base import AnomalyDetector as _BaseModel
except ImportError:
    class _BaseModel:
        pass

try:
    from _rspca import _Core as _CyCore
except ImportError:
    _CyCore = None


class RobustStreamingPCA(_BaseModel):
    """Online O(d*r) subspace tracker immune to heavy-tailed spikes and abrupt concept drift.

    Uses compiled Cython core (`_rspca`) when available, with pure-NumPy fallback.
    """

    def __init__(
        self,
        n_components: int = 8,
        shadow_dim: int = 3,
        forgetting: float = 0.995,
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

        if _CyCore is not None:
            self._cy = _CyCore(
                self.n_components, self.shadow_dim, self.forgetting,
                self.huber_k, self.tukey_k, self.update_every, self.reorth_every,
            )
        else:
            self._cy = None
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
        v = self._vec
        get = x.get
        for i, k in enumerate(self._keys):
            v[i] = get(k, 0.0)
        return v

    def _flush_buffer(self) -> None:
        b = self._buf_n
        if b == 0:
            return
        B = self._buf[:, :b]
        self._buf_n = 0
        if self._cur < self.r:
            M = np.hstack([self._U[:, : self._cur] * self._s[: self._cur], B]) if self._cur > 0 else B
            Uk, sk, _ = np.linalg.svd(M, full_matrices=False)
            c = min(self.r, Uk.shape[1])
            self._U[:, :c] = Uk[:, :c]
            self._s[:c] = sk[:c]
            self._cur = c
            return
        self._s *= self.forgetting ** (0.5 * b)
        P = self._U.T @ B
        E = B - self._U @ P
        Q_e, R_e = np.linalg.qr(E, mode="reduced")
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
        arr = np.ascontiguousarray(x, dtype=np.float64).ravel()
        if self._cy is not None:
            self._cy.update_array(arr)
            return self
        if self._U is None:
            d = arr.shape[0]
            if d <= 0:
                raise ValueError("Input observation must contain at least 1 feature.")
            if self.n_components >= d:
                raise ValueError(
                    f"n_components ({self.n_components}) must be strictly less than input dimension d ({d}) "
                    "for non-degenerate subspace residual scoring."
                )
            self._U = np.zeros((d, self.r), dtype=np.float64)
            self._s = np.zeros(self.r, dtype=np.float64)
            self._buf = np.empty((d, self.update_every), dtype=np.float64)
        nx = math.sqrt(float(np.dot(arr, arr)))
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
                arr = arr * (self.huber_k * self._ema_norm / nx)
            else:
                self._ema_norm = 0.95 * self._ema_norm + 0.05 * nx
        self._buf[:, self._buf_n] = arr
        self._buf_n += 1
        if self._buf_n >= self.update_every:
            self._flush_buffer()
        return self

    @property
    def components_(self) -> np.ndarray:
        if self._cy is not None:
            if self._cy.U is None:
                raise RuntimeError("Model has not been fitted yet.")
            if self._cy.buf_n > 0:
                self._cy.flush()
            k = min(self.n_components, max(self._cy.cur, 1))
            return self._cy.U[:, :k]
        if self._U is None:
            raise RuntimeError("Model has not been fitted yet.")
        if self._buf_n > 0:
            self._flush_buffer()
        k = min(self.n_components, max(self._cur, 1))
        return self._U[:, :k]

    def learn_one(self, x: Dict[Hashable, float]) -> "RobustStreamingPCA":
        if self._cy is not None:
            self._cy.learn_one(x)
            return self
        return self.update(self._to_vec(x))

    def transform_one(self, x: Dict[Hashable, float]) -> Dict[str, float]:
        if self._cy is not None:
            return self._cy.transform_one(x)
        v = self._to_vec(x)
        if self._U is None or self._cur == 0:
            return {f"pc_{i}": 0.0 for i in range(self.n_components)}
        k = min(self.n_components, self._cur)
        proj = self._U[:, :k].T @ v
        return {f"pc_{i}": float(proj[i]) if i < k else 0.0 for i in range(self.n_components)}

    def score_one(self, x: Dict[Hashable, float]) -> float:
        if self._cy is not None:
            return self._cy.score_one(x)
        v = self._to_vec(x)
        nv2 = float(np.dot(v, v))
        if nv2 < 1e-24 or self._U is None or self._cur == 0:
            return 0.0
        k = min(self.n_components, self._cur)
        p = self._U[:, :k].T @ v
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
