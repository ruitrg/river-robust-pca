"""Tukey-gated exponentially-forgotten Brand incremental SVD for River / NumPy streams."""
from typing import Dict, Hashable, List, Optional
import numpy as np

try:
    from river.base import Transformer as _BaseTransformer
except ImportError:
    class _BaseTransformer:
        pass


class RobustStreamingPCA(_BaseTransformer):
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
    ):
        self.n_components = int(n_components)
        self.shadow_dim = int(shadow_dim)
        self.r = self.n_components + self.shadow_dim
        self.forgetting = float(forgetting)
        self._sb = float(np.sqrt(self.forgetting))
        self.huber_k = float(huber_k)
        self.tukey_k = float(tukey_k)
        self.reorth_every = int(reorth_every)

        self._keys: Optional[List[Hashable]] = None
        self._U: Optional[np.ndarray] = None
        self._s: Optional[np.ndarray] = None
        self._cur: int = 0
        self._t: int = 0
        self._ema_norm: Optional[float] = None
        self._warmup_norms: List[float] = []

    def _to_vec(self, x: Dict[Hashable, float]) -> np.ndarray:
        if self._keys is None:
            self._keys = sorted(x.keys(), key=str)
        return np.array([float(x.get(k, 0.0)) for k in self._keys], dtype=np.float64)

    def _init_state(self, d: int) -> None:
        self._U = np.zeros((d, self.r), dtype=np.float64)
        self._s = np.zeros(self.r, dtype=np.float64)

    def update(self, x: np.ndarray) -> "RobustStreamingPCA":
        x = np.asarray(x, dtype=np.float64).ravel()
        d = x.shape[0]
        if self._U is None:
            self._init_state(d)

        nx = float(np.linalg.norm(x))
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
                x = x * (self.huber_k * self._ema_norm / nx)
            else:
                self._ema_norm = 0.95 * self._ema_norm + 0.05 * nx

        self._t += 1
        if self._cur < self.r:
            if self._cur > 0:
                p = self._U[:, : self._cur].T @ x
                e = x - self._U[:, : self._cur] @ p
            else:
                e = x
            ne = float(np.linalg.norm(e))
            if ne > 1e-10:
                self._U[:, self._cur] = e / ne
                self._s[self._cur] = ne
                self._cur += 1
            return self

        self._s *= self._sb
        p = self._U.T @ x
        e = x - self._U @ p
        ne = float(np.linalg.norm(e))

        K = np.zeros((self.r + 1, self.r + 1), dtype=np.float64)
        np.fill_diagonal(K[: self.r, : self.r], self._s)
        K[: self.r, self.r] = p
        K[self.r, self.r] = ne

        Uk, sk, _ = np.linalg.svd(K, full_matrices=False)
        if ne > 1e-12:
            self._U = self._U @ Uk[: self.r, : self.r] + np.outer(e / ne, Uk[self.r, : self.r])
        else:
            self._U = self._U @ Uk[: self.r, : self.r]
        self._s = sk[: self.r]

        if self._t % self.reorth_every == 0:
            self._U, _ = np.linalg.qr(self._U)
        return self

    @property
    def components_(self) -> np.ndarray:
        """Return active (d, n_components) orthonormal basis."""
        if self._U is None:
            raise RuntimeError("Model has not been fitted yet.")
        k = min(self.n_components, max(self._cur, 1))
        return self._U[:, :k]

    def learn_one(self, x: Dict[Hashable, float]) -> "RobustStreamingPCA":
        return self.update(self._to_vec(x))

    def transform_one(self, x: Dict[Hashable, float]) -> Dict[str, float]:
        v = self._to_vec(x)
        if self._U is None or self._cur == 0:
            return {f"pc_{i}": 0.0 for i in range(self.n_components)}
        proj = self.components_.T @ v
        out = {f"pc_{i}": float(proj[i]) if i < len(proj) else 0.0 for i in range(self.n_components)}
        return out

    def score_one(self, x: Dict[Hashable, float]) -> float:
        """River AnomalyDetector interface: normalized out-of-subspace residual ||x - U U^T x|| / ||x|| in [0, 1]."""
        v = self._to_vec(x)
        nv = float(np.linalg.norm(v))
        if nv < 1e-12 or self._U is None or self._cur == 0:
            return 0.0
        U = self.components_
        res = v - U @ (U.T @ v)
        return float(np.linalg.norm(res) / nv)

    def anomaly_score_one(self, x: Dict[Hashable, float]) -> float:
        return self.score_one(x)

    def learn_many(self, X: np.ndarray) -> "RobustStreamingPCA":
        for row in np.asarray(X, dtype=np.float64):
            self.update(row)
        return self

    def transform_many(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.components_
