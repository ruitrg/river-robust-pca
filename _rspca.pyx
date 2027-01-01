# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
import numpy as np
cimport numpy as cnp
from libc.math cimport sqrt

cnp.import_array()


cdef class _Core:
    cdef public int k, r, b, d, cur, buf_n, reorth_every
    cdef public long t
    cdef public double forgetting, huber_k, tukey_k, ema
    cdef public bint has_ema
    cdef public object U, s, buf, vec, keys, warm
    cdef double[:, ::1] Uv
    cdef double[:, ::1] bufv
    cdef double[::1] vecv

    def __init__(self, int k, int shadow, double forgetting, double huber_k, double tukey_k, int b, int reorth_every):
        self.k = k
        self.r = k + shadow
        self.b = b if b > 0 else 1
        self.forgetting = forgetting
        self.huber_k = huber_k
        self.tukey_k = tukey_k
        self.reorth_every = reorth_every
        self.d = 0
        self.cur = 0
        self.buf_n = 0
        self.t = 0
        self.has_ema = False
        self.warm = []
        self.keys = None

    cdef int _init_dim(self, int d) except -1:
        if d <= 0:
            raise ValueError("Input observation must contain at least 1 feature.")
        if self.k >= d:
            raise ValueError(
                f"n_components ({self.k}) must be strictly less than input dimension d ({d}) "
                "for non-degenerate subspace residual scoring."
            )
        self.d = d
        self.U = np.zeros((d, self.r), dtype=np.float64)
        self.Uv = self.U
        self.s = np.zeros(self.r, dtype=np.float64)
        self.buf = np.empty((self.b, d), dtype=np.float64)
        self.bufv = self.buf
        self.vec = np.empty(d, dtype=np.float64)
        self.vecv = self.vec
        return 0

    cdef int _init_dict(self, dict x) except -1:
        self.keys = list(x.keys())
        self._init_dim(len(self.keys))
        return 0

    cdef inline double _load_dict(self, dict x):
        cdef int i = 0
        cdef double val, nrm2 = 0.0
        cdef double[::1] v = self.vecv
        for key in self.keys:
            val = x.get(key, 0.0)
            v[i] = val
            nrm2 += val * val
            i += 1
        return nrm2

    cpdef double score_one(self, dict x):
        if self.keys is None or self.cur == 0:
            return 0.0
        cdef double nv2 = self._load_dict(x)
        if nv2 < 1e-24:
            return 0.0
        cdef int kk = self.k if self.k < self.cur else self.cur
        cdef int i, j
        cdef double p, pp = 0.0
        cdef double[:, ::1] U = self.Uv
        cdef double[::1] v = self.vecv
        for j in range(kk):
            p = 0.0
            for i in range(self.d):
                p += U[i, j] * v[i]
            pp += p * p
        p = nv2 - pp
        if p < 0.0:
            p = 0.0
        return sqrt(p / nv2)

    cpdef dict transform_one(self, dict x):
        if self.keys is None or self.cur == 0:
            return {f"pc_{j}": 0.0 for j in range(self.k)}
        self._load_dict(x)
        cdef int kk = self.k if self.k < self.cur else self.cur
        cdef int i, j
        cdef double p
        cdef double[:, ::1] U = self.Uv
        cdef double[::1] v = self.vecv
        cdef dict out = {}
        for j in range(self.k):
            if j < kk:
                p = 0.0
                for i in range(self.d):
                    p += U[i, j] * v[i]
                out[f"pc_{j}"] = p
            else:
                out[f"pc_{j}"] = 0.0
        return out

    cdef void _update_vec(self, double[::1] v, double nv2):
        cdef double nx = sqrt(nv2)
        cdef double scale = 1.0
        cdef int i
        if nx < 1e-12:
            return
        if not self.has_ema:
            self.warm.append(nx)
            if len(self.warm) >= 16:
                self.ema = float(np.median(self.warm))
                self.has_ema = True
                self.warm = []
        else:
            if nx > self.tukey_k * self.ema:
                return
            if nx > self.huber_k * self.ema:
                scale = self.huber_k * self.ema / nx
            else:
                self.ema = 0.95 * self.ema + 0.05 * nx
        cdef double[:, ::1] B = self.bufv
        for i in range(self.d):
            B[self.buf_n, i] = v[i] * scale
        self.buf_n += 1
        if self.buf_n >= self.b:
            self.flush()

    cpdef learn_one(self, dict x):
        if self.keys is None:
            self._init_dict(x)
        cdef double nv2 = self._load_dict(x)
        self._update_vec(self.vecv, nv2)

    cpdef update_array(self, cnp.ndarray[cnp.float64_t, ndim=1] x):
        cdef int d = x.shape[0]
        if self.d == 0:
            self._init_dim(d)
        cdef int i
        cdef double nv2 = 0.0
        cdef double[::1] v = self.vecv
        for i in range(d):
            v[i] = x[i]
            nv2 += x[i] * x[i]
        self._update_vec(v, nv2)

    cpdef flush(self):
        cdef int b = self.buf_n
        if b == 0:
            return
        self.buf_n = 0
        Bm = self.buf[:b].T
        r = self.r
        if self.cur < r:
            if self.cur > 0:
                M = np.hstack([self.U[:, :self.cur] * self.s[:self.cur], Bm])
            else:
                M = Bm
            Uk, sk, _ = np.linalg.svd(M, full_matrices=False)
            c = min(r, Uk.shape[1])
            self.U[:, :c] = Uk[:, :c]
            self.s[:c] = sk[:c]
            self.cur = c
            return
        self.s *= self.forgetting ** (0.5 * b)
        P = self.U.T @ Bm
        E = Bm - self.U @ P
        Qe, Re = np.linalg.qr(E, mode="reduced")
        q = Qe.shape[1]
        K = np.zeros((r + q, r + b))
        K[np.arange(r), np.arange(r)] = self.s
        K[:r, r:] = P
        K[r:, r:] = Re
        Uk, sk, _ = np.linalg.svd(K, full_matrices=False)
        newU = self.U @ Uk[:r, :r] + Qe @ Uk[r:, :r]
        self.t += b
        if self.t % self.reorth_every < b:
            newU, _ = np.linalg.qr(newU)
        self.U = np.ascontiguousarray(newU)
        self.Uv = self.U
        self.s = sk[:r].copy()
