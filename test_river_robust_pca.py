import numpy as np
import pytest
import river_robust_pca
from river_robust_pca import RobustStreamingPCA


def _assert_dict_keys_are_aligned():
    pca = RobustStreamingPCA(n_components=1, shadow_dim=1, update_every=1)
    for _ in range(32):
        pca.learn_one({"a": 1.0, "b": 0.0})

    expected = pca.transform_one({"a": 1.0, "b": 0.0})["pc_0"]
    reordered = pca.transform_one({"b": 0.0, "a": 1.0})["pc_0"]
    different_key = pca.transform_one({"c": 1.0, "b": 0.0})["pc_0"]

    assert reordered == pytest.approx(expected)
    assert abs(expected) > 0.99
    assert abs(different_key) < 1e-12


def test_dict_keys_are_aligned_in_numpy_fallback(monkeypatch):
    monkeypatch.setattr(river_robust_pca, "_CyCore", None)
    _assert_dict_keys_are_aligned()


def test_dict_keys_are_aligned_in_cython_core():
    if river_robust_pca._CyCore is None:
        pytest.skip("Cython extension is not built")
    _assert_dict_keys_are_aligned()


def test_river_dict_interface():
    from river import base, compose, preprocessing
    rng = np.random.default_rng(0)
    pca = RobustStreamingPCA(n_components=3, shadow_dim=2)
    assert isinstance(pca, base.AnomalyDetector)
    pipe = compose.Pipeline(preprocessing.StandardScaler(), pca)
    for _ in range(50):
        v = rng.standard_normal(16)
        x = {f"f{i}": float(v[i]) for i in range(16)}
        pipe.learn_one(x)
    out = pca.transform_one({f"f{i}": 1.0 for i in range(16)})
    score = pipe.score_one({f"f{i}": 1.0 for i in range(16)})
    assert len(out) == 3
    assert 0.0 <= score <= 1.0


def test_abrupt_90deg_drift_and_25x_outliers():
    rng = np.random.default_rng(42)
    d, T = 128, 800
    v1 = rng.standard_normal(d); v1 /= np.linalg.norm(v1)
    v2 = rng.standard_normal(d); v2 -= np.dot(v2, v1) * v1; v2 /= np.linalg.norm(v2)
    X = rng.standard_normal((T, d)) * 0.35
    sig = rng.standard_normal(T) * 2.0
    X[:400] += sig[:400, None] * v1[None, :]
    X[400:] += sig[400:, None] * v2[None, :]
    mask = rng.random(T) < 0.10
    dirs = rng.standard_normal((int(mask.sum()), d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    X[mask] = dirs * (25.0 * np.sqrt(d))

    pca = RobustStreamingPCA(n_components=1, shadow_dim=2, forgetting=0.99)
    pca.learn_many(X)
    w = pca.components_[:, 0]
    err = 1.0 - abs(float(np.dot(w, v2)))
    assert err < 0.03, f"Expected err < 0.03, got {err:.4f}"


def test_rank_k_subspace_tracking():
    rng = np.random.default_rng(7)
    d, k, T = 64, 4, 600
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    X = rng.standard_normal((T, k)) @ Q.T * 2.0 + rng.standard_normal((T, d)) * 0.2
    mask = rng.random(T) < 0.10
    X[mask] *= 25.0

    pca = RobustStreamingPCA(n_components=k, shadow_dim=2, forgetting=0.992)
    pca.learn_many(X)
    U = pca.components_
    err = 1.0 - float(np.sum((U.T @ Q) ** 2)) / k
    assert err < 0.02, f"Expected subspace err < 0.02, got {err:.4f}"


def test_rejects_n_components_ge_d(monkeypatch):
    with pytest.raises(ValueError, match="strictly less than input dimension"):
        RobustStreamingPCA(n_components=3, shadow_dim=1).learn_one({"a": 1.0, "b": 2.0, "c": 3.0})
    monkeypatch.setattr(river_robust_pca, "_CyCore", None)
    with pytest.raises(ValueError, match="strictly less than input dimension"):
        RobustStreamingPCA(n_components=3, shadow_dim=1).learn_one({"a": 1.0, "b": 2.0, "c": 3.0})
