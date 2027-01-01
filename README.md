# river-robust-pca

Online `O(d * r)` streaming PCA (`Tukey-gated exponentially-forgotten Brand incremental SVD`) in Cython (with NumPy fallback), inheriting from `river.base.AnomalyDetector` (`learn_one` / `score_one` / `transform_one`).

## Install

```bash
pip install git+https://github.com/ruitrg/river-robust-pca.git
```

## Usage

```python
from river import compose, preprocessing
from river_robust_pca import RobustStreamingPCA

model = compose.Pipeline(
    preprocessing.StandardScaler(),
    RobustStreamingPCA(n_components=8, shadow_dim=3, forgetting=0.995, update_every=16),
)

for x in stream:  # dict[str, float]
    score = model.score_one(x)
    model.learn_one(x)
```

NumPy interface:
```python
pca = RobustStreamingPCA(n_components=5, shadow_dim=3, forgetting=0.992)
pca.learn_many(X)
Z = pca.transform_many(X)
U = pca.components_  # (d, n_components)
```

## Input scope

The detector expects a dense feature dictionary whose values can be converted to `float`. The
feature keys are established from the first observation and remain fixed: later dictionaries are
aligned by key, missing keys are treated as zero, and additional keys not present in the first
observation are ignored. Key order may vary, but the feature schema must not.

This is not a sparse, dynamically-keyed, or categorical-data implementation. For data containing
strings, datetimes, or missing values, encode or impute them before the detector, for example with
River transformers in a `compose.Pipeline`. High-dimensional sparse streams such as River's
`MaliciousURL` are outside the supported scope.

## Benchmarks

### 1. Native River `datasets.CreditCard` (full 284,807 samples, 492 anomalies)

Detector-only throughput (pre-scaled input, median of 3 runs):

| Detector | `ROC-AUC` | Time | Throughput |
| :--- | :---: | :---: | :---: |
| `HalfSpaceTrees(seed=42)` (Cython) | `0.9007` | `5.61s` | `50,797 samples/s` |
| `RobustStreamingPCA(k=8, b=16)` (NumPy) | `0.9197` | `4.44s` | `64,176 samples/s` |
| **`RobustStreamingPCA(k=8, b=16)` (Cython)** | **`0.9197`** | **`3.20s`** | **`88,997 samples/s`** |

### 2. River `datasets.HTTP` and `datasets.SMTP`

Full-stream prequential ROC-AUC using the compiled Cython backend. Each sample is scored before it
is learned; the positive label denotes an anomaly. River's online `StandardScaler` is used where
shown. These are exploratory evaluations on the complete streams, not held-out test sets.

The README usage configuration (`n_components=8`, `shadow_dim=3`, with `StandardScaler`) gives:

| Dataset | Samples | Anomalies | ROC-AUC |
| :--- | ---: | ---: | ---: |
| `HTTP` | `567,498` | `2,211` | `0.3902` |
| `SMTP` | `95,156` | `30` | `0.5327` |

Results are sensitive to rank and scaling. The following diagnostic variants use `forgetting=0.995`
and `update_every=16`; `k=1` or `k=2` uses `shadow_dim=1`.

| Dataset | `k` | Online `StandardScaler` | ROC-AUC |
| :--- | ---: | :---: | ---: |
| `HTTP` | 1 | No | `0.2953` |
| `HTTP` | 1 | Yes | `0.7000` |
| `HTTP` | 2 | No | `0.2956` |
| `HTTP` | 2 | Yes | `0.2315` |
| `SMTP` | 1 | No | `0.7741` |
| `SMTP` | 1 | Yes | `0.8394` |
| `SMTP` | 2 | No | `0.8290` |
| `SMTP` | 2 | Yes | `0.4864` |

All variants above were evaluated on the same complete streams. This is an exploratory parameter
sweep, not independent hyperparameter validation; the highest result should not be treated as an
unbiased estimate. A configuration selected from this sweep needs evaluation on an untouched
dataset or future period.

These results do not establish generalization across River datasets; the default configuration is
weak on both streams, and alternative settings vary substantially.

### 3. 1024-d Embedding Domain-Drift Streams (`T = 1000`, abrupt shift at `t = 500`, `k = 5`, `10%` `25x` spikes, 3 seeds)

| Stream | `GROUSE + Huber` | `PAST-RLS + Huber` | `Window-200 SVD` (`200*d` RAM) | `RobustStreamingPCA` (`8*d` RAM) |
| :--- | :---: | :---: | :---: | :---: |
| `Physics -> Econ` | `0.6238` | `0.3387` | `0.2339` | **`0.1844`** |
| `Math -> Biomed` | `0.5500` | `0.2531` | `0.1571` | **`0.1028`** |
| `CS -> Philosophy` (held-out) | `-` | `0.2753` | `0.2289` | **`0.1487`** |

## Tests

```bash
pytest -v
```
