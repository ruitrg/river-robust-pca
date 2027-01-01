# river-robust-pca

Online `O(d * r)` streaming PCA (`Tukey-gated exponentially-forgotten Brand incremental SVD`) compatible with `river` (`learn_one` / `transform_one` / `anomaly_score_one`) and NumPy.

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
    RobustStreamingPCA(n_components=8, shadow_dim=3, forgetting=0.995),
)

for x in stream:  # dict[str, float]
    score = model.score_one(x)
    model.learn_one(x)
    z = model.transform_one(x)
```

NumPy interface:
```python
pca = RobustStreamingPCA(n_components=5, shadow_dim=3, forgetting=0.992)
pca.learn_many(X)
Z = pca.transform_many(X)
U = pca.components_  # (d, n_components)
```

## Benchmarks

### 1. Native River `datasets.CreditCard` (full 284,807 samples, 492 anomalies)

| Model | `ROC-AUC` | Throughput |
| :--- | :---: | :---: |
| `MinMaxScaler \| HalfSpaceTrees(seed=42)` | `0.9007` | `17,527 samples/s` |
| `StandardScaler \| RobustStreamingPCA(k=5)` | `0.9114` | `5,640 samples/s` |
| `StandardScaler \| RobustStreamingPCA(k=8)` | `0.9137` | `4,854 samples/s` |
| **`StandardScaler \| RobustStreamingPCA(k=15)`** | **`0.9170`** | **`8,753 samples/s`** |

### 2. 1024-d Embedding Domain-Drift Streams (`T = 1000`, abrupt shift at `t = 500`, `k = 5`, `10%` `25x` spikes, 3 seeds)

| Stream | `GROUSE + Huber` | `PAST-RLS + Huber` | `Window-200 SVD` (`200*d` RAM) | `RobustStreamingPCA` (`8*d` RAM) |
| :--- | :---: | :---: | :---: | :---: |
| `Physics -> Econ` | `0.6238` | `0.3387` | `0.2339` | **`0.1844`** |
| `Math -> Biomed` | `0.5500` | `0.2531` | `0.1571` | **`0.1028`** |
| `CS -> Philosophy` (held-out) | `-` | `0.2753` | `0.2289` | **`0.1487`** |

## Tests

```bash
pytest -v
```
