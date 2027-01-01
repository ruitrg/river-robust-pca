# river-robust-pca

Online `O(d * r)` streaming PCA (`Tukey-gated exponentially-forgotten Brand incremental SVD`) compatible with `river` (`learn_one` / `transform_one` / `anomaly_score_one`) and NumPy.

## Install

```bash
pip install git+https://github.com/ruitrg/river-robust-pca.git
```

## Usage

```python
from river_robust_pca import RobustStreamingPCA

pca = RobustStreamingPCA(n_components=5, shadow_dim=3, forgetting=0.992)

for x in stream:  # dict[str, float]
    score = pca.anomaly_score_one(x)
    pca.learn_one(x)
    z = pca.transform_one(x)
```

NumPy interface:
```python
pca.learn_many(X)
Z = pca.transform_many(X)
U = pca.components_  # (d, n_components)
```

## Benchmark

1024-d real embedding domain-drift streams (`T = 1000`, abrupt shift at `t = 500`, `k = 5`, `10%` `25x` norm outliers, 3 seeds). Metric: `1 - ||U^T V_true||_F^2 / k` (lower is better).

| Stream | `GROUSE + Huber` | `PAST-RLS + Huber` | `Window-200 SVD` (`200*d` RAM) | `RobustStreamingPCA` (`8*d` RAM) |
| :--- | :---: | :---: | :---: | :---: |
| `Physics -> Econ` | `0.6238` | `0.3387` | `0.2339` | **`0.1844`** |
| `Math -> Biomed` | `0.5500` | `0.2531` | `0.1571` | **`0.1028`** |
| `CS -> Philosophy` (held-out) | `-` | `0.2753` | `0.2289` | **`0.1487`** |

## Tests

```bash
pytest -v
```
