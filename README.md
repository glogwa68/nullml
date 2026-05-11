# nullml

[![PyPI](https://img.shields.io/pypi/v/nullml)](https://pypi.org/project/nullml/)
[![Python](https://img.shields.io/pypi/pyversions/nullml)](https://pypi.org/project/nullml/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/glogwa68/nullml/ci.yml)](https://github.com/glogwa68/nullml/actions)

**Universal null-hypothesis shuffle-test for ML models — find out if your 94% accuracy is real or noise.**

---

> Every ML paper reports test accuracy. Almost none report whether that accuracy would still happen if you shuffled the labels. **nullml does.**

---

## The Problem

Every ML practitioner has shipped a model that was "too good". The typical post-mortem reveals one of three culprits: a leaky feature that encoded the label, a benchmark with structural overlap between train and test splits, or a dataset too small for the model class — where the model simply memorized noise.

The problem is systemic:

- The replication crisis has reached machine learning. Roughly 50% of published ML results do not replicate under independent data collection or minor pipeline variation.
- Foundation models claim X% on benchmark Y, but benchmark Y often has structural leakage: test examples seen during pre-training, format-matching shortcuts, or label distributions that differ from real deployment.
- Permutation feature importance and SHAP values are reported routinely without a null baseline. Without knowing what a random-signal permutation importance looks like on your dataset, a reported importance of 0.03 is meaningless.

The shuffle test is the minimal sanity check: re-train the model K times with randomly permuted labels, then ask whether the real performance is statistically distinguishable from the resulting null distribution. If it is not, your model has learned nothing beyond dataset structure.

`nullml` automates this check for any model, any framework, any metric.

---

## The Solution

`nullml.audit(model, ...)` re-trains the model K times (default: 30) with shuffled labels, measures the chosen metric on each run, and computes a z-score of the real performance against the null distribution.

```
z = (real_score - shuffled_mean) / shuffled_std

STRONG  if z > 5  → real performance is clearly beyond null
WEAK    if z > 2  → statistically significant but borderline
NOISE   if z <= 2 → could happen by chance
```

The result is a structured `AuditReport` with `.summary()`, `.to_html()`, and direct access to the raw null distribution.

**Supported frameworks out of the box:**

- scikit-learn (any `fit`/`predict` estimator)
- XGBoost (`XGBClassifier`, `XGBRegressor`)
- PyTorch (via custom `refit_fn`)
- HuggingFace Transformers (via `refit_fn`)

---

## Install

```bash
pip install nullml                # core (numpy, scikit-learn, joblib)
pip install nullml[xgboost]       # + XGBoost support
pip install nullml[torch]         # + PyTorch support
pip install nullml[hf]            # + HuggingFace support
pip install nullml[all]           # everything
```

Requires Python 3.9+.

---

## Quick Start

### 1. Real signal — STRONG verdict

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from nullml import audit

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
report = audit(model, X_tr, y_tr, X_te, y_te, n_shuffles=30)

print(report.summary())
# Real score:     0.956
# Shuffled mean:  0.614 ± 0.031
# z-score:        11.03  ←  STRONG
# (real signal beyond null distribution)
```

### 2. Pure noise — NOISE verdict

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from nullml import audit

rng = np.random.default_rng(0)
X = rng.standard_normal((200, 50))
y = rng.integers(0, 2, 200)          # pure noise labels

model = DecisionTreeClassifier(max_depth=2)
report = audit(model, X, y, X, y, n_shuffles=30)

print(report.summary())
# Real score:     0.510
# Shuffled mean:  0.507 ± 0.034
# z-score:         0.09  ←  NOISE
```

### 3. Leakage — flagged before you waste time training

```python
import numpy as np
import pandas as pd
from nullml import leakage_scan

rng = np.random.default_rng(1)
X = pd.DataFrame({
    "noise_a": rng.standard_normal(500),
    "noise_b": rng.standard_normal(500),
    "secret":  rng.integers(0, 2, 500).astype(float),  # equals the label
})
y = X["secret"].values.astype(int)

scan = leakage_scan(X, y)
print("Suspected leaks:", scan.leakage_suspects)
# Suspected leaks: ['secret']
```

---

## CLI Usage

```bash
# Full audit with HTML report
nullml audit model.pkl --train=train.csv --test=test.csv --target=y

# CI gate: exit 1 if model fails shuffle test
nullml check model.pkl --train=train.csv --test=test.csv --target=y --min-z=2.0

# Scan dataset for leaky features before training
nullml leakage data.csv --target=y
```

The `check` subcommand is designed to be dropped into a CI pipeline. It returns exit code 0 on STRONG or WEAK and exit code 1 on NOISE, allowing deployment gates to block models that do not demonstrate real signal.

---

## Killer Features

**Universal model audit** — works with scikit-learn, XGBoost, PyTorch, and HuggingFace via duck-typing detection and an extensible refit registry. If your framework exposes a `fit` method, it works automatically. For everything else, pass a `refit_fn`.

**Leakage detector** — `leakage_scan(X, y)` flags individual features whose correlation with the target is so high (z > 15 against a permutation baseline) that they are almost certainly encoding the label directly.

**Benchmark leak warning** — when the shuffled-label null distribution itself scores suspiciously high, `nullml` raises a `BenchmarkLeakWarning`. This detects structural leakage in the dataset or benchmark, not just in the model.

**Feature importance with null baseline** — `audit_features(model, X, y)` computes permutation feature importance for each feature and benchmarks it against the null distribution. You learn not only which features matter, but which importances are above the noise floor.

**CI mode** — `nullml check` exits 1 on NOISE, making it trivial to block models that fail the shuffle test from reaching production.

**Parallel** — all shuffle runs use a `joblib` backend. Pass `n_jobs=-1` to use all available cores. A 30-shuffle audit on a fast sklearn model typically completes in under 10 seconds.

---

## Use Cases

| Use case | What nullml tells you |
|---|---|
| New model trained | Is the 94% accuracy real or could random labels achieve it? |
| New dataset / benchmark | Does any baseline beat random? Is there leakage? |
| Foundation model fine-tuning | Does fine-tuning extract real signal beyond the base model? |
| Pre-deployment audit | Should this model go to production? |
| Reviewing a paper | Did authors verify their claims survive a shuffle test? |

---

## How the Verdict Works

```
z = (real_score - shuffled_mean) / shuffled_std

STRONG  if z > 5  → real performance is clearly beyond null
WEAK    if z > 2  → statistically significant but borderline
NOISE   if z <= 2 → could happen by chance
```

The thresholds are intentionally conservative. A z-score of 2.0 corresponds to a two-sided p-value of roughly 0.05, which is already a low bar for claiming a model has learned something. The STRONG threshold at z = 5 requires the real score to be five standard deviations above the shuffled mean — a level that is vanishingly unlikely to occur by chance, even after 30 shuffle trials.

Raw null-distribution scores are available at `report.null_scores` for custom threshold analysis.

---

## Extending to Your Framework

For any framework not covered by the built-in adapters, pass a `refit_fn` callable:

```python
def my_refit(model, X, y, seed):
    """Return a new trained instance. Must not modify the original model."""
    import copy
    m = copy.deepcopy(model)
    m.fit(X, y)
    return m

report = audit(model, X_tr, y_tr, X_te, y_te, refit_fn=my_refit)
```

### PyTorch custom training loop

```python
import copy
import torch
import torch.nn as nn

def my_torch_refit(model, X, y, seed):
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    optimizer = torch.optim.Adam(m.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    for _ in range(20):
        optimizer.zero_grad()
        loss = criterion(m(X_t), y_t)
        loss.backward()
        optimizer.step()
    return m

report = audit(model, X_tr, y_tr, X_te, y_te, refit_fn=my_torch_refit)
```

The `refit_fn` signature is always `(model, X, y, seed) -> trained_model`. It receives the shuffled labels and a per-run seed for reproducibility. It must return a fresh trained instance and must not mutate the original model.

---

## Comparison

| | nullml | sklearn permutation_test_score | DeepChecks | MLflow |
|---|:-:|:-:|:-:|:-:|
| Cross-framework (sklearn/xgb/torch/hf) | ✅ | ❌ | ⚠ | ⚠ |
| Z-score verdict | ✅ | ⚠ | ❌ | ❌ |
| Benchmark leak detection | ✅ | ❌ | ❌ | ❌ |
| Feature importance with null baseline | ✅ | ❌ | ❌ | ❌ |
| CI mode (exit code) | ✅ | ❌ | ❌ | ❌ |
| HTML report | ✅ | ❌ | ✅ | ⚠ |

`sklearn.model_selection.permutation_test_score` is the closest prior art. It is limited to sklearn estimators, does not emit a z-score verdict, does not detect benchmark leakage, and has no CLI integration.

---

## Roadmap

- **v0.2** — HuggingFace Hub direct integration (`nullml audit-hub openai/whisper-large-v3`)
- **v0.3** — Distributed shuffles via Ray for large models
- **v0.4** — Benchmark database: cumulative public audit of common datasets (CIFAR-10, GLUE, etc.)

---

## Related Projects

- **nullbic** — inspiration for this project. Null-hypothesis testing for BIC scores in statistical models. [github.com/glogwa68/nullbic](https://github.com/glogwa68/nullbic)
- **honest-eda** — sister project. Null-hypothesis baseline for exploratory data analysis statistics. [github.com/glogwa68/honest-eda](https://github.com/glogwa68/honest-eda)

---

## License

MIT. See [LICENSE](LICENSE).
