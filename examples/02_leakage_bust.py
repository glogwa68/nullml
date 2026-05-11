# Synthetic dataset with a label-leaking feature — demonstrates audit + leakage_scan.
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from nullml import audit, leakage_scan

rng = np.random.default_rng(0)
n = 600

X = pd.DataFrame(
    {
        "noise_a": rng.standard_normal(n),
        "noise_b": rng.standard_normal(n),
        "noise_c": rng.standard_normal(n),
        "secret": rng.integers(0, 2, n).astype(float),
    }
)
y = X["secret"].values.astype(int)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=1)

model = GradientBoostingClassifier(n_estimators=50, random_state=1)
report = audit(model, X_tr, y_tr, X_te, y_te, n_shuffles=30, n_jobs=-1)

print(report.summary())

if report.benchmark_leak_warning:
    print(
        "WARNING: even shuffled-label models score high — the dataset itself may be leaky."
    )

scan = leakage_scan(X, y)
for feat in scan.leakage_suspects:
    z = scan.z_scores[feat]
    print(f"Bust detected! Feature `{feat}` is probably a leak (z={z:.1f})")
