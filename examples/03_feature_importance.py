# Feature importance with null baseline — only X[:,0] and X[:,1] carry real signal.
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from nullml import audit_features

rng = np.random.default_rng(42)
n, p = 800, 10

signal = rng.standard_normal((n, 2))
noise = rng.standard_normal((n, p - 2))
X = np.hstack([signal, noise])
y = (signal[:, 0] + 0.8 * signal[:, 1] > 0).astype(int)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_tr, y_tr)

results = audit_features(model, X_te, y_te, n_shuffles=30, n_jobs=-1)

print(f"{'Feature':<12} {'Importance':>12} {'z-score':>10} {'Verdict':>8}")
print("-" * 46)
for r in sorted(results, key=lambda x: x.z_score, reverse=True):
    print(
        f"X[:,{r.feature_index}]     {r.importance:>12.4f} {r.z_score:>10.2f} {r.verdict:>8}"
    )
