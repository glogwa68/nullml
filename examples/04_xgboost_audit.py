# Audit an XGBClassifier — same API as sklearn, auto-refit detected.
from __future__ import annotations

try:
    import xgboost as xgb
except ImportError:
    raise SystemExit(
        "XGBoost is not installed. Run: pip install nullml[xgboost]"
    )

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from nullml import audit

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBClassifier(
    n_estimators=100,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    verbosity=0,
)
report = audit(model, X_tr, y_tr, X_te, y_te, n_shuffles=30, n_jobs=-1)

print(report.summary())
