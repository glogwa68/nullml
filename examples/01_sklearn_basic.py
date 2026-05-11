# Audit a RandomForestClassifier on breast_cancer — expects STRONG verdict.
from __future__ import annotations

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from nullml import audit

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
report = audit(model, X_tr, y_tr, X_te, y_te, n_shuffles=30, metric="auto", n_jobs=-1)

print(report.summary())
report.to_html("report.html")
print("HTML report written to report.html")
