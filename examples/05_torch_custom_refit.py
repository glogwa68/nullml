# PyTorch MLP audited via custom refit_fn — demonstrates the extension pattern.
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ImportError:
    raise SystemExit(
        "PyTorch is not installed. Run: pip install nullml[torch]"
    )

import copy

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from nullml import audit


class MLP(nn.Module):
    def __init__(self, in_features: int, n_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def my_torch_refit(
    model: MLP,
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> MLP:
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    m.train()
    optimizer = torch.optim.Adam(m.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    for _ in range(30):
        optimizer.zero_grad()
        loss = criterion(m(X_t), y_t)
        loss.backward()
        optimizer.step()
    return m


def torch_predict(model: MLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        return logits.argmax(dim=1).numpy()


X_raw, y = load_breast_cancer(return_X_y=True)
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

model = MLP(in_features=X.shape[1], n_classes=2)

report = audit(
    model,
    X_tr,
    y_tr,
    X_te,
    y_te,
    n_shuffles=30,
    metric="accuracy",
    refit_fn=my_torch_refit,
    predict_fn=torch_predict,
    n_jobs=1,
)

print(report.summary())
