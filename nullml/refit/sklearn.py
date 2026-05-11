from __future__ import annotations

import copy
from typing import Any


class SklearnStrategy:
    name = "sklearn"

    def detect(self, model: Any) -> bool:
        return hasattr(model, "fit") and hasattr(model, "predict")

    def refit(self, model: Any, X: Any, y: Any, seed: int = 0) -> Any:
        try:
            from sklearn.base import clone
            cloned = clone(model)
        except Exception:
            cloned = copy.deepcopy(model)

        if hasattr(cloned, "random_state"):
            cloned.random_state = seed

        cloned.fit(X, y)
        return cloned
