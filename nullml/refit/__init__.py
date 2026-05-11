from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from nullml.refit.registry import get_strategies, register as register_refit


@runtime_checkable
class RefitStrategy(Protocol):
    name: str

    def detect(self, model: Any) -> bool:
        ...

    def refit(self, model: Any, X: Any, y: Any, seed: int = 0) -> Any:
        ...


def auto_refit(model: Any, X: Any, y: Any, *, seed: int = 0) -> Any:
    for strategy in get_strategies():
        if strategy.detect(model):
            return strategy.refit(model, X, y, seed)
    raise TypeError(
        f"No refit strategy found for model of type {type(model).__name__}. "
        "Register a custom strategy with register_refit()."
    )


def _bootstrap_default_strategies() -> None:
    try:
        from nullml.refit.huggingface import HuggingFaceStrategy
        register_refit(HuggingFaceStrategy())
    except Exception:
        pass

    try:
        from nullml.refit.xgboost import XGBoostStrategy
        register_refit(XGBoostStrategy())
    except Exception:
        pass

    try:
        from nullml.refit.torch import TorchStrategy
        register_refit(TorchStrategy())
    except Exception:
        pass

    try:
        from nullml.refit.sklearn import SklearnStrategy
        register_refit(SklearnStrategy())
    except Exception:
        pass


_bootstrap_default_strategies()

__all__ = ["auto_refit", "register_refit", "RefitStrategy"]
