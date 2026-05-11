from __future__ import annotations

from typing import Any, Callable

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


class TorchStrategy:
    """
    Refit strategy for PyTorch nn.Module models.

    PyTorch has no built-in .fit() convention. Two paths are supported:

    1. Attach a ``_nullml_train_step(model, X, y, seed)`` callable to the model.
       auto_refit() will call it automatically.

    2. Pass ``refit_fn=`` to ``audit()``. The audit layer is responsible for
       injecting that function before dispatching here (out of scope for this module).

    For simple classifiers/regressors, use the ``make_simple_classifier_refit``
    factory to generate a compatible train loop without boilerplate.
    """

    name = "torch"

    def detect(self, model: Any) -> bool:
        if _TORCH_AVAILABLE:
            return isinstance(model, nn.Module)
        for cls in type(model).__mro__:
            if cls.__module__.startswith("torch.nn"):
                return True
        return False

    def refit(self, model: Any, X: Any, y: Any, seed: int = 0) -> Any:
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "torch is not installed. Install it with: pip install torch"
            )

        train_step = getattr(model, "_nullml_train_step", None)
        if callable(train_step):
            return train_step(model, X, y, seed)

        raise NotImplementedError(
            "PyTorch models require a custom refit_fn. "
            "Pass it to audit(refit_fn=...) or attach a "
            "`_nullml_train_step(model, X, y, seed)` method."
        )


def make_simple_classifier_refit(
    loss_fn: Any,
    optimizer_cls: Any,
    n_epochs: int = 10,
    batch_size: int = 32,
    device: str = "cpu",
) -> Callable[[Any, Any, Any, int], Any]:
    """
    Factory that returns a refit_fn suitable for simple Linear/MLP models.

    Usage::

        refit_fn = make_simple_classifier_refit(
            loss_fn=torch.nn.CrossEntropyLoss(),
            optimizer_cls=torch.optim.Adam,
        )
        model._nullml_train_step = refit_fn
    """

    def _refit(model: Any, X: Any, y: Any, seed: int = 0) -> Any:
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "torch is not installed. Install it with: pip install torch"
            )

        import torch as _torch

        _torch.manual_seed(seed)
        model = model.to(device)
        model.train()

        X_t = X if isinstance(X, _torch.Tensor) else _torch.tensor(X, dtype=_torch.float32)
        y_t = y if isinstance(y, _torch.Tensor) else _torch.tensor(y)
        X_t, y_t = X_t.to(device), y_t.to(device)

        optimizer = optimizer_cls(model.parameters())
        n_samples = X_t.shape[0]

        for _ in range(n_epochs):
            perm = _torch.randperm(n_samples)
            X_t, y_t = X_t[perm], y_t[perm]

            for start in range(0, n_samples, batch_size):
                xb = X_t[start: start + batch_size]
                yb = y_t[start: start + batch_size]

                optimizer.zero_grad()
                preds = model(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                optimizer.step()

        model.eval()
        return model

    return _refit
