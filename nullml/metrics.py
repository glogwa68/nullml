from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)


class TaskType(Enum):
    CLASSIFICATION_BINARY = "binary"
    CLASSIFICATION_MULTI = "multiclass"
    REGRESSION = "regression"


@dataclass
class Metric:
    name: str
    func: Callable[[np.ndarray, np.ndarray], float]
    higher_is_better: bool
    random_baseline_value: Callable[[np.ndarray], float]


def detect_task(y: np.ndarray) -> TaskType:
    y = np.asarray(y)
    unique = np.unique(y)
    n_unique = len(unique)
    if n_unique == 2:
        return TaskType.CLASSIFICATION_BINARY
    if n_unique <= 50 and np.issubdtype(y.dtype, np.integer):
        return TaskType.CLASSIFICATION_MULTI
    return TaskType.REGRESSION


def _make_accuracy_metric(task: TaskType) -> Metric:
    from sklearn.metrics import accuracy_score

    if task == TaskType.CLASSIFICATION_BINARY:
        def random_baseline(y: np.ndarray) -> float:
            p = float(np.mean(y))
            return max(p, 1.0 - p)
    else:
        def random_baseline(y: np.ndarray) -> float:
            _, counts = np.unique(y, return_counts=True)
            return float(counts.max() / counts.sum())

    return Metric(
        name="accuracy",
        func=lambda y_true, y_pred: accuracy_score(y_true, y_pred),
        higher_is_better=True,
        random_baseline_value=random_baseline,
    )


def _make_f1_metric() -> Metric:
    from sklearn.metrics import f1_score

    return Metric(
        name="f1",
        func=lambda y_true, y_pred: f1_score(y_true, y_pred, average="weighted", zero_division=0),
        higher_is_better=True,
        random_baseline_value=lambda y: 0.5,
    )


def _make_roc_auc_metric() -> Metric:
    from sklearn.metrics import roc_auc_score

    return Metric(
        name="roc_auc",
        func=lambda y_true, y_pred: roc_auc_score(y_true, y_pred),
        higher_is_better=True,
        random_baseline_value=lambda y: 0.5,
    )


def _make_r2_metric() -> Metric:
    from sklearn.metrics import r2_score

    return Metric(
        name="r2",
        func=lambda y_true, y_pred: r2_score(y_true, y_pred),
        higher_is_better=True,
        random_baseline_value=lambda y: 0.0,
    )


def _make_mse_metric() -> Metric:
    from sklearn.metrics import mean_squared_error

    return Metric(
        name="mse",
        func=lambda y_true, y_pred: mean_squared_error(y_true, y_pred),
        higher_is_better=False,
        random_baseline_value=lambda y: float(np.var(y)),
    )


def _make_neg_mse_metric() -> Metric:
    from sklearn.metrics import mean_squared_error

    return Metric(
        name="neg_mse",
        func=lambda y_true, y_pred: -mean_squared_error(y_true, y_pred),
        higher_is_better=True,
        random_baseline_value=lambda y: -float(np.var(y)),
    )


def _make_mae_metric() -> Metric:
    from sklearn.metrics import mean_absolute_error

    return Metric(
        name="mae",
        func=lambda y_true, y_pred: mean_absolute_error(y_true, y_pred),
        higher_is_better=False,
        random_baseline_value=lambda y: float(np.mean(np.abs(y - np.median(y)))),
    )


_NAMED_METRICS: dict[str, Callable[[], Metric]] = {
    "f1": _make_f1_metric,
    "roc_auc": _make_roc_auc_metric,
    "r2": _make_r2_metric,
    "mse": _make_mse_metric,
    "neg_mse": _make_neg_mse_metric,
    "mae": _make_mae_metric,
}


def detect_metric(y: np.ndarray, name: str = "auto") -> Metric:
    y = np.asarray(y)
    if name != "auto":
        if name == "accuracy":
            task = detect_task(y)
            return _make_accuracy_metric(task)
        if name in _NAMED_METRICS:
            return _NAMED_METRICS[name]()
        raise ValueError(f"Unknown metric name: {name!r}. Supported: auto, accuracy, f1, roc_auc, r2, mse, neg_mse, mae")

    task = detect_task(y)
    if task in (TaskType.CLASSIFICATION_BINARY, TaskType.CLASSIFICATION_MULTI):
        return _make_accuracy_metric(task)
    return _make_r2_metric()
