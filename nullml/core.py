from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .metrics import TaskType, detect_metric, detect_task
from .parallelism import run_shuffled

logger = logging.getLogger(__name__)


def _to_array(x) -> np.ndarray:
    try:
        import pandas as pd
        if isinstance(x, (pd.DataFrame, pd.Series)):
            return x.to_numpy()
    except ImportError:
        pass
    return np.asarray(x)


def _clone_model(model):
    try:
        from sklearn.base import clone
        return clone(model)
    except Exception:
        return copy.deepcopy(model)


@dataclass
class AuditReport:
    real_score: float
    shuffled_scores: list[float]
    shuffled_mean: float
    shuffled_std: float
    z_score: float
    verdict: str
    metric_name: str
    n_shuffles: int
    task_type: str
    benchmark_leak_warning: bool
    benchmark_leak_message: str | None

    def is_real_signal(self) -> bool:
        return self.verdict in ("STRONG", "WEAK")

    def summary(self) -> str:
        lines = [
            f"nullml AuditReport",
            f"  metric       : {self.metric_name}",
            f"  task         : {self.task_type}",
            f"  real score   : {self.real_score:.4f}",
            f"  shuffled mean: {self.shuffled_mean:.4f} ± {self.shuffled_std:.4f}",
            f"  z-score      : {self.z_score:.2f}",
            f"  verdict      : {self.verdict}",
        ]
        if self.benchmark_leak_warning:
            lines.append(f"  WARNING      : {self.benchmark_leak_message}")
        return "\n".join(lines)

    def to_html(self, path: str | Path) -> Path:
        from .report import render_html
        return render_html(self, path)


@dataclass
class FeatureAudit:
    feature: str
    real_importance: float
    shuffled_importances: list[float]
    shuffled_mean: float
    shuffled_std: float
    z_score: float
    verdict: str


@dataclass
class LeakageScanResult:
    features: list[FeatureAudit]
    leakage_suspects: list[str]
    n_features_scanned: int


def _compute_z(real: float, s_mean: float, s_std: float, higher_is_better: bool) -> float:
    if s_std == 0.0:
        return 0.0
    if higher_is_better:
        return (real - s_mean) / s_std
    return (s_mean - real) / s_std


def _verdict(z: float) -> str:
    if z > 5:
        return "STRONG"
    if z > 2:
        return "WEAK"
    return "NOISE"


def _benchmark_leak_check(
    shuffled_mean: float,
    task_type: TaskType,
    random_baseline: float,
) -> tuple[bool, str | None]:
    if task_type == TaskType.CLASSIFICATION_BINARY:
        if shuffled_mean > 0.65:
            msg = (
                f"Shuffled accuracy mean {shuffled_mean:.3f} > 0.65 for binary classification. "
                "Possible label leakage or class imbalance inflating null distribution."
            )
            return True, msg
    elif task_type == TaskType.CLASSIFICATION_MULTI:
        threshold = 1.5 * random_baseline
        if shuffled_mean > threshold:
            msg = (
                f"Shuffled accuracy mean {shuffled_mean:.3f} > 1.5 × random baseline {random_baseline:.3f}. "
                "Possible feature leakage in null distribution."
            )
            return True, msg
    elif task_type == TaskType.REGRESSION:
        if shuffled_mean > 0.2:
            msg = (
                f"Shuffled R² mean {shuffled_mean:.3f} > 0.2 for regression. "
                "Possible data leakage — null distribution should hover near 0."
            )
            return True, msg
    return False, None


def audit(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    *,
    n_shuffles: int = 30,
    metric: str = "auto",
    seed: int = 0,
    refit_fn: Callable | None = None,
    n_jobs: int = -1,
    refit_strategy: str = "auto",
) -> AuditReport:
    X_train = _to_array(X_train)
    X_test = _to_array(X_test)
    y_train = _to_array(y_train)
    y_test = _to_array(y_test)

    m = detect_metric(y_train, metric)
    task_type = detect_task(y_train)
    random_baseline = m.random_baseline_value(y_train)

    real_score = m.func(y_test, model.predict(X_test))

    def refit_one(seed_i: int) -> float:
        rng = np.random.RandomState(seed_i)
        y_shuffled = rng.permutation(y_train)
        model_copy = _clone_model(model)
        try:
            if refit_fn is not None:
                refit_fn(model_copy, X_train, y_shuffled)
            elif hasattr(model_copy, "fit"):
                model_copy.fit(X_train, y_shuffled)
            else:
                raise NotImplementedError(
                    "Model has no .fit() method. Provide refit_fn=lambda model, X, y: ..."
                )
            return m.func(y_test, model_copy.predict(X_test))
        except Exception as exc:
            logger.warning("refit failed for seed %d: %s", seed_i, exc)
            return float("nan")

    raw_scores = run_shuffled(refit_one, n_shuffles=n_shuffles, n_jobs=n_jobs, seed=seed)
    shuffled_scores = [s for s in raw_scores if not (isinstance(s, float) and np.isnan(s))]

    if not shuffled_scores:
        raise RuntimeError("All shuffle iterations failed. Check refit_fn or model compatibility.")

    s_arr = np.array(shuffled_scores, dtype=float)
    s_mean = float(s_arr.mean())
    s_std = float(s_arr.std(ddof=1)) if len(s_arr) > 1 else 0.0

    z = _compute_z(real_score, s_mean, s_std, m.higher_is_better)
    verdict = _verdict(z)

    leak_warn, leak_msg = _benchmark_leak_check(s_mean, task_type, random_baseline)

    return AuditReport(
        real_score=real_score,
        shuffled_scores=shuffled_scores,
        shuffled_mean=s_mean,
        shuffled_std=s_std,
        z_score=z,
        verdict=verdict,
        metric_name=m.name,
        n_shuffles=len(shuffled_scores),
        task_type=task_type.value,
        benchmark_leak_warning=leak_warn,
        benchmark_leak_message=leak_msg,
    )


def audit_features(
    model,
    X,
    y,
    *,
    n_shuffles: int = 30,
    metric: str = "auto",
    seed: int = 0,
    n_jobs: int = -1,
    feature_names: list[str] | None = None,
) -> list[FeatureAudit]:
    try:
        import pandas as pd
        if isinstance(X, pd.DataFrame) and feature_names is None:
            feature_names = list(X.columns)
    except ImportError:
        pass

    X_arr = _to_array(X)
    y_arr = _to_array(y)
    m = detect_metric(y_arr, metric)
    n_features = X_arr.shape[1]

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]

    base_score = m.func(y_arr, model.predict(X_arr))

    def permuted_score(X_data: np.ndarray, y_data: np.ndarray, feat_idx: int, rng_seed: int) -> float:
        X_perm = X_data.copy()
        rng = np.random.RandomState(rng_seed)
        X_perm[:, feat_idx] = rng.permutation(X_perm[:, feat_idx])
        return m.func(y_data, model.predict(X_perm))

    results: list[FeatureAudit] = []

    for i, fname in enumerate(feature_names):
        real_importance = base_score - permuted_score(X_arr, y_arr, i, seed)

        null_importances: list[float] = []
        for k in range(n_shuffles):
            rng_k = np.random.RandomState(seed + k + 1000)
            y_shuffled = rng_k.permutation(y_arr)
            null_base = m.func(y_shuffled, model.predict(X_arr))
            null_perm = permuted_score(X_arr, y_shuffled, i, seed + k + 2000)
            null_importances.append(null_base - null_perm)

        ni_arr = np.array(null_importances, dtype=float)
        ni_mean = float(ni_arr.mean())
        ni_std = float(ni_arr.std(ddof=1)) if len(ni_arr) > 1 else 0.0
        z = _compute_z(real_importance, ni_mean, ni_std, higher_is_better=True)

        results.append(FeatureAudit(
            feature=fname,
            real_importance=real_importance,
            shuffled_importances=null_importances,
            shuffled_mean=ni_mean,
            shuffled_std=ni_std,
            z_score=z,
            verdict=_verdict(z),
        ))

    results.sort(key=lambda fa: fa.z_score, reverse=True)
    return results


def leakage_scan(
    X,
    y,
    *,
    metric: str = "auto",
    n_jobs: int = -1,
    seed: int = 0,
) -> LeakageScanResult:
    try:
        import pandas as pd
        if isinstance(X, pd.DataFrame):
            feature_names = list(X.columns)
            X_arr = X.to_numpy()
        else:
            X_arr = np.asarray(X)
            feature_names = [f"feature_{i}" for i in range(X_arr.shape[1])]
    except ImportError:
        X_arr = np.asarray(X)
        feature_names = [f"feature_{i}" for i in range(X_arr.shape[1])]

    y_arr = _to_array(y)
    task_type = detect_task(y_arr)
    m = detect_metric(y_arr, metric)

    def _mini_model():
        if task_type in (TaskType.CLASSIFICATION_BINARY, TaskType.CLASSIFICATION_MULTI):
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(max_iter=200, solver="lbfgs")
        from sklearn.linear_model import Ridge
        return Ridge()

    feature_audits: list[FeatureAudit] = []

    for i, fname in enumerate(feature_names):
        xi = X_arr[:, i : i + 1]

        mini = _mini_model()
        try:
            mini.fit(xi, y_arr)
            real_score = m.func(y_arr, mini.predict(xi))
        except Exception as exc:
            logger.warning("leakage_scan: fit failed for feature %s: %s", fname, exc)
            continue

        null_scores: list[float] = []
        for k in range(30):
            rng = np.random.RandomState(seed + k)
            y_shuffled = rng.permutation(y_arr)
            mini_k = _mini_model()
            try:
                mini_k.fit(xi, y_shuffled)
                null_scores.append(m.func(y_shuffled, mini_k.predict(xi)))
            except Exception as exc:
                logger.warning("leakage_scan null iter %d feature %s: %s", k, fname, exc)

        if not null_scores:
            continue

        ns_arr = np.array(null_scores, dtype=float)
        ns_mean = float(ns_arr.mean())
        ns_std = float(ns_arr.std(ddof=1)) if len(ns_arr) > 1 else 0.0
        z = _compute_z(real_score, ns_mean, ns_std, m.higher_is_better)

        feature_audits.append(FeatureAudit(
            feature=fname,
            real_importance=real_score,
            shuffled_importances=null_scores,
            shuffled_mean=ns_mean,
            shuffled_std=ns_std,
            z_score=z,
            verdict=_verdict(z),
        ))

    feature_audits.sort(key=lambda fa: fa.z_score, reverse=True)
    suspects = [fa.feature for fa in feature_audits if fa.z_score > 15]

    return LeakageScanResult(
        features=feature_audits,
        leakage_suspects=suspects,
        n_features_scanned=len(feature_audits),
    )
