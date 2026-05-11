from __future__ import annotations

import numpy as np
import pytest

from nullml.metrics import TaskType, detect_task, detect_metric


def test_detect_task_binary():
    y = np.array([0, 1, 0, 1, 1, 0])
    assert detect_task(y) == TaskType.CLASSIFICATION_BINARY


def test_detect_task_multiclass():
    y = np.array([0, 1, 2, 0, 1, 2, 3], dtype=int)
    assert detect_task(y) == TaskType.CLASSIFICATION_MULTI


def test_detect_task_regression():
    rng = np.random.RandomState(0)
    y = rng.randn(100)
    assert detect_task(y) == TaskType.REGRESSION


def test_detect_metric_auto_binary():
    y = np.array([0, 1, 0, 1, 0, 1])
    m = detect_metric(y, "auto")
    assert m.name == "accuracy"
    assert m.higher_is_better is True


def test_detect_metric_explicit_f1():
    y = np.array([0, 1, 0, 1])
    m = detect_metric(y, "f1")
    assert m.name == "f1"
    assert m.higher_is_better is True


def test_detect_metric_regression():
    rng = np.random.RandomState(0)
    y = rng.randn(100)
    m = detect_metric(y, "auto")
    assert m.name == "r2"
    assert m.higher_is_better is True


def test_detect_metric_explicit_r2():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = detect_metric(y, "r2")
    assert m.name == "r2"


def test_detect_metric_unknown_raises():
    y = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="Unknown metric"):
        detect_metric(y, "nonexistent_metric_xyz")


def test_detect_metric_accuracy_explicit():
    y = np.array([0, 1, 0, 1])
    m = detect_metric(y, "accuracy")
    assert m.name == "accuracy"


def test_metric_func_accuracy():
    y = np.array([0, 1, 0, 1, 1])
    m = detect_metric(y, "accuracy")
    score = m.func(y, y)
    assert score == pytest.approx(1.0)


def test_metric_func_r2():
    rng = np.random.RandomState(0)
    y = rng.randn(50)
    m = detect_metric(y, "r2")
    score = m.func(y, y)
    assert score == pytest.approx(1.0)
