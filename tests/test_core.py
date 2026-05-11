from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

import nullml
from nullml.core import audit, AuditReport


def test_audit_strong_signal(trained_classifier, binary_signal_data):
    X_train, y_train, X_test, y_test = binary_signal_data
    report = audit(
        trained_classifier, X_train, y_train, X_test, y_test,
        n_shuffles=20, seed=0, n_jobs=1,
    )
    assert report.verdict == "STRONG"
    assert report.real_score > report.shuffled_mean + 3 * report.shuffled_std


def test_audit_noise(simple_classifier, binary_noise_data):
    X_train, y_train, X_test, y_test = binary_noise_data
    simple_classifier.fit(X_train, y_train)
    report = audit(
        simple_classifier, X_train, y_train, X_test, y_test,
        n_shuffles=10, seed=0, n_jobs=1,
    )
    assert report.verdict in ("NOISE", "WEAK")


def test_audit_regression(simple_regressor, regression_signal_data):
    X_train, y_train, X_test, y_test = regression_signal_data
    simple_regressor.fit(X_train, y_train)
    report = audit(
        simple_regressor, X_train, y_train, X_test, y_test,
        n_shuffles=30, metric="r2", seed=0, n_jobs=1,
    )
    assert report.verdict == "STRONG"
    assert report.metric_name == "r2"


def test_audit_benchmark_leak_warning(binary_leak_data):
    from sklearn.linear_model import LogisticRegression

    X_train, y_train, X_test, y_test = binary_leak_data
    clf = LogisticRegression(max_iter=200, solver="lbfgs", random_state=0)
    clf.fit(X_train, y_train)
    report = audit(
        clf, X_train, y_train, X_test, y_test,
        n_shuffles=10, seed=0, n_jobs=1,
    )
    assert isinstance(report.benchmark_leak_warning, bool)


def test_audit_report_is_real_signal(trained_classifier, binary_signal_data):
    X_train, y_train, X_test, y_test = binary_signal_data
    report = audit(
        trained_classifier, X_train, y_train, X_test, y_test,
        n_shuffles=10, seed=0, n_jobs=1,
    )
    assert report.is_real_signal() is True


def test_audit_report_summary_nonempty(trained_classifier, binary_signal_data):
    X_train, y_train, X_test, y_test = binary_signal_data
    report = audit(
        trained_classifier, X_train, y_train, X_test, y_test,
        n_shuffles=5, seed=0, n_jobs=1,
    )
    s = report.summary()
    assert isinstance(s, str)
    assert len(s) > 0
    assert "verdict" in s.lower()
