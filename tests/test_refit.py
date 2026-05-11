from __future__ import annotations

import numpy as np
import pytest

from nullml.refit import auto_refit


def test_auto_refit_sklearn(simple_classifier, binary_signal_data):
    X_train, y_train, X_test, y_test = binary_signal_data
    simple_classifier.fit(X_train, y_train)

    rng = np.random.RandomState(0)
    y_shuffled = rng.permutation(y_train)

    result = auto_refit(simple_classifier, X_train, y_shuffled, seed=1)

    assert hasattr(result, "predict"), "auto_refit must return a model with .predict"
    preds = result.predict(X_test)
    assert preds.shape == y_test.shape


def test_auto_refit_unsupported_model_raises():
    class RandomObject:
        pass

    obj = RandomObject()
    X = np.array([[1, 2], [3, 4]])
    y = np.array([0, 1])

    with pytest.raises(TypeError, match="No refit strategy found"):
        auto_refit(obj, X, y)


def test_auto_refit_with_custom_fn(binary_signal_data):
    from sklearn.linear_model import LogisticRegression

    X_train, y_train, X_test, y_test = binary_signal_data
    clf = LogisticRegression(max_iter=200, solver="lbfgs", random_state=0)
    clf.fit(X_train, y_train)

    fitted = []

    def custom_refit(model, X, y):
        model.fit(X, y)
        fitted.append(True)

    from nullml.core import audit
    report = audit(
        clf, X_train, y_train, X_test, y_test,
        n_shuffles=5, seed=0, n_jobs=1,
        refit_fn=custom_refit,
    )
    assert len(fitted) == 5
    assert report.n_shuffles == 5
