from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split


@pytest.fixture
def binary_signal_data():
    rng = np.random.RandomState(42)
    X = rng.randn(200, 5)
    y = (X[:, 0] > 0.0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    return X_train, y_train, X_test, y_test


@pytest.fixture
def binary_noise_data():
    rng = np.random.RandomState(42)
    X = rng.randn(200, 5)
    y = rng.randint(0, 2, size=200)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    return X_train, y_train, X_test, y_test


@pytest.fixture
def binary_leak_data():
    rng = np.random.RandomState(42)
    X = rng.randn(200, 5)
    y = (X[:, 0] > 0.0).astype(int)
    noise = rng.uniform(-0.01, 0.01, size=200)
    X[:, 0] = y + noise
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    return X_train, y_train, X_test, y_test


@pytest.fixture
def regression_signal_data():
    rng = np.random.RandomState(42)
    X = rng.randn(200, 5)
    y = 2.0 * X[:, 0] + rng.randn(200) * 0.3
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    return X_train, y_train, X_test, y_test


@pytest.fixture
def regression_noise_data():
    rng = np.random.RandomState(42)
    X = rng.randn(200, 5)
    y = rng.randn(200)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    return X_train, y_train, X_test, y_test


@pytest.fixture
def tabular_with_leak_df():
    import pandas as pd

    rng = np.random.RandomState(42)
    n = 200
    X = rng.randn(n, 4)
    y = (X[:, 0] > 0.0).astype(int)
    noise = rng.uniform(-0.02, 0.02, size=n)
    leak = y + noise

    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(4)])
    df["leak"] = leak
    df["target"] = y
    return df


@pytest.fixture
def simple_classifier():
    return LogisticRegression(max_iter=200, solver="lbfgs", random_state=42)


@pytest.fixture
def simple_regressor():
    return Ridge(alpha=1.0)


@pytest.fixture
def trained_classifier(simple_classifier, binary_signal_data):
    X_train, y_train, X_test, y_test = binary_signal_data
    simple_classifier.fit(X_train, y_train)
    return simple_classifier
