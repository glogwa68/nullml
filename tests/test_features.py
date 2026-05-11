from __future__ import annotations

import numpy as np
import pytest

from nullml.core import audit_features, FeatureAudit


def test_audit_features_finds_important_feature(trained_classifier, binary_signal_data):
    X_train, y_train, X_test, y_test = binary_signal_data
    results = audit_features(
        trained_classifier, X_train, y_train,
        n_shuffles=10, seed=0, n_jobs=1,
    )
    assert len(results) == 5
    assert all(isinstance(fa, FeatureAudit) for fa in results)
    top_feature = results[0].feature
    assert top_feature == "feature_0", (
        f"Expected feature_0 to have highest z-score, got {top_feature}. "
        f"z-scores: {[(fa.feature, fa.z_score) for fa in results]}"
    )


def test_audit_features_handles_pandas_input(trained_classifier, binary_signal_data):
    pd = pytest.importorskip("pandas")
    X_train, y_train, X_test, y_test = binary_signal_data
    cols = [f"col_{i}" for i in range(X_train.shape[1])]
    df = pd.DataFrame(X_train, columns=cols)

    results = audit_features(
        trained_classifier, df, y_train,
        n_shuffles=5, seed=0, n_jobs=1,
    )
    assert len(results) == len(cols)
    feature_names = {fa.feature for fa in results}
    assert feature_names == set(cols)


def test_audit_features_sorted_by_z_score(trained_classifier, binary_signal_data):
    X_train, y_train, _, _ = binary_signal_data
    results = audit_features(
        trained_classifier, X_train, y_train,
        n_shuffles=5, seed=0, n_jobs=1,
    )
    z_scores = [fa.z_score for fa in results]
    assert z_scores == sorted(z_scores, reverse=True)
