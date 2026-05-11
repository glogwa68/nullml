from __future__ import annotations

import numpy as np
import pytest

from nullml.core import leakage_scan, LeakageScanResult


def test_leakage_scan_detects_leak(tabular_with_leak_df):
    df = tabular_with_leak_df
    X = df.drop(columns=["target"])
    y = df["target"]

    result = leakage_scan(X, y, seed=0, n_jobs=1)

    assert isinstance(result, LeakageScanResult)
    assert result.n_features_scanned > 0
    assert "leak" in result.leakage_suspects, (
        f"Expected 'leak' in suspects, got: {result.leakage_suspects}. "
        f"Feature z-scores: {[(f.feature, f.z_score) for f in result.features]}"
    )


def test_leakage_scan_clean_data():
    rng = np.random.RandomState(42)
    n = 200
    X = rng.randn(n, 4)
    y = rng.randint(0, 2, size=n)

    import pandas as pd
    df_X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(4)])
    result = leakage_scan(df_X, y, seed=0, n_jobs=1)

    assert isinstance(result, LeakageScanResult)
    assert result.leakage_suspects == [], (
        f"Clean data should have no suspects, got: {result.leakage_suspects}"
    )


def test_leakage_scan_returns_sorted_by_z():
    rng = np.random.RandomState(42)
    X = rng.randn(200, 5)
    y = (X[:, 0] > 0.0).astype(int)

    import pandas as pd
    df_X = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    result = leakage_scan(df_X, y, seed=0, n_jobs=1)

    z_scores = [fa.z_score for fa in result.features]
    assert z_scores == sorted(z_scores, reverse=True)
