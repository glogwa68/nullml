from __future__ import annotations

import pytest
from pathlib import Path
from typer.testing import CliRunner

from nullml.cli import app

runner = CliRunner()


def test_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "null-hypothesis" in result.output.lower() or "shuffle" in result.output.lower()


def test_audit_help():
    result = runner.invoke(app, ["audit", "--help"])
    assert result.exit_code == 0
    assert "--train" in result.output
    assert "--test" in result.output
    assert "--target" in result.output


def test_check_help():
    result = runner.invoke(app, ["check", "--help"])
    assert result.exit_code == 0
    assert "--min-z" in result.output


def test_leakage_help():
    result = runner.invoke(app, ["leakage", "--help"])
    assert result.exit_code == 0
    assert "--target" in result.output


def _save_fixtures(tmp_path, trained_classifier, binary_signal_data):
    import joblib
    import pandas as pd
    import numpy as np

    X_train, y_train, X_test, y_test = binary_signal_data

    model_path = tmp_path / "model.joblib"
    joblib.dump(trained_classifier, model_path)

    train_df = pd.DataFrame(X_train, columns=[f"f{i}" for i in range(X_train.shape[1])])
    train_df["target"] = y_train
    train_csv = tmp_path / "train.csv"
    train_df.to_csv(train_csv, index=False)

    test_df = pd.DataFrame(X_test, columns=[f"f{i}" for i in range(X_test.shape[1])])
    test_df["target"] = y_test
    test_csv = tmp_path / "test.csv"
    test_df.to_csv(test_csv, index=False)

    return model_path, train_csv, test_csv


def test_audit_writes_report(tmp_path, trained_classifier, binary_signal_data):
    model_path, train_csv, test_csv = _save_fixtures(tmp_path, trained_classifier, binary_signal_data)
    report_path = tmp_path / "out.html"

    result = runner.invoke(app, [
        "audit",
        str(model_path),
        "--train", str(train_csv),
        "--test", str(test_csv),
        "--target", "target",
        "--shuffles", "5",
        "--output", str(report_path),
        "--seed", "0",
    ])

    assert result.exit_code == 0, f"CLI failed: {result.output}\n{result.exception}"
    assert report_path.exists(), "HTML report not created"
    content = report_path.read_text(encoding="utf-8")
    assert "verdict" in content.lower()


def test_check_exit_0_strong_signal(tmp_path, trained_classifier, binary_signal_data):
    model_path, train_csv, test_csv = _save_fixtures(tmp_path, trained_classifier, binary_signal_data)

    result = runner.invoke(app, [
        "check",
        str(model_path),
        "--train", str(train_csv),
        "--test", str(test_csv),
        "--target", "target",
        "--shuffles", "5",
        "--min-z", "2.0",
    ])

    assert result.exit_code == 0, f"Expected pass (exit 0): {result.output}"
    assert "PASS" in result.output


def test_check_exit_1_noise(tmp_path, binary_noise_data):
    import joblib
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    X_train, y_train, X_test, y_test = binary_noise_data
    clf = LogisticRegression(max_iter=200, solver="lbfgs", random_state=42)
    clf.fit(X_train, y_train)

    model_path = tmp_path / "noise_model.joblib"
    joblib.dump(clf, model_path)

    train_df = pd.DataFrame(X_train, columns=[f"f{i}" for i in range(X_train.shape[1])])
    train_df["target"] = y_train
    train_csv = tmp_path / "train_noise.csv"
    train_df.to_csv(train_csv, index=False)

    test_df = pd.DataFrame(X_test, columns=[f"f{i}" for i in range(X_test.shape[1])])
    test_df["target"] = y_test
    test_csv = tmp_path / "test_noise.csv"
    test_df.to_csv(test_csv, index=False)

    result = runner.invoke(app, [
        "check",
        str(model_path),
        "--train", str(train_csv),
        "--test", str(test_csv),
        "--target", "target",
        "--shuffles", "5",
        "--min-z", "10.0",
    ])

    assert result.exit_code == 1, f"Expected fail (exit 1): {result.output}"
    assert "FAIL" in result.output


def test_leakage_command(tmp_path, tabular_with_leak_df):
    import pandas as pd

    data_path = tmp_path / "data.csv"
    tabular_with_leak_df.to_csv(data_path, index=False)
    report_path = tmp_path / "leak_report.html"

    result = runner.invoke(app, [
        "leakage",
        str(data_path),
        "--target", "target",
        "--output", str(report_path),
    ])

    assert result.exit_code == 0, f"Leakage CLI failed: {result.output}\n{result.exception}"
    assert report_path.exists()


def test_audit_quiet_flag(tmp_path, trained_classifier, binary_signal_data):
    model_path, train_csv, test_csv = _save_fixtures(tmp_path, trained_classifier, binary_signal_data)
    report_path = tmp_path / "quiet_report.html"

    result = runner.invoke(app, [
        "audit",
        str(model_path),
        "--train", str(train_csv),
        "--test", str(test_csv),
        "--target", "target",
        "--shuffles", "5",
        "--output", str(report_path),
        "--quiet",
    ])

    assert result.exit_code == 0
    assert result.output.strip() == "" or "report.html" not in result.output.lower()
