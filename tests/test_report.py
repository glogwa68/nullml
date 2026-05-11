from __future__ import annotations

import pytest
from pathlib import Path

from nullml.core import AuditReport, FeatureAudit, LeakageScanResult
from nullml.report import render_html, render_text


def _make_audit_report(verdict: str = "STRONG") -> AuditReport:
    return AuditReport(
        real_score=0.943,
        shuffled_scores=[0.50, 0.51, 0.52, 0.49, 0.53],
        shuffled_mean=0.510,
        shuffled_std=0.015,
        z_score=28.87,
        verdict=verdict,
        metric_name="accuracy",
        n_shuffles=5,
        task_type="binary",
        benchmark_leak_warning=False,
        benchmark_leak_message=None,
    )


def _make_feature_audit(name: str = "feat_0", verdict: str = "STRONG") -> FeatureAudit:
    return FeatureAudit(
        feature=name,
        real_importance=0.4,
        shuffled_importances=[0.01, 0.02, 0.01],
        shuffled_mean=0.013,
        shuffled_std=0.005,
        z_score=77.4,
        verdict=verdict,
    )


def _make_leakage_result() -> LeakageScanResult:
    fa1 = _make_feature_audit("leak_feat", "STRONG")
    fa2 = _make_feature_audit("clean_feat", "NOISE")
    fa2.z_score = 0.5
    fa2.verdict = "NOISE"
    return LeakageScanResult(
        features=[fa1, fa2],
        leakage_suspects=["leak_feat"],
        n_features_scanned=2,
    )


def test_render_html_writes_file(tmp_path):
    report = _make_audit_report()
    out = tmp_path / "report.html"
    result_path = render_html(report, out)

    assert result_path.exists()
    content = result_path.read_text(encoding="utf-8")
    assert "verdict" in content.lower()
    assert "STRONG" in content
    assert "0.9430" in content


def test_render_html_creates_parent_dirs(tmp_path):
    report = _make_audit_report()
    out = tmp_path / "nested" / "deep" / "report.html"
    result_path = render_html(report, out)
    assert result_path.exists()


def test_render_html_with_feature_audits(tmp_path):
    report = _make_audit_report()
    fas = [_make_feature_audit(f"feature_{i}") for i in range(3)]
    out = tmp_path / "report_feat.html"
    render_html(report, out, feature_audits=fas)
    content = out.read_text(encoding="utf-8")
    assert "feature_0" in content
    assert "Feature importance audit" in content


def test_render_html_leakage(tmp_path):
    result = _make_leakage_result()
    out = tmp_path / "leakage.html"
    render_html(result, out)
    content = out.read_text(encoding="utf-8")
    assert "leakage scan" in content.lower()
    assert "leak_feat" in content
    assert "Suspect" in content


def test_render_html_with_benchmark_warning(tmp_path):
    report = AuditReport(
        real_score=0.99,
        shuffled_scores=[0.80, 0.82, 0.81],
        shuffled_mean=0.81,
        shuffled_std=0.01,
        z_score=18.0,
        verdict="STRONG",
        metric_name="accuracy",
        n_shuffles=3,
        task_type="binary",
        benchmark_leak_warning=True,
        benchmark_leak_message="Shuffled accuracy mean 0.810 > 0.65 for binary classification.",
    )
    out = tmp_path / "warn_report.html"
    render_html(report, out)
    content = out.read_text(encoding="utf-8")
    assert "WARNING" in content or "warning" in content.lower()


def test_render_text_returns_str():
    report = _make_audit_report()
    text = render_text(report)
    assert isinstance(text, str)
    assert len(text) > 0


def test_render_text_contains_key_fields():
    report = _make_audit_report()
    text = render_text(report)
    assert "accuracy" in text.lower() or "Metric" in text
    assert "0.943" in text or "0.9430" in text
    assert "STRONG" in text


def test_render_text_noise_verdict():
    report = _make_audit_report(verdict="NOISE")
    report.z_score = -0.5
    text = render_text(report)
    assert "NOISE" in text


def test_render_text_leakage():
    result = _make_leakage_result()
    text = render_text(result)
    assert isinstance(text, str)
    assert "leak_feat" in text


def test_audit_report_to_html_method(tmp_path):
    report = _make_audit_report()
    out = tmp_path / "via_method.html"
    result = report.to_html(out)
    assert result.exists()
