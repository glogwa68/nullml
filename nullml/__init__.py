from __future__ import annotations

from .core import AuditReport, FeatureAudit, LeakageScanResult, audit, audit_features, leakage_scan
from .metrics import Metric, detect_metric

__version__ = "0.1.0"

__all__ = [
    "audit",
    "audit_features",
    "leakage_scan",
    "AuditReport",
    "FeatureAudit",
    "LeakageScanResult",
    "detect_metric",
    "Metric",
    "__version__",
]
