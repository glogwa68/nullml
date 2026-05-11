from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core import AuditReport, FeatureAudit, LeakageScanResult

logger = logging.getLogger(__name__)

_VERDICT_COLOR = {
    "STRONG": "#22c55e",
    "WEAK": "#eab308",
    "NOISE": "#ef4444",
}

_VERDICT_BG = {
    "STRONG": "#dcfce7",
    "WEAK": "#fef9c3",
    "NOISE": "#fee2e2",
}

_VERDICT_DESC = {
    "STRONG": "Real signal detected — model performance is well above the null distribution (z > 5).",
    "WEAK": "Marginal signal — model outperforms chance, but confidence is limited (2 < z ≤ 5).",
    "NOISE": "No detectable signal — model performs at or below the null distribution level (z ≤ 2).",
}

_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       background: #f8fafc; color: #1e293b; padding: 2rem; }
.container { max-width: 860px; margin: 0 auto; }
.header { display: flex; align-items: center; gap: 1rem; margin-bottom: 2rem; }
.header h1 { font-size: 1.5rem; font-weight: 700; letter-spacing: -0.02em; }
.badge { padding: 0.35rem 0.9rem; border-radius: 9999px; font-weight: 700;
         font-size: 1rem; letter-spacing: 0.05em; }
.meta { display: flex; gap: 2rem; margin-bottom: 2rem; flex-wrap: wrap; }
.meta-item { display: flex; flex-direction: column; gap: 0.2rem; }
.meta-label { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;
              color: #94a3b8; font-weight: 600; }
.meta-value { font-size: 1rem; font-weight: 600; color: #1e293b; }
.scores { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1rem; margin-bottom: 2rem; }
.score-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 0.75rem; padding: 1.25rem; }
.score-card .label { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;
                     color: #94a3b8; font-weight: 600; margin-bottom: 0.5rem; }
.score-card .value { font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; }
.score-card .sub { font-size: 0.875rem; color: #64748b; margin-top: 0.25rem; }
.zscore-panel { border-radius: 0.75rem; padding: 1.25rem 1.5rem; margin-bottom: 2rem; border-width: 2px; border-style: solid; }
.zscore-panel .z-label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; margin-bottom: 0.5rem; }
.zscore-panel .z-value { font-size: 2.5rem; font-weight: 800; }
.zscore-panel .z-desc { margin-top: 0.5rem; color: #475569; font-size: 0.9rem; }
.chart-section { background: #fff; border: 1px solid #e2e8f0; border-radius: 0.75rem;
                 padding: 1.25rem; margin-bottom: 2rem; }
.chart-section h2 { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.08em;
                    color: #94a3b8; font-weight: 700; margin-bottom: 1rem; }
.warning { background: #fff7ed; border: 1px solid #fb923c; border-radius: 0.75rem;
           padding: 1rem 1.25rem; margin-bottom: 2rem; }
.warning .w-title { font-weight: 700; color: #c2410c; margin-bottom: 0.25rem; }
.warning .w-msg { color: #9a3412; font-size: 0.9rem; }
table { width: 100%; border-collapse: collapse; font-size: 0.875rem; }
th { background: #f1f5f9; padding: 0.6rem 0.75rem; text-align: left;
     font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;
     color: #64748b; font-weight: 700; }
td { padding: 0.6rem 0.75rem; border-bottom: 1px solid #f1f5f9; }
tr:last-child td { border-bottom: none; }
.feat-section { background: #fff; border: 1px solid #e2e8f0; border-radius: 0.75rem;
                padding: 1.25rem; margin-bottom: 2rem; overflow-x: auto; }
.feat-section h2 { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.08em;
                   color: #94a3b8; font-weight: 700; margin-bottom: 1rem; }
.v-strong { color: #16a34a; font-weight: 700; }
.v-weak   { color: #ca8a04; font-weight: 700; }
.v-noise  { color: #dc2626; font-weight: 700; }
.suspect td { background: #fee2e2; color: #991b1b; }
footer { text-align: center; color: #94a3b8; font-size: 0.8rem; margin-top: 2rem; }
"""


def _verdict_class(verdict: str) -> str:
    return {"STRONG": "v-strong", "WEAK": "v-weak", "NOISE": "v-noise"}.get(verdict, "")


def _ascii_histogram(scores: list[float], real_score: float, width: int = 40) -> str:
    if not scores:
        return "<p>No shuffled scores available.</p>"

    n_bins = min(20, max(5, len(scores) // 2))
    lo, hi = min(scores), max(scores)
    if lo == hi:
        lo -= 0.5
        hi += 0.5
    bin_width = (hi - lo) / n_bins
    counts = [0] * n_bins
    for s in scores:
        idx = int((s - lo) / bin_width)
        idx = min(idx, n_bins - 1)
        counts[idx] += 1

    max_count = max(counts) if any(counts) else 1
    real_bin = int((real_score - lo) / bin_width)
    real_bin = max(0, min(real_bin, n_bins - 1))

    rows = []
    for i, c in enumerate(counts):
        bar_len = int(c / max_count * width)
        lo_edge = lo + i * bin_width
        hi_edge = lo_edge + bin_width
        label = f"[{lo_edge:.3f}, {hi_edge:.3f})"
        is_real = i == real_bin
        bar_color = "#94a3b8"
        marker = ""
        if is_real:
            bar_color = "#ef4444"
            marker = " <span style='color:#ef4444;font-weight:700'>&larr; real score</span>"
        bar_px = max(4, bar_len * 12)
        bar = (
            f"<span style='display:inline-block;width:{bar_px}px;height:14px;"
            f"background:{bar_color};vertical-align:middle'></span>"
        )
        rows.append(
            f"<tr>"
            f"<td style='font-family:monospace;font-size:0.78rem;padding:2px 6px;color:#64748b'>{label}</td>"
            f"<td style='padding:2px 6px'>{bar} {c}{marker}</td>"
            f"</tr>"
        )

    return (
        "<table style='border-collapse:collapse;font-size:0.85rem'>"
        + "".join(rows)
        + "</table>"
    )


def _chart_html(scores: list[float], real_score: float) -> str:
    try:
        import plotly.graph_objects as go
        import plotly.io as pio

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=scores,
            nbinsx=min(20, max(5, len(scores) // 2)),
            marker_color="#94a3b8",
            opacity=0.85,
            name="shuffled scores",
        ))
        fig.add_vline(
            x=real_score,
            line_color="#ef4444",
            line_width=2.5,
            annotation_text=f"real = {real_score:.4f}",
            annotation_font_color="#ef4444",
        )
        fig.update_layout(
            xaxis_title="score",
            yaxis_title="count",
            showlegend=False,
            margin=dict(l=40, r=20, t=20, b=40),
            height=280,
            plot_bgcolor="#fff",
            paper_bgcolor="#fff",
        )
        return pio.to_html(
            fig,
            full_html=False,
            include_plotlyjs="cdn",
            config={"displayModeBar": False},
        )
    except Exception:
        return _ascii_histogram(scores, real_score)


def _feature_table_html(feature_audits: list[FeatureAudit]) -> str:
    if not feature_audits:
        return ""
    rows = []
    for fa in feature_audits:
        vc = _verdict_class(fa.verdict)
        rows.append(
            f"<tr>"
            f"<td>{fa.feature}</td>"
            f"<td>{fa.real_importance:.4f}</td>"
            f"<td>{fa.shuffled_mean:.4f}</td>"
            f"<td>{fa.shuffled_std:.4f}</td>"
            f"<td>{fa.z_score:.2f}</td>"
            f"<td class='{vc}'>{fa.verdict}</td>"
            f"</tr>"
        )
    return (
        "<div class='feat-section'>"
        "<h2>Feature importance audit</h2>"
        "<table>"
        "<thead><tr>"
        "<th>Feature</th><th>Real importance</th>"
        "<th>Shuffled mean</th><th>Shuffled std</th>"
        "<th>z-score</th><th>Verdict</th>"
        "</tr></thead>"
        "<tbody>" + "\n".join(rows) + "</tbody>"
        "</table></div>"
    )


def _render_audit_html(report: AuditReport, feature_audits: list[FeatureAudit] | None) -> str:
    vc = report.verdict
    v_color = _VERDICT_COLOR.get(vc, "#64748b")
    v_bg = _VERDICT_BG.get(vc, "#f1f5f9")
    v_desc = _VERDICT_DESC.get(vc, "")

    scores = report.shuffled_scores
    s_min = f"{min(scores):.4f}" if scores else "N/A"
    s_max = f"{max(scores):.4f}" if scores else "N/A"

    chart = _chart_html(scores, report.real_score)

    warning_section = ""
    if report.benchmark_leak_warning:
        warning_section = (
            "<div class='warning'>"
            "<div class='w-title'>Benchmark leak warning</div>"
            f"<div class='w-msg'>{report.benchmark_leak_message}</div>"
            "</div>"
        )

    feat_section = _feature_table_html(feature_audits or [])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>nullml audit report</title>
<style>{_CSS}</style>
</head>
<body>
<div class="container">

  <div class="header">
    <h1>nullml audit report</h1>
    <span class="badge" style="background:{v_bg};color:{v_color}">{vc}</span>
  </div>

  <div class="meta">
    <div class="meta-item">
      <span class="meta-label">Metric</span>
      <span class="meta-value">{report.metric_name}</span>
    </div>
    <div class="meta-item">
      <span class="meta-label">Shuffles</span>
      <span class="meta-value">{report.n_shuffles}</span>
    </div>
    <div class="meta-item">
      <span class="meta-label">Task</span>
      <span class="meta-value">{report.task_type}</span>
    </div>
  </div>

  <div class="scores">
    <div class="score-card">
      <div class="label">Real score</div>
      <div class="value">{report.real_score:.4f}</div>
      <div class="sub">model on original labels</div>
    </div>
    <div class="score-card">
      <div class="label">Shuffled mean</div>
      <div class="value">{report.shuffled_mean:.4f}</div>
      <div class="sub">&plusmn; {report.shuffled_std:.4f}</div>
    </div>
    <div class="score-card">
      <div class="label">Shuffled range</div>
      <div class="value">{s_min} &ndash; {s_max}</div>
      <div class="sub">null distribution spread</div>
    </div>
  </div>

  <div class="zscore-panel" style="border-color:{v_color};background:{v_bg}">
    <div class="z-label" style="color:{v_color}">z-score</div>
    <div class="z-value" style="color:{v_color}">{report.z_score:.2f}</div>
    <div class="z-desc">{v_desc}</div>
  </div>

  <div class="chart-section">
    <h2>Null distribution of shuffled scores</h2>
    {chart}
  </div>

  {warning_section}

  {feat_section}

  <footer>nullml v0.1.0 &mdash; null-hypothesis verdict for ML models</footer>
</div>
</body>
</html>"""


def _render_leakage_html(report: LeakageScanResult) -> str:
    rows = []
    for fa in report.features:
        is_suspect = fa.feature in report.leakage_suspects
        row_class = "suspect" if is_suspect else ""
        vc = _verdict_class(fa.verdict)
        flag = "YES" if is_suspect else ""
        rows.append(
            f"<tr class='{row_class}'>"
            f"<td>{fa.feature}</td>"
            f"<td>{fa.real_importance:.4f}</td>"
            f"<td>{fa.shuffled_mean:.4f}</td>"
            f"<td>{fa.shuffled_std:.4f}</td>"
            f"<td>{fa.z_score:.2f}</td>"
            f"<td class='{vc}'>{fa.verdict}</td>"
            f"<td style='font-weight:700;color:#991b1b'>{flag}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>nullml leakage scan</title>
<style>{_CSS}</style>
</head>
<body>
<div class="container">
  <h1 style="font-size:1.5rem;font-weight:700;margin-bottom:1.5rem">nullml leakage scan</h1>
  <p style="margin-bottom:1.5rem;color:#475569">
    Features scanned: <strong>{report.n_features_scanned}</strong> &nbsp;|&nbsp;
    Leakage suspects: <strong style="color:#dc2626">{len(report.leakage_suspects)}</strong>
  </p>
  <div class="feat-section">
    <table>
      <thead>
        <tr>
          <th>Feature</th>
          <th>Real score</th>
          <th>Shuffled mean</th>
          <th>Shuffled std</th>
          <th>z-score</th>
          <th>Verdict</th>
          <th>Suspect</th>
        </tr>
      </thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div>
  <footer>nullml v0.1.0 &mdash; null-hypothesis verdict for ML models</footer>
</div>
</body>
</html>"""


def render_html(
    report: AuditReport | LeakageScanResult,
    path: str | Path,
    *,
    feature_audits: list[FeatureAudit] | None = None,
) -> Path:
    from .core import AuditReport, LeakageScanResult

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(report, LeakageScanResult):
        html = _render_leakage_html(report)
    else:
        html = _render_audit_html(report, feature_audits)

    out.write_text(html, encoding="utf-8")
    logger.info("HTML report written to %s", out)
    return out


def render_text(report: AuditReport | LeakageScanResult) -> str:
    try:
        from rich.console import Console
        import io

        buf = io.StringIO()
        console = Console(file=buf, highlight=False, markup=True, force_terminal=False)
        _render_rich(console, report)
        return buf.getvalue()
    except ImportError:
        return _render_plain(report)


def _verdict_rich_color(verdict: str) -> str:
    return {"STRONG": "green", "WEAK": "yellow", "NOISE": "red"}.get(verdict, "white")


def _render_rich(console, report) -> None:
    from .core import AuditReport, LeakageScanResult
    from rich.rule import Rule

    if isinstance(report, LeakageScanResult):
        console.print(Rule("[bold]nullml leakage scan[/bold]"))
        console.print(
            f"Features scanned: [bold]{report.n_features_scanned}[/bold]  "
            f"Suspects: [bold red]{len(report.leakage_suspects)}[/bold red]"
        )
        console.print()
        for fa in report.features:
            color = _verdict_rich_color(fa.verdict)
            flag = "  [red bold][SUSPECT][/red bold]" if fa.feature in report.leakage_suspects else ""
            console.print(
                f"  [{color}]{fa.feature}[/{color}]  z={fa.z_score:.2f}  "
                f"verdict=[{color}]{fa.verdict}[/{color}]{flag}"
            )
        return

    vc = report.verdict
    color = _verdict_rich_color(vc)
    console.print(Rule("[bold]nullml audit[/bold]"))
    console.print(
        f"Metric: [bold]{report.metric_name}[/bold]   "
        f"n_shuffles: [bold]{report.n_shuffles}[/bold]   "
        f"Task: [bold]{report.task_type}[/bold]"
    )
    console.print()
    console.print(f"Real score:     [bold]{report.real_score:.4f}[/bold]")
    console.print(
        f"Shuffled mean:  {report.shuffled_mean:.4f} [dim]± {report.shuffled_std:.4f}[/dim]"
    )
    console.print(
        f"z-score:        [bold {color}]{report.z_score:.2f}[/bold {color}]"
        f"  ←  [{color}]{vc}[/{color}]"
    )
    console.print()
    console.print(f"[dim]{_VERDICT_DESC.get(vc, '')}[/dim]")
    if report.benchmark_leak_warning:
        console.print()
        console.print(f"[bold orange3]WARNING:[/bold orange3] {report.benchmark_leak_message}")


def _render_plain(report) -> str:
    from .core import AuditReport, LeakageScanResult

    sep = "─" * 44
    lines: list[str] = []

    if isinstance(report, LeakageScanResult):
        lines += [
            "nullml leakage scan",
            sep,
            f"Features scanned: {report.n_features_scanned}  |  Suspects: {len(report.leakage_suspects)}",
            "",
        ]
        for fa in report.features:
            flag = "  [SUSPECT]" if fa.feature in report.leakage_suspects else ""
            lines.append(
                f"  {fa.feature:<20}  z={fa.z_score:>7.2f}  verdict={fa.verdict}{flag}"
            )
        return "\n".join(lines)

    vc = report.verdict
    lines += [
        "nullml audit",
        sep,
        f"Metric: {report.metric_name:<12}  n_shuffles: {report.n_shuffles:<5}  Task: {report.task_type}",
        "",
        f"Real score:     {report.real_score:.4f}",
        f"Shuffled mean:  {report.shuffled_mean:.4f} ± {report.shuffled_std:.4f}",
        f"z-score:        {report.z_score:.2f}  ←  {vc}",
        "",
        _VERDICT_DESC.get(vc, ""),
    ]
    if report.benchmark_leak_warning:
        lines += ["", f"WARNING: {report.benchmark_leak_message}"]
    return "\n".join(lines)
