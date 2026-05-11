from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(
    no_args_is_help=True,
    help="Universal null-hypothesis shuffle-test for ML models.",
)

_quiet = False


def _console():
    try:
        from rich.console import Console
        return Console(stderr=False)
    except ImportError:
        return None


def _print(msg: str, quiet: bool = False) -> None:
    if quiet:
        return
    c = _console()
    if c:
        c.print(msg)
    else:
        print(msg)


@app.command()
def audit(
    model_path: Path = typer.Argument(..., help="Path to joblib/pickle model file."),
    train: Path = typer.Option(..., "--train", help="CSV file for training data."),
    test: Path = typer.Option(..., "--test", help="CSV file for test data."),
    target: str = typer.Option(..., "--target", help="Target column name."),
    shuffles: int = typer.Option(30, "--shuffles", help="Number of shuffle iterations."),
    metric: str = typer.Option("auto", "--metric", help="Metric name (auto, accuracy, f1, r2, ...)."),
    output: Path = typer.Option(Path("report.html"), "--output", help="Output HTML report path."),
    seed: int = typer.Option(0, "--seed", help="Random seed."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress stdout output."),
) -> None:
    """Run null-hypothesis audit on a trained model and write an HTML report."""
    import joblib
    import pandas as pd
    import nullml

    model = joblib.load(model_path)

    df_train = pd.read_csv(train)
    df_test = pd.read_csv(test)

    X_train = df_train.drop(columns=[target])
    y_train = df_train[target]
    X_test = df_test.drop(columns=[target])
    y_test = df_test[target]

    report = nullml.audit(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
        n_shuffles=shuffles,
        metric=metric,
        seed=seed,
        n_jobs=1,
    )

    from nullml.report import render_text, render_html

    if not quiet:
        _print(render_text(report), quiet=False)

    out_path = render_html(report, output)
    _print(f"[dim]HTML report written to {out_path}[/dim]", quiet=quiet)


@app.command()
def check(
    model_path: Path = typer.Argument(..., help="Path to joblib/pickle model file."),
    train: Path = typer.Option(..., "--train", help="CSV file for training data."),
    test: Path = typer.Option(..., "--test", help="CSV file for test data."),
    target: str = typer.Option(..., "--target", help="Target column name."),
    min_z: float = typer.Option(2.0, "--min-z", help="Minimum z-score threshold for CI pass."),
    shuffles: int = typer.Option(30, "--shuffles", help="Number of shuffle iterations."),
    seed: int = typer.Option(0, "--seed", help="Random seed."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress stdout output."),
) -> None:
    """CI mode: exit 0 if z-score >= min-z, exit 1 otherwise."""
    import joblib
    import pandas as pd
    import nullml

    model = joblib.load(model_path)

    df_train = pd.read_csv(train)
    df_test = pd.read_csv(test)

    X_train = df_train.drop(columns=[target])
    y_train = df_train[target]
    X_test = df_test.drop(columns=[target])
    y_test = df_test[target]

    report = nullml.audit(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
        n_shuffles=shuffles,
        seed=seed,
        n_jobs=1,
    )

    passed = report.z_score >= min_z
    status = "PASS" if passed else "FAIL"
    _print(
        f"verdict={report.verdict}  z={report.z_score:.2f}  threshold={min_z}  status={status}",
        quiet=quiet,
    )
    raise typer.Exit(code=0 if passed else 1)


@app.command()
def leakage(
    data: Path = typer.Argument(..., help="CSV data file."),
    target: str = typer.Option(..., "--target", help="Target column name."),
    output: Optional[Path] = typer.Option(None, "--output", help="Output HTML report path."),
    seed: int = typer.Option(0, "--seed", help="Random seed."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress stdout output."),
) -> None:
    """Scan a dataset for feature leakage."""
    import pandas as pd
    import nullml

    df = pd.read_csv(data)
    X = df.drop(columns=[target])
    y = df[target]

    result = nullml.leakage_scan(X, y, seed=seed, n_jobs=1)

    from nullml.report import render_text, render_html

    if not quiet:
        _print(render_text(result), quiet=False)

    if output is not None:
        out_path = render_html(result, output)
        _print(f"[dim]HTML report written to {out_path}[/dim]", quiet=quiet)

    if result.leakage_suspects:
        _print(
            f"[bold red]Leakage suspects: {', '.join(result.leakage_suspects)}[/bold red]",
            quiet=quiet,
        )


if __name__ == "__main__":
    app()
