"""revcast command line.

revcast build                 load the client's export and build the DuckDB warehouse
revcast forecast              backtest all models, log to MLflow, write forecasts + inventory plan
revcast serve                 start the API (http://localhost:8000/docs)
revcast ask "question"        ask the copilot (needs GOOGLE_API_KEY)
revcast eval                  score the copilot on the eval set (needs GOOGLE_API_KEY)
revcast mlflow-ui             browse experiments and the model registry
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import typer

from .config import DEFAULT_CLIENT, WAREHOUSE, load_client

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Revenue analytics, forecasting and an AI copilot.")
ClientOpt = typer.Option(DEFAULT_CLIENT, "--client", "-c", help="Client config YAML in clients/")


def _quiet() -> None:
    import warnings

    warnings.filterwarnings("ignore")
    for name in ("cmdstanpy", "prophet", "mlflow", "alembic", "httpx"):
        logging.getLogger(name).setLevel(logging.ERROR)


@app.command()
def build(client: Path = ClientOpt, warehouse: Path = typer.Option(WAREHOUSE, help="DuckDB file to write")) -> None:
    """Ingest the client's export, check it against the data contract and build the warehouse."""
    from .ingest import ingest
    from .warehouse import build as build_wh

    cfg = load_client(client)
    t = time.perf_counter()
    staged = ingest(cfg)
    counts = build_wh(cfg, staged, warehouse)
    typer.echo(f"Built {warehouse} for '{cfg.name}' in {time.perf_counter() - t:.1f}s")
    for table, n in counts.items():
        typer.echo(f"  {table:<24}{n:>10,} rows")


@app.command()
def forecast(
    client: Path = ClientOpt, no_register: bool = typer.Option(False, help="Skip the MLflow registry")
) -> None:
    """Backtest revenue and demand models, register the champion, write forecasts and the inventory plan."""
    _quiet()
    from .pipeline import NotEnoughHistory, run

    _quiet()  # again: MLflow resets its own log level when imported
    t = time.perf_counter()
    try:
        s = run(load_client(client), register=not no_register)
    except NotEnoughHistory as e:
        typer.secho(str(e), fg="yellow")
        raise typer.Exit(1) from e
    r, d = s["revenue"], s["demand"]
    typer.echo(f"Done in {time.perf_counter() - t:.0f}s\n\nRevenue, 6 windows x 28 days (daily WAPE, lower is better):")
    for m, v in sorted(r["backtest"].items(), key=lambda kv: kv[1]["wape"]):
        typer.echo(
            f"  {m:<16} WAPE {v['wape']:.1%}   28-day total off by {v['total_error']:.1%}   "
            f"80% interval covered {v['coverage']:.0%}"
        )
    typer.echo(f"  champion: {r['champion']}   next 28 days: {r['next_28_days_total']:,.0f}")
    typer.echo(f"\nProduct demand, {d['products_backtested']} A products, 3 windows x 4 weeks:")
    for m, v in d["backtest"].items():
        typer.echo(f"  {m:<18} WAPE {v['wape_all']:.1%}")
    ss = d["safety_stock"]
    typer.echo(
        f"\nSafety stock for {ss['target_service']:.0%} service: classic £{ss['classic']['safety_stock_value_gbp']:,} "
        f"(achieved {ss['classic']['service_achieved']:.0%}) vs forecast-based "
        f"£{ss['forecast_based']['safety_stock_value_gbp']:,} (achieved {ss['forecast_based']['service_achieved']:.0%})"
    )


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Start the API."""
    import uvicorn

    uvicorn.run("revcast.api:app", host=host, port=port, reload=reload)


@app.command()
def ask(question: str) -> None:
    """Ask the copilot a question about the business."""
    _quiet()
    from .copilot.agent import CopilotUnavailable, answer

    try:
        r = answer(question)
    except CopilotUnavailable as e:
        typer.secho(str(e), fg="yellow")
        raise typer.Exit(1) from e
    typer.echo(r["answer"])
    typer.secho(f"\ntools: {', '.join(c['tool'] for c in r['tool_calls']) or 'none'}  ({r['seconds']}s)", dim=True)


@app.command("eval")
def evaluate() -> None:
    """Score the copilot on the eval set and write reports/copilot_eval.json."""
    _quiet()
    from .copilot.agent import CopilotUnavailable, answer
    from .copilot.evals import run

    try:
        s = run(answer)
    except CopilotUnavailable as e:
        typer.secho(str(e), fg="yellow")
        raise typer.Exit(1) from e
    for r in s["results"]:
        typer.echo(f"  {'PASS' if r['passed'] else 'FAIL'}  {r['id']:<18} {r['answer'][:90]}")
    typer.echo(f"\naccuracy {s['accuracy']}   safety {s['safety']}")


@app.command("mlflow-ui")
def mlflow_ui(port: int = 5000) -> None:
    """Open the MLflow UI on the local tracking store."""
    from .pipeline import MLFLOW_DIR, TRACKING_URI

    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    typer.echo(f"MLflow store: {MLFLOW_DIR}  ->  http://localhost:{port}")
    subprocess.run(
        [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", TRACKING_URI, "--port", str(port)], check=False
    )


@app.command()
def kpis(start: str, end: str) -> None:
    """Print KPIs for a date range (YYYY-MM-DD)."""
    from .analytics import kpis as k

    typer.echo(json.dumps(k(start, end), indent=2, default=str))


if __name__ == "__main__":
    app()
