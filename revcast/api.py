"""REST API over the warehouse, the forecasts and the copilot.

uvicorn revcast.api:app --reload        (or: revcast serve)
open http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import analytics
from .config import REPORTS, WAREHOUSE

STATIC = Path(__file__).resolve().parent / "static"

log = logging.getLogger("revcast.api")
app = FastAPI(
    title="revcast",
    version="1.0.0",
    description="Revenue analytics, forecasting and inventory planning for a retail business.",
)


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response


def _table(sql: str, params: list | None = None) -> pd.DataFrame:
    try:
        with duckdb.connect(str(WAREHOUSE), read_only=True) as con:
            return con.execute(sql, params or []).df()
    except duckdb.CatalogException as e:
        raise HTTPException(503, "Not built yet. Run `revcast build` and `revcast forecast` first.") from e


def _check_dates(start: date | None, end: date | None) -> tuple[str, str]:
    rng = analytics.data_range()
    s, e = str(start or rng["first_date"]), str(end or rng["last_date"])
    if s > e:
        raise HTTPException(422, "start must be on or before end")
    return s, e


# ------------------------------------------------------------------ health
@app.get("/health", tags=["meta"])
def health() -> dict:
    ok = WAREHOUSE.exists()
    return {"status": "ok" if ok else "warehouse missing", **(analytics.data_range() if ok else {})}


# ------------------------------------------------------------------ analytics
@app.get("/kpis", tags=["analytics"])
def kpis(start: date | None = None, end: date | None = None) -> dict:
    """Net revenue, orders, customers, order value and cancellation rate, with change vs. the previous period."""
    return analytics.kpis(*_check_dates(start, end))


@app.get("/revenue/trend", tags=["analytics"])
def revenue_trend(
    granularity: Literal["day", "week", "month"] = "month", start: date | None = None, end: date | None = None
) -> list[dict]:
    s, e = _check_dates(start, end)
    return analytics.revenue_trend(granularity, s, e)


@app.get("/products/top", tags=["analytics"])
def top_products(start: date | None = None, end: date | None = None, n: int = Query(10, ge=1, le=100)) -> list[dict]:
    return analytics.top_products(*_check_dates(start, end), n=n)


@app.get("/countries", tags=["analytics"])
def countries(start: date | None = None, end: date | None = None, n: int = Query(10, ge=1, le=50)) -> list[dict]:
    return analytics.revenue_by_country(*_check_dates(start, end), n=n)


@app.get("/segments", tags=["analytics"])
def segments() -> list[dict]:
    """ABC (revenue contribution) x XYZ (demand variability) product counts."""
    return analytics.segment_summary()


@app.get("/data-quality", tags=["analytics"])
def data_quality() -> list[dict]:
    return analytics.data_quality()


# ------------------------------------------------------------------ forecasts
@lru_cache(maxsize=1)
def _champion():
    """Load the registered champion model once per process. Returns None if MLflow has none."""
    try:
        import mlflow

        from .pipeline import REGISTERED, TRACKING_URI

        mlflow.set_tracking_uri(TRACKING_URI)
        return mlflow.pyfunc.load_model(f"models:/{REGISTERED}@champion")
    except Exception as e:  # noqa: BLE001 - fall back to the stored forecast
        log.warning("champion model not loaded (%s); serving the stored forecast", e)
        return None


@app.get("/forecast/revenue", tags=["forecast"])
def forecast_revenue(horizon: int = Query(28, ge=1, le=28), source: Literal["stored", "model"] = "stored") -> dict:
    """Daily net revenue for the next `horizon` days with an 80% interval.

    `stored` reads what the last pipeline run wrote; `model` asks the MLflow champion directly.
    """
    if source == "model" and (m := _champion()) is not None:
        df = m.predict(pd.DataFrame({"horizon": [horizon]}))
        model = "registry: revenue_forecaster@champion"
    else:
        df = _table(
            "select date, forecast, lo80, hi80, model from forecast_revenue_daily order by date limit ?", [horizon]
        )
        model = str(df.pop("model").iloc[0]) if len(df) else None
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    return {
        "model": model,
        "horizon": horizon,
        "total": round(float(df["forecast"].sum()), 2),
        "days": df.round(2).to_dict("records"),
    }


@app.get("/forecast/backtest", tags=["forecast"])
def backtest() -> dict:
    """How every model did on past data: revenue (6 x 28 days) and product demand (3 x 4 weeks)."""
    path = REPORTS / "forecast_summary.json"
    if not path.exists():
        raise HTTPException(503, "Run `revcast forecast` first.")
    s = json.loads(path.read_text())
    return {"generated_at": s["generated_at"], "revenue": s["revenue"], "demand": s["demand"]}


class InventoryRow(BaseModel):
    sku: str
    description: str | None
    xyz: str
    forecast_4w: float = Field(description="Units expected over the next 4 weeks")
    safety_stock_units: float
    reorder_point_units: float = Field(description="Reorder when stock falls to this (2-week lead time)")
    price: float
    stock_value_at_reorder_gbp: float


@app.get("/inventory", tags=["forecast"], response_model=list[InventoryRow])
def inventory(
    sku: str | None = None, xyz: Literal["X", "Y", "Z"] | None = None, limit: int = Query(50, ge=1, le=1000)
) -> list[dict]:
    """Reorder points and safety stock for A products, from the demand forecast."""
    where, params = [], []
    if sku:
        where.append("sku = ?")
        params.append(sku)
    if xyz:
        where.append("xyz = ?")
        params.append(xyz)
    sql = "select * from inventory_plan" + (" where " + " and ".join(where) if where else "")
    df = _table(sql + " order by forecast_4w desc limit ?", [*params, limit])
    if sku and df.empty:
        raise HTTPException(404, f"No plan for product {sku}. Only A products with 26+ weeks of history are planned.")
    return df.to_dict("records")


# ------------------------------------------------------------------ copilot
class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.post("/ask", tags=["copilot"])
def ask(q: Question) -> dict:
    """Ask a question about the business in plain English. Needs GOOGLE_API_KEY (free Gemini key)."""
    from .copilot.agent import CopilotUnavailable, answer

    try:
        return answer(q.question)
    except CopilotUnavailable as e:
        raise HTTPException(503, str(e)) from e


@app.get("/copilot/eval", tags=["copilot"])
def copilot_eval() -> dict:
    """Scores from the latest `revcast eval` run (accuracy and safety)."""
    path = REPORTS / "copilot_eval.json"
    if not path.exists():
        raise HTTPException(404, "No eval yet. Run `revcast eval` with GOOGLE_API_KEY set.")
    s = json.loads(path.read_text())
    return {
        "accuracy": s["accuracy"],
        "safety": s["safety"],
        "results": [{k: r[k] for k in ("id", "kind", "passed", "question", "tools")} for r in s["results"]],
    }


@app.get("/chat", include_in_schema=False)
def chat_page() -> FileResponse:
    """A small chat page for the copilot: open http://localhost:8000/chat"""
    return FileResponse(STATIC / "chat.html")
