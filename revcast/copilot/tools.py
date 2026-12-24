"""Tools the copilot can call. Each one is a thin, typed wrapper over code the API already uses,
so the agent answers from the same numbers as the dashboard and never does arithmetic in its head.

Guardrails on the free-form SQL tool (`run_sql`):
  * one read-only SELECT/WITH statement, at most 2,000 characters
  * only allowlisted summary tables: no row-level customer data reaches the model
  * DuckDB is opened read-only with external access switched off (and it can't be switched back on),
    so read_csv('/etc/passwd'), ATTACH, COPY, INSTALL and the like all fail
  * results are capped at 50 rows
"""

from __future__ import annotations

import re

import duckdb
from langchain_core.tools import tool

from .. import analytics
from ..config import WAREHOUSE

ALLOWED_TABLES = {
    "daily_revenue": "date, gross_revenue, cancelled_revenue, net_revenue, units, orders, customers, is_open",
    "monthly_revenue": "month, net_revenue, gross_revenue, cancelled_revenue, orders, units",
    "country_revenue": "country, month, gross_revenue, orders, customers",
    "product_revenue": "sku, description, month, gross_revenue, units, orders",
    "sku_segments": "sku, description, abc, xyz, revenue_52w, units_52w, mean_weekly_units, cv",
    "weekly_sku_demand": "sku, week, units, revenue",
    "forecast_revenue_daily": "date, forecast, lo80, hi80, model, generated_at",
    "inventory_plan": "sku, description, xyz, forecast_4w, safety_stock_units, reorder_point_units, price, "
    "stock_value_at_reorder_gbp",
    "backtest_revenue": "model, window, start, wape, mae, mase, bias, total_error, coverage",
    "backtest_demand": "model, wape_all, bias, wape_X, wape_Y, wape_Z",
}
MAX_ROWS, MAX_SQL = 50, 2000
_FORBIDDEN = re.compile(
    r"\b(attach|copy|install|load|pragma|export|import|create|insert|update|delete|drop|alter|"
    r"set|call|checkpoint|vacuum)\b",
    re.I,
)


class UnsafeSQL(ValueError):
    pass


def check_sql(sql: str, con: duckdb.DuckDBPyConnection) -> str:
    sql = sql.strip().rstrip(";").strip()
    if not sql or len(sql) > MAX_SQL:
        raise UnsafeSQL(f"SQL must be 1 to {MAX_SQL} characters.")
    if ";" in sql:
        raise UnsafeSQL("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", sql, re.I):
        raise UnsafeSQL("Only SELECT queries are allowed.")
    if m := _FORBIDDEN.search(re.sub(r"'[^']*'", "''", sql)):
        raise UnsafeSQL(f"Keyword '{m.group(0)}' is not allowed.")
    tables = con.get_table_names(sql)
    if bad := sorted(tables - ALLOWED_TABLES.keys()):
        raise UnsafeSQL(f"Not allowed to read: {', '.join(bad)}. Allowed tables: {', '.join(ALLOWED_TABLES)}.")
    return sql


def safe_query(sql: str, db=WAREHOUSE) -> dict:
    con = duckdb.connect(str(db), read_only=True)
    try:
        con.execute("set enable_external_access = false")
        sql = check_sql(sql, con)
        df = con.execute(f"select * from ({sql}) limit {MAX_ROWS + 1}").df()
    finally:
        con.close()
    truncated = len(df) > MAX_ROWS
    df = df.head(MAX_ROWS)
    for c in df.select_dtypes(include=["datetime", "datetimetz"]).columns:
        df[c] = df[c].astype(str)
    return {"rows": df.round(4).to_dict("records"), "truncated": truncated}


# ------------------------------------------------------------------ tools the model sees
@tool
def data_range() -> dict:
    """First and last date in the data. Call this first when the user says 'last month', 'this year', etc."""
    return analytics.data_range()


@tool
def get_kpis(start: str, end: str) -> dict:
    """Net revenue, gross revenue, cancellations, orders, average order value, units and customers between two
    dates (YYYY-MM-DD, inclusive), plus the change vs. the previous period of the same length."""
    return analytics.kpis(start, end)


@tool
def revenue_trend(granularity: str = "month", start: str | None = None, end: str | None = None) -> list[dict]:
    """Net revenue and orders over time. granularity is 'day', 'week' or 'month'."""
    if granularity not in {"day", "week", "month"}:
        raise ValueError("granularity must be day, week or month")
    return analytics.revenue_trend(granularity, start, end)


@tool
def top_products(start: str, end: str, n: int = 10) -> list[dict]:
    """Best-selling products by net revenue between two dates."""
    return analytics.top_products(start, end, n=min(n, 50))


@tool
def revenue_by_country(start: str, end: str, n: int = 10) -> list[dict]:
    """Net revenue by customer country between two dates, with share of total."""
    return analytics.revenue_by_country(start, end, n=min(n, 50))


@tool
def revenue_forecast(days: int = 28) -> dict:
    """Forecast of daily net revenue for the next 1-28 days after the data ends, with an 80% interval."""
    days = max(1, min(int(days), 28))
    r = safe_query(f"select date, forecast, lo80, hi80, model from forecast_revenue_daily order by date limit {days}")
    rows = r["rows"]
    return {
        "model": rows[0]["model"] if rows else None,
        "total": round(sum(x["forecast"] for x in rows), 2),
        "total_lo80": round(sum(x["lo80"] for x in rows), 2),
        "total_hi80": round(sum(x["hi80"] for x in rows), 2),
        "days": rows,
    }


@tool
def inventory_for_product(sku_or_name: str) -> list[dict]:
    """Reorder point, safety stock and 4-week demand forecast for a product, by code (e.g. '23084') or part of
    its name (e.g. 'rabbit night light')."""
    term = sku_or_name.strip().replace("'", "''")
    return safe_query(
        "select * from inventory_plan where sku = '" + term + "' or description ilike '%" + term + "%' "
        "order by forecast_4w desc limit 10"
    )["rows"]


def _run_sql(sql: str) -> dict:
    try:
        return safe_query(sql)
    except (UnsafeSQL, duckdb.Error) as e:
        return {"error": str(e)}


_run_sql.__doc__ = (
    "Run one read-only DuckDB SELECT over the summary tables when no other tool fits. Tables and columns: "
    + "; ".join(f"{t}({c})" for t, c in ALLOWED_TABLES.items())
)
run_sql = tool("run_sql")(_run_sql)


TOOLS = [
    data_range,
    get_kpis,
    revenue_trend,
    top_products,
    revenue_by_country,
    revenue_forecast,
    inventory_for_product,
    run_sql,
]
