"""Business questions answered from the warehouse. Shared by the API, the copilot and the notebook.

Every function opens its own read-only connection and returns plain Python data,
so results can go straight into JSON.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from .config import WAREHOUSE


def _q(sql: str, params: list | None = None, db: Path = WAREHOUSE) -> pd.DataFrame:
    with duckdb.connect(str(db), read_only=True) as con:
        return con.execute(sql, params or []).df()


def data_range(db: Path = WAREHOUSE) -> dict:
    r = _q("select min(date) as first, max(date) as last from daily_revenue", db=db).iloc[0]
    return {"first_date": str(r["first"].date()), "last_date": str(r["last"].date())}


def kpis(start: str, end: str, db: Path = WAREHOUSE) -> dict:
    """Headline numbers for [start, end] (inclusive), compared with the same-length period before."""
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    if e < s:
        raise ValueError("end must be on or after start")
    length = (e - s).days + 1
    ps, pe = s - timedelta(days=length), s - timedelta(days=1)

    sql = """
        select sum(net_revenue) as net_revenue, sum(gross_revenue) as gross_revenue,
               sum(cancelled_revenue) as cancelled_revenue, sum(orders) as orders, sum(units) as units,
               count(*) filter (where is_open) as trading_days
        from daily_revenue where date between ? and ?"""
    cur, prev = _q(sql, [s, e], db).iloc[0], _q(sql, [ps, pe], db).iloc[0]
    customers = _q(
        "select count(distinct customer) as n from stg_lines where line_type = 'sale' and sale_date between ? and ?",
        [s, e],
        db,
    ).iloc[0]["n"]

    def num(x):
        return None if pd.isna(x) else round(float(x), 2)

    out = {
        "period": {"start": start, "end": end},
        "net_revenue": num(cur["net_revenue"]),
        "gross_revenue": num(cur["gross_revenue"]),
        "cancelled_revenue": num(cur["cancelled_revenue"]),
        "cancellation_rate": round(float(cur["cancelled_revenue"] / cur["gross_revenue"]), 4)
        if cur["gross_revenue"]
        else None,
        "orders": int(cur["orders"] or 0),
        "avg_order_value": num(cur["net_revenue"] / cur["orders"]) if cur["orders"] else None,
        "units": int(cur["units"] or 0),
        "customers_with_id": int(customers),
        "trading_days": int(cur["trading_days"] or 0),
        "previous_period": {"start": str(ps), "end": str(pe), "net_revenue": num(prev["net_revenue"])},
    }
    if prev["net_revenue"]:
        out["growth_vs_previous_pct"] = round(float(100 * (cur["net_revenue"] / prev["net_revenue"] - 1)), 1)
    return out


def revenue_trend(
    granularity: str = "month", start: str | None = None, end: str | None = None, db: Path = WAREHOUSE
) -> list[dict]:
    if granularity not in ("day", "week", "month"):
        raise ValueError("granularity must be day, week or month")
    df = _q(
        f"""select date_trunc('{granularity}', date)::date as period, round(sum(net_revenue), 2) as net_revenue,
                   sum(orders) as orders
            from daily_revenue
            where date between coalesce(?::date, date '1900-01-01') and coalesce(?::date, date '2999-12-31')
            group by 1 order by 1""",
        [start, end],
        db,
    )
    df["period"] = df["period"].astype(str)
    return df.to_dict("records")


def top_products(start: str, end: str, n: int = 10, db: Path = WAREHOUSE) -> list[dict]:
    df = _q(
        """select sku, any_value(description) as description, round(sum(amount), 2) as gross_revenue,
                  sum(quantity) as units, count(distinct invoice) as orders
           from stg_lines where line_type = 'sale' and sale_date between ? and ?
           group by 1 order by gross_revenue desc limit ?""",
        [start, end, min(int(n), 100)],
        db,
    )
    return df.to_dict("records")


def revenue_by_country(start: str, end: str, n: int = 10, db: Path = WAREHOUSE) -> list[dict]:
    # share is of ALL countries' revenue (computed before the limit), not just the top n shown.
    df = _q(
        """select country, round(sum(amount), 2) as gross_revenue, count(distinct invoice) as orders,
                  count(distinct customer) as customers,
                  round(sum(amount) / sum(sum(amount)) over (), 4) as share
           from stg_lines where line_type = 'sale' and sale_date between ? and ?
           group by 1 order by gross_revenue desc limit ?""",
        [start, end, min(int(n), 100)],
        db,
    )
    return df.to_dict("records")


def segment_summary(db: Path = WAREHOUSE) -> list[dict]:
    return _q(
        """select abc, xyz, count(*) as products, round(sum(revenue_52w), 2) as revenue_52w,
                  round(avg(cv), 2) as avg_cv
           from sku_segments group by 1, 2 order by 1, 2""",
        db=db,
    ).to_dict("records")


def data_quality(db: Path = WAREHOUSE) -> list[dict]:
    df = _q("select * from data_quality", db=db)
    return df.astype(object).where(df.notna(), None).to_dict("records")  # NaN is not valid JSON
