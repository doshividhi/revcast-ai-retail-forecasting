"""Build the DuckDB warehouse from a client's staged data by running sql/*.sql in order."""

from __future__ import annotations

from pathlib import Path

import duckdb

from .config import WAREHOUSE, ClientConfig

SQL_DIR = Path(__file__).resolve().parent / "sql"


def build(cfg: ClientConfig, staged: Path, db_path: Path = WAREHOUSE) -> dict[str, int]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    params = {
        "staged": str(staged).replace("'", "''"),
        "sku_regex": cfg.rules.product_sku_regex.replace("'", "''"),
        "cancel_prefix": cfg.rules.cancellation_prefix.replace("'", "''"),
    }
    with duckdb.connect(str(db_path)) as con:
        # Outputs of `revcast forecast` describe the old data: drop them so nothing stale is served.
        for t in ("forecast_revenue_daily", "backtest_revenue", "backtest_demand", "inventory_plan"):
            con.execute(f"drop table if exists {t}")
        total = con.sql(f"select count(*) from read_parquet('{params['staged']}')").fetchall()[0][0]
        unique = con.sql(
            f"select count(*) from (select distinct * from read_parquet('{params['staged']}'))"
        ).fetchall()[0][0]
        params["duplicates"] = str(total - unique)
        for path in sorted(SQL_DIR.glob("*.sql")):
            sql = path.read_text()
            for key, value in params.items():
                sql = sql.replace("{{" + key + "}}", value)
            con.execute(sql)
        tables = [r[0] for r in con.sql("select table_name from information_schema.tables").fetchall()]
        return {t: con.sql(f"select count(*) from {t}").fetchall()[0][0] for t in sorted(tables)}
