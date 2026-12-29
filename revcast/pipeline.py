"""The forecasting pipeline: backtest every model, log it all to MLflow, register the champion,
and write next-period forecasts plus an inventory plan back to the warehouse.

    revcast forecast            (see cli.py)

MLflow layout (local SQLite store in mlflow-store/, browse it with `revcast mlflow-ui`):
    experiment "revenue-daily"   one run per model: WAPE, MASE, interval coverage, per-window scores
    experiment "demand-weekly"   one run per model: WAPE overall and per XYZ class
    registered model "revenue_forecaster", alias "champion": the model the API serves
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import warnings
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd

from .config import REPORTS, ROOT, WAREHOUSE, ClientConfig
from .forecasting import demand, revenue

log = logging.getLogger("revcast")
MLFLOW_DIR = Path(os.getenv("REVCAST_MLFLOW_DIR", ROOT / "mlflow-store"))
TRACKING_URI = f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"  # forward slashes, also on Windows
REGISTERED = "revenue_forecaster"
CHAMPION_CANDIDATES = ("LightGBM", "Ensemble", "Prophet", "AutoETS")
# A year for the 364-day lag and yearly seasonality, plus the 6 backtest windows of 28 days.
MIN_DAYS = 365 + revenue.N_WINDOWS * revenue.HORIZON


class NotEnoughHistory(ValueError):
    pass


def _experiment(name: str) -> None:
    """Create experiments with artifacts next to the database, so the folder is self-contained."""
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(MLFLOW_DIR / "mlartifacts" / name).as_uri())
    mlflow.set_experiment(name)


def daily_series(con) -> pd.Series:
    s = con.sql("select date, net_revenue from daily_revenue order by 1").df().set_index("date")["net_revenue"]
    s.index = pd.to_datetime(s.index)
    return s.asfreq("D").fillna(0.0)


class RevenueForecaster(mlflow.pyfunc.PythonModel):
    """What gets registered and served: give it a horizon, get daily forecasts with an 80% interval.

    It retrains its chosen method on the full history once, at load time (seconds for these
    models), so a served forecast always starts the day after the latest data.
    """

    def load_context(self, context):
        cfg = json.loads(Path(context.artifacts["config"]).read_text())
        self.method, self.closed = cfg["method"], cfg["closed_weekdays"]
        self.history = pd.read_parquet(context.artifacts["history"])["net_revenue"]
        self.history.index = pd.to_datetime(self.history.index)
        self.history = self.history.asfreq("D").fillna(0.0)
        self.forecast = forecast_revenue(self.history, self.method, self.closed, revenue.HORIZON)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        horizon = int(model_input["horizon"].iloc[0])
        if not 1 <= horizon <= revenue.HORIZON:
            raise ValueError(f"horizon must be between 1 and {revenue.HORIZON} days")
        return self.forecast.iloc[:horizon].reset_index()


def forecast_revenue(history: pd.Series, method: str, closed: list[int], h: int) -> pd.DataFrame:
    registry = revenue.model_registry(closed)
    names = revenue.ENSEMBLE_OF if method == "Ensemble" else (method,)
    parts = [registry[n](history, h) for n in names]
    dates = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=h, freq="D", name="date")
    return pd.DataFrame(
        {
            "forecast": np.mean([p.mean for p in parts], axis=0),
            "lo80": np.mean([p.lo for p in parts], axis=0),
            "hi80": np.mean([p.hi for p in parts], axis=0),
        },
        index=dates,
    ).clip(lower=0)


def run(cfg: ClientConfig, db: Path = WAREHOUSE, register: bool = True) -> dict:
    warnings.filterwarnings("ignore")
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    REPORTS.mkdir(exist_ok=True)
    closed = cfg.rules.closed_weekdays
    with duckdb.connect(str(db), read_only=True) as con:
        series = daily_series(con)
        if len(series) < MIN_DAYS:
            raise NotEnoughHistory(
                f"{cfg.name} has {len(series)} days of data; forecasting needs at least {MIN_DAYS} "
                "(a year of history plus the backtest). The warehouse, analytics and API still work."
            )
        demand_preds, segments, demand_history = demand.backtest(con)

    # ---------------------------------------------------------------- revenue backtest
    rev_scores, rev_preds = revenue.backtest(series, closed)
    rev_summary = revenue.summarize(rev_scores)
    _experiment("revenue-daily")
    for model, row in rev_summary.iterrows():
        with mlflow.start_run(run_name=model):
            mlflow.log_params(
                {
                    "model": model,
                    "horizon_days": revenue.HORIZON,
                    "windows": revenue.N_WINDOWS,
                    "interval_level": revenue.LEVEL,
                    "client": cfg.name,
                }
            )
            mlflow.log_metrics({k: float(v) for k, v in row.items() if pd.notna(v)})
            for _, w in rev_scores[rev_scores["model"] == model].iterrows():
                mlflow.log_metric("wape_by_window", float(w["wape"]), step=int(w["window"]))

    # ---------------------------------------------------------------- demand backtest
    demand_table = demand.wape_table(demand_preds)
    _experiment("demand-weekly")
    for model, row in demand_table.iterrows():
        with mlflow.start_run(run_name=model):
            mlflow.log_params(
                {
                    "model": model,
                    "horizon_weeks": demand.H,
                    "windows": demand.N_WINDOWS,
                    "products": int(demand_preds["unique_id"].nunique()),
                    "client": cfg.name,
                }
            )
            mlflow.log_metrics({k: float(v) for k, v in row.items() if pd.notna(v)})
    best_demand = demand_table.index[0]
    stock = demand.safety_stock(demand_preds, demand_history, "LightGBM (global)")

    # ---------------------------------------------------------------- champion + registry
    candidates = rev_summary.loc[[m for m in CHAMPION_CANDIDATES if m in rev_summary.index]]
    # The champion must give honest intervals (coverage within 10 points of target), then lowest WAPE.
    honest = candidates[(candidates["coverage"] - revenue.LEVEL / 100).abs() <= 0.10]
    champion = (honest if len(honest) else candidates)["wape"].idxmin()
    next_28 = forecast_revenue(series, champion, closed, revenue.HORIZON)

    run_info = {}
    if register:
        _experiment("revenue-daily")
        with mlflow.start_run(run_name=f"champion: {champion}") as r, tempfile.TemporaryDirectory() as tmp:
            hist_path, cfg_path = Path(tmp) / "history.parquet", Path(tmp) / "config.json"
            series.to_frame("net_revenue").to_parquet(hist_path)
            cfg_path.write_text(json.dumps({"method": champion, "closed_weekdays": closed}))
            mlflow.log_params({"champion": champion, "client": cfg.name})
            mlflow.log_metrics({k: float(v) for k, v in rev_summary.loc[champion].items() if pd.notna(v)})
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=RevenueForecaster(),
                artifacts={"history": str(hist_path), "config": str(cfg_path)},
                code_paths=[str(Path(__file__).resolve().parent)],
                input_example=pd.DataFrame({"horizon": [7]}),
                registered_model_name=REGISTERED,
            )
            client = mlflow.MlflowClient()
            client.set_registered_model_alias(REGISTERED, "champion", info.registered_model_version)
            run_info = {"run_id": r.info.run_id, "version": info.registered_model_version}

    # ---------------------------------------------------------------- write results back
    generated = datetime.now(UTC).replace(tzinfo=None)
    sku_next = _next_demand_forecast(demand_history)
    plan = _inventory_plan(sku_next, stock["table"], segments)
    with duckdb.connect(str(db)) as con:
        con.register("f", next_28.reset_index().assign(model=champion, generated_at=generated))
        con.execute("create or replace table forecast_revenue_daily as select * from f")
        con.register("s", rev_scores)
        con.execute("create or replace table backtest_revenue as select * from s")
        con.register("d", demand_table.reset_index())
        con.execute("create or replace table backtest_demand as select * from d")
        con.register("p", plan)
        con.execute("create or replace table inventory_plan as select * from p")

    summary = {
        "generated_at": generated.isoformat(timespec="seconds"),
        "client": cfg.name,
        "revenue": {
            "champion": champion,
            "backtest": rev_summary.round(4).to_dict("index"),
            "windows": sorted(rev_scores["start"].unique().tolist()),
            "next_28_days_total": round(float(next_28["forecast"].sum()), 2),
        },
        "demand": {
            "best_model": best_demand,
            "products_backtested": int(demand_preds["unique_id"].nunique()),
            "new_products_skipped": int((~segments["backtested"]).sum()),
            "backtest": demand_table.round(4).to_dict("index"),
            "safety_stock": {k: v for k, v in stock.items() if k != "table"},
        },
        "registry": run_info,
    }
    (REPORTS / "forecast_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    _charts(rev_preds, rev_summary, demand_table, champion)
    return summary


def _next_demand_forecast(history: pd.DataFrame) -> pd.DataFrame:
    """Next 4 weeks for every backtested product, from one LightGBM model trained on all history."""
    feats = demand._features(history)
    last = feats["ds"].max()
    future_weeks = pd.date_range(last + pd.Timedelta(weeks=1), periods=demand.H, freq="7D")
    skus = feats["unique_id"].unique()
    future = pd.DataFrame([(s, w) for s in skus for w in future_weeks], columns=["unique_id", "ds"]).assign(y=np.nan)
    allf = demand._features(pd.concat([history[["unique_id", "ds", "y"]], future], ignore_index=True))
    train = allf[allf["y"].notna() & allf["lag_4"].notna()]
    model = demand.lgb.LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.3,
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        verbose=-1,
        random_state=0,
    )
    model.fit(train[demand.LGB_FEATURES], train["y"])
    fut = allf[allf["ds"].isin(future_weeks)].copy()
    fut["forecast"] = np.maximum(model.predict(fut[demand.LGB_FEATURES]), 0)
    return fut[["unique_id", "ds", "forecast"]]


def _inventory_plan(next4: pd.DataFrame, stock: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    agg = next4.groupby("unique_id")["forecast"].agg(forecast_4w="sum").reset_index()
    plan = agg.merge(stock[["unique_id", "ss_forecast", "price"]], on="unique_id", how="left")
    plan = plan.merge(segments[["sku", "description", "xyz"]], left_on="unique_id", right_on="sku").drop(columns="sku")
    plan["safety_stock_units"] = plan["ss_forecast"].round()
    # Reorder point for a 2-week lead time: expected demand over the lead time + safety stock.
    plan["reorder_point_units"] = (plan["forecast_4w"] / 2 + plan["safety_stock_units"]).round()
    plan["stock_value_at_reorder_gbp"] = (plan["reorder_point_units"] * plan["price"]).round(2)
    plan = plan.rename(columns={"unique_id": "sku"}).drop(columns="ss_forecast")
    plan["forecast_4w"] = plan["forecast_4w"].round(1)
    plan["price"] = plan["price"].round(2)
    return plan[
        [
            "sku",
            "description",
            "xyz",
            "forecast_4w",
            "safety_stock_units",
            "reorder_point_units",
            "price",
            "stock_value_at_reorder_gbp",
        ]
    ].sort_values("forecast_4w", ascending=False)


def _charts(rev_preds: pd.DataFrame, rev_summary: pd.DataFrame, demand_table: pd.DataFrame, champion: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick

    ink, ink2, grid, blue, gray = "#191919", "#666666", "#e7e7e7", "#257de0", "#9a9a9a"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c2c2c2",
            "xtick.color": ink2,
            "ytick.color": ink2,
            "axes.labelcolor": ink2,
            "axes.grid": True,
            "grid.color": grid,
            "axes.axisbelow": True,
        }
    )
    gbp = mtick.FuncFormatter(lambda x, _: f"£{x / 1e3:.0f}k")

    # 1) The champion's backtest: forecasts vs actual, with the 80% interval.
    p = rev_preds[(rev_preds["model"] == champion) & (rev_preds["window"] >= 3)].sort_values("date")
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=150)
    ax.fill_between(p["date"], p["lo"], p["hi"], color=blue, alpha=0.15, lw=0, label="80% interval")
    ax.plot(p["date"], p["actual"], color=gray, lw=1.2, marker="o", ms=2.5, label="Actual")
    ax.plot(p["date"], p["forecast"], color=blue, lw=2, label=f"{champion} forecast")
    for d in p.groupby("window")["date"].min().iloc[1:]:
        ax.axvline(d, color="#c2c2c2", lw=1, ls="--")
    ax.yaxis.set_major_formatter(gbp)
    fig.suptitle(
        f"Daily revenue backtest: last 3 of 6 windows, each forecast 28 days ahead ({champion})",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=ink,
    )
    ax.legend(frameon=False, ncols=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(REPORTS / "revenue_backtest.png")
    plt.close(fig)

    # 2) Model comparison: daily WAPE (lower is better).
    s = rev_summary.sort_values("wape", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    bars = ax.barh(s.index, s["wape"], color=[blue if m != "Seasonal naive" else gray for m in s.index], height=0.6)
    for b, v in zip(bars, s["wape"], strict=True):
        ax.text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{v:.1%}", va="center", color=ink)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlim(0, s["wape"].max() * 1.18)
    ax.set_xlabel("Daily forecast error (WAPE), mean of 6 windows. Lower is better")
    fig.suptitle("Revenue models vs. 'same weekday last week'", x=0.01, ha="left", fontweight="bold", color=ink)
    fig.tight_layout()
    fig.savefig(REPORTS / "revenue_models.png")
    plt.close(fig)

    # 3) Product demand: error by variability class (small multiples, one per class).
    classes = [c for c in ("wape_X", "wape_Y", "wape_Z") if c in demand_table.columns]
    order = demand_table.sort_values("wape_all").index[::-1]
    fig, axes = plt.subplots(1, len(classes), figsize=(11, 3.4), dpi=150, sharey=True)
    titles = {"wape_X": "X: steady", "wape_Y": "Y: variable", "wape_Z": "Z: erratic"}
    for ax, c in zip(axes, classes, strict=True):
        vals = demand_table.loc[order, c]
        ax.barh(order, vals, color=[gray if m == "Naive" else blue for m in order], height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.0%}", va="center", color=ink, fontsize=9)
        ax.set_title(titles[c], loc="left", fontweight="bold", color=ink)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.set_xlim(0, 1.0)
    fig.suptitle(
        "Weekly product demand: forecast error (WAPE) by demand variability",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=ink,
    )
    fig.tight_layout()
    fig.savefig(REPORTS / "demand_by_class.png")
    plt.close(fig)
