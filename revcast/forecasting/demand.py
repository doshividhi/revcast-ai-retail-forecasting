"""Weekly unit demand per product, 4 weeks ahead, and the safety stock it implies.

Scope: the A products (the ones making the first 80% of revenue). Many of them sell in
bursts with empty weeks between, so besides the usual baselines we use methods built
for intermittent demand:

    Naive            next weeks = last week
    4-week average   next weeks = average of the last 4 weeks
    Croston          separately smooths order size and time between orders
    TSB              like Croston, but lets demand fade if a product stops selling
    AutoETS          exponential smoothing per product
    LightGBM         ONE model trained across all products (a "global" model): it learns
                     shared patterns such as the Christmas ramp-up from every product at once

Backtest: the last 3 windows of 4 weeks (mid-Sep to early Dec 2011, the peak season).
Score: WAPE = total absolute error / total units, overall and per XYZ class.
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

H = 4
N_WINDOWS = 3


MIN_WEEKS = 26  # newer products don't have enough history to backtest fairly


def load(con, abc: str = "A") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weekly demand for products in an ABC class that have at least MIN_WEEKS of history."""
    seg = con.sql(
        "select sku, description, abc, xyz, revenue_52w, units_52w from sku_segments where abc = ?", params=[abc]
    ).df()
    df = con.sql(
        "select sku as unique_id, week as ds, units as y, revenue from weekly_sku_demand "
        "where sku in (select sku from sku_segments where abc = ?) order by 1, 2",
        params=[abc],
    ).df()
    df["ds"] = pd.to_datetime(df["ds"])
    weeks = df.groupby("unique_id")["ds"].transform("count")
    df = df[weeks >= MIN_WEEKS]
    seg = seg.assign(backtested=seg["sku"].isin(df["unique_id"]))
    return df, seg


# ------------------------------------------------------------------ statistical models
def stats_backtest(df: pd.DataFrame) -> pd.DataFrame:
    from statsforecast import StatsForecast
    from statsforecast.models import TSB, AutoETS, CrostonClassic, Naive, WindowAverage

    models = [
        Naive(),
        WindowAverage(window_size=4, alias="4-week average"),
        CrostonClassic(alias="Croston"),
        TSB(alpha_d=0.2, alpha_p=0.2, alias="TSB"),
        AutoETS(season_length=1, alias="AutoETS"),
    ]
    sf = StatsForecast(models=models, freq="W-MON", n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = sf.cross_validation(df=df[["unique_id", "ds", "y"]], h=H, step_size=H, n_windows=N_WINDOWS)
    return cv.reset_index() if "unique_id" not in cv.columns else cv


# ------------------------------------------------------------------ global LightGBM
def _features(df: pd.DataFrame) -> pd.DataFrame:
    """Per product and week. Every lag is >= 4 weeks so the next 4 weeks can be forecast directly."""
    d = df.sort_values(["unique_id", "ds"]).copy()
    g = d.groupby("unique_id")["y"]
    for lag in (4, 5, 6, 8, 12, 52):
        d[f"lag_{lag}"] = g.shift(lag)
    lagged = g.shift(H)
    d["mean_4w"] = lagged.groupby(d["unique_id"]).transform(lambda s: s.rolling(4, min_periods=1).mean())
    d["mean_12w"] = lagged.groupby(d["unique_id"]).transform(lambda s: s.rolling(12, min_periods=1).mean())
    d["share_weeks_selling_12w"] = (
        (lagged > 0).groupby(d["unique_id"]).transform(lambda s: s.rolling(12, min_periods=1).mean())
    )
    d["weeks_listed"] = d.groupby("unique_id").cumcount()
    d["week_of_year"] = d["ds"].dt.isocalendar().week.astype(int).to_numpy()
    d["sku"] = d["unique_id"].astype("category")
    return d


LGB_FEATURES = [
    "lag_4",
    "lag_5",
    "lag_6",
    "lag_8",
    "lag_12",
    "lag_52",
    "mean_4w",
    "mean_12w",
    "share_weeks_selling_12w",
    "weeks_listed",
    "week_of_year",
    "sku",
]


def lgb_backtest(df: pd.DataFrame) -> pd.DataFrame:
    feats = _features(df)
    weeks = np.sort(feats["ds"].unique())
    out = []
    for w in range(N_WINDOWS):
        start = weeks[len(weeks) - H * (N_WINDOWS - w)]
        test_weeks = weeks[(weeks >= start)][:H]
        train = feats[(feats["ds"] < start) & feats["lag_4"].notna()]
        test = feats[feats["ds"].isin(test_weeks)]
        model = lgb.LGBMRegressor(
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
        model.fit(train[LGB_FEATURES], train["y"])
        out.append(
            pd.DataFrame(
                {
                    "unique_id": test["unique_id"].to_numpy(),
                    "ds": test["ds"].to_numpy(),
                    "cutoff": start - np.timedelta64(7, "D"),
                    "y": test["y"].to_numpy(),
                    "LightGBM (global)": np.maximum(model.predict(test[LGB_FEATURES]), 0),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ evaluation
MODELS = ["Naive", "4-week average", "Croston", "TSB", "AutoETS", "LightGBM (global)"]


def backtest(con) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df, seg = load(con)
    cv = stats_backtest(df)
    cv["ds"], cv["cutoff"] = pd.to_datetime(cv["ds"]), pd.to_datetime(cv["cutoff"])
    lg = lgb_backtest(df)
    lg["ds"], lg["cutoff"] = pd.to_datetime(lg["ds"]), pd.to_datetime(lg["cutoff"])
    both = cv.merge(lg.drop(columns=["y", "cutoff"]), on=["unique_id", "ds"], how="inner")
    both = both.merge(seg[["sku", "xyz"]], left_on="unique_id", right_on="sku").drop(columns="sku")
    return both, seg, df


def wape_table(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        e = (preds[m] - preds["y"]).abs()
        row = {
            "model": m,
            "wape_all": e.sum() / preds["y"].sum(),
            "bias": (preds[m] - preds["y"]).sum() / preds["y"].sum(),
        }
        for cls, g in preds.groupby("xyz"):
            row[f"wape_{cls}"] = (g[m] - g["y"]).abs().sum() / g["y"].sum()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").sort_values("wape_all")


# ------------------------------------------------------------------ safety stock
def safety_stock(
    preds: pd.DataFrame, history: pd.DataFrame, model: str, service: float = 0.95, lead_weeks: int = 2
) -> dict:
    """Compare two ways of sizing safety stock for a target service level.

    classic:   z * (std of weekly demand) * sqrt(lead time), planning on average demand
    forecast:  z * (std of this model's weekly forecast errors) * sqrt(lead time), planning on the forecast

    The error spread is measured on the first two backtest windows and the policies are
    tested on the third, so the service level achieved is out of sample.
    """
    z = norm.ppf(service)
    cutoffs = np.sort(preds["cutoff"].unique())
    learn, test = preds[preds["cutoff"].isin(cutoffs[:-1])], preds[preds["cutoff"] == cutoffs[-1]]
    test_start = test["ds"].min()
    past = history[(history["ds"] < test_start) & (history["ds"] >= test_start - pd.Timedelta(weeks=52))]
    price = (history.groupby("unique_id")["revenue"].sum() / history.groupby("unique_id")["y"].sum()).rename("price")

    stats = (
        pd.DataFrame(
            {
                "sd_demand": past.groupby("unique_id")["y"].std(),
                "mean_demand_12w": past[past["ds"] >= test_start - pd.Timedelta(weeks=12)]
                .groupby("unique_id")["y"]
                .mean(),
                "sd_error": (learn[model] - learn["y"]).groupby(learn["unique_id"]).std(),
            }
        )
        .join(price)
        .fillna(0)
    )
    stats["ss_classic"] = z * stats["sd_demand"] * np.sqrt(lead_weeks)
    stats["ss_forecast"] = z * stats["sd_error"] * np.sqrt(lead_weeks)

    # Test: two lead-time periods (weeks 1-2 and 3-4) in the last window.
    test = test.sort_values(["unique_id", "ds"]).copy()
    test["period"] = test.groupby("unique_id").cumcount() // lead_weeks
    per = test.groupby(["unique_id", "period"]).agg(actual=("y", "sum"), forecast=(model, "sum")).reset_index()
    per = per.join(stats, on="unique_id")
    per["covered_classic"] = per["actual"] <= per["mean_demand_12w"] * lead_weeks + per["ss_classic"]
    per["covered_forecast"] = per["actual"] <= per["forecast"] + per["ss_forecast"]
    value = lambda col: float((stats[col] * stats["price"]).sum())  # noqa: E731
    return {
        "target_service": service,
        "lead_time_weeks": lead_weeks,
        "products": int(len(stats)),
        "classic": {
            "safety_stock_value_gbp": round(value("ss_classic")),
            "service_achieved": round(float(per["covered_classic"].mean()), 3),
        },
        "forecast_based": {
            "safety_stock_value_gbp": round(value("ss_forecast")),
            "service_achieved": round(float(per["covered_forecast"].mean()), 3),
        },
        "table": stats.reset_index().rename(columns={"index": "unique_id"}),
    }
