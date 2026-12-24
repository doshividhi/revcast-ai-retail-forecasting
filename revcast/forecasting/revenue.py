"""Daily revenue forecasting, 28 days ahead, with an honest rolling backtest.

Six approaches, from a one-line baseline to machine learning:

    Seasonal naive   each day = the same weekday last week (the baseline to beat)
    AutoETS          exponential smoothing with weekly seasonality (statsforecast)
    AutoARIMA        seasonal ARIMA, orders picked automatically (statsforecast)
    Prophet          trend + weekly + yearly seasonality + UK holidays
    LightGBM         gradient boosting on calendar features and lags of 28+ days
    Ensemble         average of ETS, Prophet and LightGBM

Backtest: the last 6 windows of 28 days. Each window is forecast using only data before
it (an expanding window), the way the model would be used for real. Scores:

    WAPE       total absolute error / total actual revenue (the error as a share of revenue)
    MASE       error relative to the seasonal-naive model's in-sample error (< 1 beats it)
    28-day     error on the window's total: what finance sees for a month-ahead forecast
    coverage   how often the actual fell inside the 80% prediction interval (target: 80%)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

HORIZON = 28
N_WINDOWS = 6
LEVEL = 80  # prediction interval, %
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


@dataclass
class Forecast:
    mean: np.ndarray
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None


# ------------------------------------------------------------------ features
def calendar(dates: pd.DatetimeIndex, closed_weekdays: list[int]) -> pd.DataFrame:
    """Things known in advance about any future day."""
    uk = holidays.country_holidays("GB", years=range(dates.year.min() - 1, dates.year.max() + 2))
    xmas = pd.to_datetime([f"{y}-12-25" for y in dates.year])
    f = pd.DataFrame(index=dates)
    f["dow"] = dates.dayofweek
    f["closed_weekday"] = dates.dayofweek.isin(closed_weekdays).astype(int)
    f["holiday"] = [int(d in uk) for d in dates.date]
    f["day_of_month"] = dates.day
    f["week_of_year"] = dates.isocalendar().week.astype(int).to_numpy()
    f["month"] = dates.month
    f["days_to_christmas"] = (xmas - dates).days
    # the shop closes over Christmas and New Year
    f["xmas_closure"] = (((dates.month == 12) & (dates.day >= 23)) | ((dates.month == 1) & (dates.day <= 3))).astype(
        int
    )
    return f


def lgb_frame(y: pd.Series, dates: pd.DatetimeIndex, closed_weekdays: list[int]) -> pd.DataFrame:
    """Calendar + lag features. Every lag is at least 28 days, so a whole 28-day window
    can be forecast at once without feeding predictions back in (a 'direct' forecast)."""
    full = pd.Series(y.reindex(dates).to_numpy(), index=dates)
    f = calendar(dates, closed_weekdays)
    for lag in (28, 35, 42, 49, 364):
        f[f"lag_{lag}"] = full.shift(lag)
    shifted = full.shift(HORIZON)
    f["mean_28d_before"] = shifted.rolling(28).mean()
    f["mean_same_dow_8w"] = full.shift(HORIZON).groupby(dates.dayofweek).transform(lambda s: s.rolling(8).mean())
    return f


# ------------------------------------------------------------------ models
def seasonal_naive(train: pd.Series, h: int) -> Forecast:
    from statsforecast.models import SeasonalNaive

    return _sf(SeasonalNaive(season_length=7), train, h)


def auto_ets(train: pd.Series, h: int) -> Forecast:
    from statsforecast.models import AutoETS

    return _sf(AutoETS(season_length=7), train, h)


def auto_arima(train: pd.Series, h: int) -> Forecast:
    from statsforecast.models import AutoARIMA

    return _sf(AutoARIMA(season_length=7), train, h)


def _sf(model, train: pd.Series, h: int) -> Forecast:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(train.to_numpy(dtype=float))
        out = model.predict(h=h, level=[LEVEL])
    return Forecast(out["mean"], out[f"lo-{LEVEL}"], out[f"hi-{LEVEL}"])


def prophet(train: pd.Series, h: int, closed_weekdays: list[int]) -> Forecast:
    from prophet import Prophet

    logging.getLogger("prophet").setLevel(logging.ERROR)  # the <730 days note is expected here

    df = pd.DataFrame({"ds": train.index, "y": train.to_numpy()})
    future_dates = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=h, freq="D")
    cal = calendar(train.index.append(future_dates), closed_weekdays)
    m = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
        interval_width=LEVEL / 100,
        seasonality_mode="additive",
    )
    m.add_country_holidays("UK")
    m.add_regressor("xmas_closure")
    m.add_regressor("closed_weekday")
    df = df.join(cal[["xmas_closure", "closed_weekday"]].reset_index(drop=True))
    m.fit(df)
    fut = pd.DataFrame({"ds": future_dates}).join(
        cal.loc[future_dates, ["xmas_closure", "closed_weekday"]].reset_index(drop=True)
    )
    p = m.predict(fut)
    return Forecast(p["yhat"].to_numpy(), p["yhat_lower"].to_numpy(), p["yhat_upper"].to_numpy())


LGB_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=10,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
    random_state=0,
)


def lightgbm(train: pd.Series, h: int, closed_weekdays: list[int]) -> Forecast:
    """Point forecast from LightGBM; the 80% interval comes from split-conformal prediction:
    refit on all but the last 28 days, measure how wrong that model was on those 28 days,
    and use the 80th percentile of its absolute errors as the interval half-width.
    (Quantile regression alone gave intervals that held the truth only 64% of the time.)"""
    future = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=h, freq="D")
    frame = lgb_frame(train, train.index.append(future), closed_weekdays)
    X, y = frame.loc[train.index], train
    ok = X["lag_28"].notna()  # the first 28 days have no lag history
    X, y = X[ok], y[ok]

    calib = X.index >= X.index[-1] - pd.Timedelta(days=h - 1)
    probe = lgb.LGBMRegressor(**LGB_PARAMS).fit(X[~calib], y[~calib])
    resid = np.abs(y[calib].to_numpy() - probe.predict(X[calib]))
    open_days = X.loc[calib, "closed_weekday"].to_numpy() == 0
    half_width = float(np.quantile(resid[open_days], LEVEL / 100)) if open_days.any() else 0.0

    model = lgb.LGBMRegressor(**LGB_PARAMS).fit(X, y)
    X_future = frame.loc[future]
    mean = np.maximum(model.predict(X_future), 0)
    closed = X_future["closed_weekday"].to_numpy() == 1
    mean = np.where(closed, 0.0, mean)  # a closed day earns nothing
    lo = np.where(closed, 0.0, np.maximum(mean - half_width, 0))
    hi = np.where(closed, 0.0, mean + half_width)
    return Forecast(mean, lo, hi)


def model_registry(closed_weekdays: list[int]) -> dict:
    return {
        "Seasonal naive": lambda tr, h: seasonal_naive(tr, h),
        "AutoETS": lambda tr, h: auto_ets(tr, h),
        "AutoARIMA": lambda tr, h: auto_arima(tr, h),
        "Prophet": lambda tr, h: prophet(tr, h, closed_weekdays),
        "LightGBM": lambda tr, h: lightgbm(tr, h, closed_weekdays),
    }


ENSEMBLE_OF = ("AutoETS", "Prophet", "LightGBM")


# ------------------------------------------------------------------ evaluation
def score(y: np.ndarray, f: Forecast, scale: float) -> dict:
    err = f.mean - y
    out = {
        "wape": float(np.abs(err).sum() / np.abs(y).sum()),
        "mae": float(np.abs(err).mean()),
        "mase": float(np.abs(err).mean() / scale),
        "bias": float(err.sum() / y.sum()),
        "total_error": float(abs(f.mean.sum() - y.sum()) / y.sum()),
    }
    if f.lo is not None:
        out["coverage"] = float(np.mean((y >= f.lo) & (y <= f.hi)))
    return out


def backtest(
    series: pd.Series,
    closed_weekdays: list[int],
    h: int = HORIZON,
    n_windows: int = N_WINDOWS,
    models: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (scores per model per window, forecasts per day)."""
    registry = model_registry(closed_weekdays)
    names = models or list(registry)
    series = series.asfreq("D").fillna(0.0)
    rows, preds = [], []
    for w in range(n_windows):
        cut = len(series) - h * (n_windows - w)
        train, test = series.iloc[:cut], series.iloc[cut : cut + h]
        y = test.to_numpy()
        # MASE scale: in-sample error of "same weekday last week"
        scale = float(np.mean(np.abs(train.to_numpy()[7:] - train.to_numpy()[:-7])))
        window_preds = {}
        for name in names:
            f = registry[name](train, h)
            window_preds[name] = f
            rows.append({"model": name, "window": w, "start": str(test.index[0].date()), **score(y, f, scale)})
        if all(n in window_preds for n in ENSEMBLE_OF):
            parts = [window_preds[n] for n in ENSEMBLE_OF]
            ens = Forecast(
                np.mean([p.mean for p in parts], axis=0),
                np.mean([p.lo for p in parts], axis=0),
                np.mean([p.hi for p in parts], axis=0),
            )
            window_preds["Ensemble"] = ens
            rows.append({"model": "Ensemble", "window": w, "start": str(test.index[0].date()), **score(y, ens, scale)})
        for name, f in window_preds.items():
            preds.append(
                pd.DataFrame(
                    {
                        "date": test.index,
                        "window": w,
                        "model": name,
                        "actual": y,
                        "forecast": f.mean,
                        "lo": f.lo,
                        "hi": f.hi,
                    }
                )
            )
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    s = scores.groupby("model").agg(
        wape=("wape", "mean"),
        mase=("mase", "mean"),
        total_error=("total_error", "mean"),
        bias=("bias", "mean"),
        coverage=("coverage", "mean"),
    )
    return s.sort_values("wape")
