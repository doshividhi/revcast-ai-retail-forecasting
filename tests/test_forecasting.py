import numpy as np
import pandas as pd
import pytest

from revcast.forecasting import demand, revenue


def test_scores_on_a_known_example():
    actual = np.array([10.0, 0.0, 20.0, 30.0])
    fc = np.array([12.0, 0.0, 18.0, 30.0])
    s = revenue.score(actual, revenue.Forecast(fc, fc - 1, fc + 3), scale=4.0)
    assert s["wape"] == pytest.approx(4 / 60)
    assert s["mae"] == pytest.approx(1.0)
    assert s["mase"] == pytest.approx(0.25)
    assert s["total_error"] == pytest.approx(0.0)
    assert s["coverage"] == pytest.approx(0.75)  # 10 is outside [11, 15]


def test_revenue_features_only_use_the_past():
    idx = pd.date_range("2020-01-01", periods=500, freq="D")
    y = pd.Series(np.arange(500, dtype=float), index=idx)
    f = revenue.lgb_frame(y, idx, closed_weekdays=[5])
    row = f.loc[idx[400]]
    assert row["lag_28"] == y.iloc[400 - 28]
    assert row["mean_28d_before"] == pytest.approx(y.iloc[400 - 55 : 400 - 27].mean())  # all 28+ days old
    # Changing the last 28 days must not change any feature of the next day: no leakage.
    y2 = y.copy()
    y2.iloc[373:401] = -999
    assert f.loc[idx[400]].equals(revenue.lgb_frame(y2, idx, closed_weekdays=[5]).loc[idx[400]])


def test_demand_features_only_use_the_past():
    weeks = pd.date_range("2021-01-04", periods=60, freq="7D")
    df = pd.DataFrame({"unique_id": "A", "ds": weeks, "y": np.arange(60, dtype=float), "revenue": 0.0})
    f = demand._features(df).reset_index(drop=True)
    assert f.loc[30, "lag_4"] == 26
    assert f.loc[30, "mean_4w"] == pytest.approx(np.mean([23, 24, 25, 26]))
    assert set(c for c in demand.LGB_FEATURES if c.startswith("lag_")) <= {f"lag_{k}" for k in (4, 5, 6, 8, 12, 52)}


def test_calendar_marks_christmas_closure_and_closed_weekday():
    cal = revenue.calendar(pd.date_range("2010-12-20", "2011-01-05"), closed_weekdays=[5])
    assert cal.loc["2010-12-25", "xmas_closure"] == 1
    assert cal.loc["2011-01-05", "xmas_closure"] == 0
    assert cal.loc["2010-12-25", "closed_weekday"] == 1  # a Saturday


def test_short_history_gets_a_clear_message(warehouse, sample_cfg):
    from revcast.pipeline import NotEnoughHistory, run

    with pytest.raises(NotEnoughHistory, match="needs at least"):
        run(sample_cfg, db=warehouse, register=False)
