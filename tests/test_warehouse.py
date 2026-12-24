import duckdb


def q(db, sql):
    with duckdb.connect(str(db), read_only=True) as con:
        return con.sql(sql).fetchall()


def test_every_refund_is_matched_to_an_earlier_sale(warehouse):
    unmatched, early = q(
        warehouse,
        "select count(*) filter (where not matched), "
        "count(*) filter (where matched and attributed_date > cast(cancelled_at as date)) "
        "from cancellations",
    )[0]
    assert unmatched == 0 and early == 0


def test_net_is_gross_minus_cancelled(warehouse):
    gap = q(warehouse, "select max(abs(net_revenue - (gross_revenue - cancelled_revenue))) from daily_revenue")[0][0]
    assert gap < 1e-6


def test_calendar_has_no_gaps_and_closed_days_are_marked(warehouse):
    days, span, sunday_open = q(
        warehouse,
        """
        select count(*), datediff('day', min(date), max(date)) + 1,
               count(*) filter (where dayofweek(date) = 0 and is_open)
        from daily_revenue""",
    )[0]
    assert days == span
    assert sunday_open == 0


def test_revenue_ties_out_between_layers(warehouse):
    daily, monthly = q(
        warehouse, "select (select sum(net_revenue) from daily_revenue), (select sum(net_revenue) from monthly_revenue)"
    )[0]
    assert abs(daily - monthly) < 0.01


def test_weekly_demand_fills_zero_weeks(warehouse):
    per_sku = q(warehouse, "select count(distinct week) from weekly_sku_demand group by sku")
    assert len({n for (n,) in per_sku}) == 1


def test_every_product_gets_one_segment(warehouse):
    bad = q(warehouse, "select count(*) from sku_segments where abc not in ('A','B','C') or xyz not in ('X','Y','Z')")
    assert bad[0][0] == 0
