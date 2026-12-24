-- Net units per product per week (weeks start on Monday), with zero weeks filled in:
-- many products sell only now and then, and the zeros are part of their demand.
create or replace table weekly_sku_demand as
with net as (
    select sku, date_trunc('week', sale_date) as week, sum(quantity) as units, sum(amount) as revenue
    from stg_lines where line_type = 'sale' group by 1, 2
    union all
    select sku, date_trunc('week', attributed_date), -sum(units), -sum(amount)
    from cancellations
    where regexp_matches(sku, '{{sku_regex}}')
    group by 1, 2
),
agg as (
    select sku, week, greatest(sum(units), 0) as units, greatest(sum(revenue), 0) as revenue
    from net group by 1, 2
),
bounds as (
    select sku, min(week) as first_week from agg where units > 0 group by 1
),
last_full_week as (
    -- the final week in the data is incomplete, so stop at the week before it
    select max(date_trunc('week', sale_date)) - interval 7 day as w from stg_lines
),
grid as (
    select b.sku, cast(unnest(generate_series(b.first_week, (select w from last_full_week), interval 7 day)) as date) as week
    from bounds as b
)
select g.sku, g.week, coalesce(a.units, 0) as units, coalesce(a.revenue, 0) as revenue
from grid as g left join agg as a on a.sku = g.sku and a.week = g.week
order by 1, 2;
