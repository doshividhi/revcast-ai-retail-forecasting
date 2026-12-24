-- ABC/XYZ classes over the last 52 full weeks: the standard way planners decide how
-- much care each product's forecast deserves.
--   ABC by revenue: A = the products making the first 80% of revenue, B = the next 15%, C = the rest
--   XYZ by demand variability (coefficient of variation of weekly units):
--     X < 0.5 (steady), Y 0.5-1.0 (variable), Z > 1.0 (erratic or intermittent)
create or replace table sku_segments as
with last52 as (
    select * from weekly_sku_demand
    where week > (select max(week) from weekly_sku_demand) - interval 52 week
),
stats as (
    select
        sku,
        sum(revenue)                                    as revenue_52w,
        sum(units)                                      as units_52w,
        avg(units)                                      as mean_weekly_units,
        stddev_pop(units)                               as sd_weekly_units,
        count(*)                                        as weeks_listed,
        count(*) filter (where units > 0)               as weeks_with_sales
    from last52 group by 1
    having sum(units) > 0
),
ranked as (
    select *,
        sum(revenue_52w) over (order by revenue_52w desc rows unbounded preceding)
            / sum(revenue_52w) over () as cum_share
    from stats
)
select
    r.sku,
    any_value(l.description)                                           as description,
    r.revenue_52w, r.units_52w, r.mean_weekly_units, r.sd_weekly_units,
    r.weeks_listed, r.weeks_with_sales,
    r.sd_weekly_units / nullif(r.mean_weekly_units, 0)                 as cv,
    r.weeks_listed / nullif(r.weeks_with_sales, 0)                     as avg_demand_interval,
    case when r.cum_share <= 0.80 then 'A' when r.cum_share <= 0.95 then 'B' else 'C' end as abc,
    case when r.sd_weekly_units / nullif(r.mean_weekly_units, 0) < 0.5 then 'X'
         when r.sd_weekly_units / nullif(r.mean_weekly_units, 0) <= 1.0 then 'Y' else 'Z' end as xyz
from ranked as r
left join stg_lines as l on l.sku = r.sku and l.line_type = 'sale'
group by r.sku, r.revenue_52w, r.units_52w, r.mean_weekly_units, r.sd_weekly_units,
         r.weeks_listed, r.weeks_with_sales, r.cum_share;
