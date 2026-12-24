-- One row per calendar day, including days the shop was closed (revenue 0).
create or replace table daily_revenue as
with sales as (
    select sale_date as date, sum(amount) as gross_revenue, sum(quantity) as units,
           count(distinct invoice) as orders, count(distinct customer) as customers
    from stg_lines where line_type = 'sale' group by 1
),
cancelled as (
    select attributed_date as date, sum(amount) as cancelled_revenue from cancellations group by 1
),
calendar as (
    select cast(unnest(generate_series(min(sale_date), max(sale_date), interval 1 day)) as date) as date
    from stg_lines
)
select
    c.date,
    coalesce(s.gross_revenue, 0)                                   as gross_revenue,
    coalesce(x.cancelled_revenue, 0)                               as cancelled_revenue,
    coalesce(s.gross_revenue, 0) - coalesce(x.cancelled_revenue, 0) as net_revenue,
    coalesce(s.units, 0)                                           as units,
    coalesce(s.orders, 0)                                          as orders,
    coalesce(s.customers, 0)                                       as customers,
    coalesce(s.orders, 0) > 0                                      as is_open
from calendar as c
left join sales as s using (date)
left join cancelled as x using (date)
order by c.date;
