-- Small tables the API, the copilot and the notebook query directly.
create or replace table monthly_revenue as
select date_trunc('month', date)::date as month, sum(net_revenue) as net_revenue,
       sum(gross_revenue) as gross_revenue, sum(cancelled_revenue) as cancelled_revenue,
       sum(orders) as orders, sum(units) as units
from daily_revenue group by 1 order by 1;

create or replace table country_revenue as
select country, date_trunc('month', sale_date)::date as month, sum(amount) as gross_revenue,
       count(distinct invoice) as orders, count(distinct customer) as customers
from stg_lines where line_type = 'sale' group by 1, 2;

create or replace table product_revenue as
select sku, any_value(description) as description, date_trunc('month', sale_date)::date as month,
       sum(amount) as gross_revenue, sum(quantity) as units, count(distinct invoice) as orders
from stg_lines where line_type = 'sale' group by 1, 3;

create or replace table data_quality as
select line_type, count(*) as lines, round(sum(amount), 2) as amount
from stg_lines group by 1
union all select 'duplicate_lines_removed', {{duplicates}}, null
union all select 'cancellations_matched_to_order', count(*) filter (where matched), null from cancellations
union all select 'cancellations_unmatched', count(*) filter (where not matched), null from cancellations;
