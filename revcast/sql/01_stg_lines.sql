-- Every invoice line, de-duplicated and labelled with what it really is.
create or replace table stg_lines as
with src as (
    select distinct * from read_parquet('{{staged}}')   -- the export repeats some lines exactly
)
select
    row_number() over (order by timestamp, invoice, sku, quantity) as line_id,
    invoice, sku, description, quantity, unit_price, timestamp,
    cast(timestamp as date)      as sale_date,
    customer, country,
    quantity * unit_price        as amount,
    case
        when not regexp_matches(sku, '{{sku_regex}}')                       then 'non_product'   -- postage, fees, manual
        when starts_with(invoice, '{{cancel_prefix}}') and quantity < 0      then 'cancellation'
        when unit_price <= 0 or quantity = 0                                 then 'adjustment'
        when quantity > 0                                                    then 'sale'
        else 'adjustment'                                                    -- stock corrections
    end as line_type
from src;
