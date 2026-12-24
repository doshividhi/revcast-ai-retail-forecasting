-- Match each cancelled line to the order it cancels: the same customer's most recent
-- earlier purchase of the same product (an ASOF join). Revenue is then taken off the
-- day of the original sale, so a cancelled bulk order never looks like real demand.
-- Cancellations with no match (no customer id, or the sale predates the data) are
-- taken off on the day they happened.
create or replace table cancellations as
select
    c.line_id,
    c.sku,
    c.customer,
    c.timestamp                              as cancelled_at,
    -c.quantity                              as units,
    -c.amount                                as amount,
    s.line_id                                as original_line_id,
    coalesce(s.sale_date, c.sale_date)       as attributed_date,
    s.line_id is not null                    as matched
from (select * from stg_lines where line_type = 'cancellation') as c
asof left join (select * from stg_lines where line_type = 'sale') as s
    on c.customer = s.customer and c.sku = s.sku and c.timestamp >= s.timestamp;
