"""Generate and execute notebooks/01_revenue_analysis.ipynb (so its charts show on GitHub)."""

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Revenue analysis: UK online gift retailer, Dec 2009 – Dec 2011

**Questions:** How is revenue trending? When does it come in? How much is lost to cancellations?
Who and what drives it, and which products can we actually forecast?

Data: 1,067,371 invoice lines ([UCI Online Retail II](https://doi.org/10.24432/C5CG6D), CC0), cleaned and
modelled in DuckDB by `revcast build` (SQL in `revcast/sql/`). Every number below is a SQL query on that warehouse."""),
    code("""import duckdb
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

con = duckdb.connect("../data/warehouse.duckdb", read_only=True)
sql = lambda q: con.sql(q).df()

BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True})
gbp = mtick.FuncFormatter(lambda x, _: f"£{x/1e6:.1f}M" if x >= 1e6 else f"£{x/1e3:.0f}k")"""),
    md("## 1. What cleaning changed\nRaw exports are messy. Each fix is a rule in SQL, not a manual edit."),
    code("""sql("select * from data_quality")"""),
    md("""- **34,335 exact duplicate lines** were removed.
- **Cancellations are matched to the order they undo** (an ASOF join on customer and product), then taken off the
  *original* sale date. 90% of cancellations match.
- Postage, bank charges, Amazon fees and manual adjustments are kept out of product revenue."""),
    code("""big = sql(\"\"\"
    select c.cancelled_at::date as cancelled_on, s.sale_date as ordered_on, s.description, c.units, round(c.amount) as amount
    from cancellations c join stg_lines s on s.line_id = c.original_line_id
    order by c.amount desc limit 5\"\"\")
big"""),
    md("""The two largest "sales" in the data (80,995 and 74,215 units) were **cancelled the same day**. Counted as
revenue, they would have been the two biggest days in the dataset. Netted out, they disappear. Any forecast
trained on the raw data would have learned from two fake spikes."""),
    md("## 2. Revenue trend"),
    code("""m = sql("select month, net_revenue from monthly_revenue where month < '2011-12-01'")
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.bar(m["month"], m["net_revenue"], width=20, color=BLUE)
ax.yaxis.set_major_formatter(gbp)
ax.set_title("Net revenue per month (Dec 2011 is partial and left out)")
plt.show()
yoy = sql(\"\"\"select sum(net_revenue) filter (where month between '2010-12-01' and '2011-11-01') as last_12,
                     sum(net_revenue) filter (where month between '2009-12-01' and '2010-11-01') as prior_12
              from monthly_revenue\"\"\").iloc[0]
print(f"Last 12 months £{yoy.last_12/1e6:.2f}M vs prior 12 £{yoy.prior_12/1e6:.2f}M: "
      f"{100*(yoy.last_12/yoy.prior_12-1):+.1f}% year on year")"""),
    md("""**Flat year on year (+2.2%), with a big autumn peak both years.** Growth isn't the story here.
Seasonality is."""),
    md("## 3. When revenue comes in"),
    code("""wd = sql(\"\"\"select dayname(date) as day, dayofweek(date) as dow, avg(net_revenue) as avg_revenue
             from daily_revenue where date between '2010-12-01' and '2011-11-30' group by 1, 2 order by
             case when dow = 0 then 7 else dow end\"\"\")
season = sql(\"\"\"select sum(net_revenue) filter (where month(date) in (9, 10, 11)) / sum(net_revenue) as share
                 from daily_revenue where date between '2010-12-01' and '2011-11-30'\"\"\").iloc[0, 0]
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(wd["day"].str[:3], wd["avg_revenue"], color=[GRAY if d == 6 else BLUE for d in wd["dow"]])
ax.yaxis.set_major_formatter(gbp)
ax.set_title("Average revenue by weekday (Dec 2010 – Nov 2011)")
plt.show()
print(f"Sep–Nov brings in {season:.1%} of the year's revenue (3 months = 25% if it were even).")"""),
    md("""- **Thursday is the busiest day. There's almost no trade on Saturday**, so the shop's week is Sunday to Friday.
- **Sep–Nov is 37.6% of the year.** Christmas stock is bought in the autumn, so staffing, stock and cash planning
  should peak in September, not December.

These two patterns are exactly what the forecasting models have to capture (weekly and yearly seasonality)."""),
    md("## 4. Cancellations"),
    code("""c = sql(\"\"\"select date_trunc('month', date)::date as month, sum(cancelled_revenue) / sum(gross_revenue) as rate
             from daily_revenue where date < '2011-12-01' group by 1 order by 1\"\"\")
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(c["month"], c["rate"], color=ORANGE, lw=2, marker="o", ms=4)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_title("Share of gross revenue cancelled, by month of the original order")
plt.show()
overall = sql("select sum(cancelled_revenue) / sum(gross_revenue) from daily_revenue").iloc[0, 0]
print(f"Overall {overall:.2%} of gross revenue was cancelled.")"""),
    md("""3.65% of gross revenue is cancelled overall, and the spikes come from a few huge orders entered by mistake.
**Recommendation:** flag any order above, say, 5,000 units for a human check before it hits the books."""),
    md("## 5. Who buys"),
    code("""cust = sql(\"\"\"with c as (select customer, sum(amount) as r from stg_lines
                              where line_type = 'sale' and customer is not null group by 1)
               select r from c order by r desc\"\"\")
cum = cust["r"].cumsum() / cust["r"].sum()
x = (pd.Series(range(1, len(cum) + 1)) / len(cum)).to_numpy()
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(x, cum.to_numpy(), color=BLUE, lw=2)
ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0)); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("Share of customers (largest first)"); ax.set_ylabel("Share of revenue")
ax.set_title("Revenue concentration across customers")
plt.show()
print(f"The top 10% of customers bring {cum.iloc[int(len(cum)*0.1)-1]:.1%} of revenue.")
sql(\"\"\"select country, round(sum(amount)) as gross_revenue, count(distinct customer) as customers
       from stg_lines where line_type = 'sale' group by 1 order by 2 desc limit 6\"\"\")"""),
    md("""**The top 10% of customers bring 63.9% of revenue.** Many of them are wholesalers, so losing a handful
would hurt more than any seasonal dip. A key-account watchlist (revenue at risk if their orders drop) would be
a cheap, high-value next step. The UK is 85.5% of product revenue."""),
    md("## 6. What sells, and what can be forecast"),
    code("""seg = sql("select abc, xyz, count(*) as products, sum(revenue_52w) as revenue from sku_segments group by 1, 2")
matrix = seg.pivot(index="abc", columns="xyz", values="products").fillna(0).astype(int)
rev = seg.pivot(index="abc", columns="xyz", values="revenue").fillna(0)
share = (rev / rev.values.sum()).round(3)
display(matrix.rename_axis(index="ABC (revenue)", columns="XYZ (variability)"))
display(share.rename_axis(index="ABC (revenue)", columns="XYZ (variability)").style.format("{:.1%}"))"""),
    md("""- **A products (top 80% of revenue): 836 of 3,878.**
- **Only 32 of them are steady (X).** Most A products are variable (Y) or erratic (Z), so naive
  "same as last week" planning would be risky for the products that matter most.
- 1,971 C/Z products (erratic, low value) aren't worth hand-tuned forecasts. Simple rules and a little safety stock
  are enough.

This decides the forecasting set-up in `revcast/forecasting/`: careful models for total revenue and A products,
methods built for intermittent demand (Croston/TSB) for erratic ones, and safety stock sized by each product's
forecast error."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
out = ROOT / "notebooks" / "01_revenue_analysis.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
