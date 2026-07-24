"""
=============================================================================
Phase 2 — Seasonality check on Nov/2011 spike
Goal: confirm or refute that the cross-cohort retention spike in Nov/2011
is driven by Holiday/Christmas seasonality, not a cohort coincidence.
=============================================================================
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = "/sessions/blissful-brave-fermat/mnt/outputs/online_retail_clean.csv"
OUT_DIR = "/sessions/blissful-brave-fermat/mnt/outputs"

df = pd.read_csv(SRC, parse_dates=["InvoiceDate"])
df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")

# Per-month aggregates
m = df.groupby("InvoiceMonth").agg(
    revenue=("Revenue", "sum"),
    transactions=("InvoiceNo", "nunique"),
    rows=("Quantity", "size"),
    units=("Quantity", "sum"),
    active_customers=("CustomerID", "nunique"),
).round(2)

# Days-in-month for each period (so we can compute per-day rates fairly)
m["days_in_month"] = [p.asfreq("D","end").day for p in m.index]
# Last month is truncated to 9 days
m.loc[pd.Period("2011-12","M"), "days_in_month"] = 9

m["rev_per_day"]   = (m["revenue"]/m["days_in_month"]).round(2)
m["txn_per_day"]   = (m["transactions"]/m["days_in_month"]).round(2)
m["cust_per_day"]  = (m["active_customers"]/m["days_in_month"]).round(2)

print("=" * 88)
print("Per-month aggregates (UK identifiable, all segments)")
print("=" * 88)
print(m.to_string())

# Compare Nov/2011 vs all-other-months baseline
nov11 = m.loc[pd.Period("2011-11","M")]
others = m.drop(pd.Period("2011-11","M"))
# Drop Dec/2011 from baseline because it's truncated
others = others.drop(pd.Period("2011-12","M"))

print()
print("=" * 88)
print("Nov-2011 vs baseline (other 12 months, excluding truncated Dec-2011)")
print("=" * 88)

def lift(name, nov_val, baseline_vals):
    base_mean = baseline_vals.mean()
    base_std  = baseline_vals.std()
    z = (nov_val - base_mean) / base_std if base_std > 0 else float("nan")
    print(f"  {name:24s}  Nov-2011 = {nov_val:>14,.2f}  | "
          f"baseline mean = {base_mean:>13,.2f}  | "
          f"lift = {(nov_val/base_mean-1)*100:+6.1f}%  | z = {z:+.2f}")

lift("revenue (£)",          nov11["revenue"],          others["revenue"])
lift("revenue / day (£)",    nov11["rev_per_day"],      others["rev_per_day"])
lift("transactions",         nov11["transactions"],     others["transactions"])
lift("txn / day",            nov11["txn_per_day"],      others["txn_per_day"])
lift("active customers",     nov11["active_customers"], others["active_customers"])
lift("customers / day",      nov11["cust_per_day"],     others["cust_per_day"])
lift("units sold",           nov11["units"],            others["units"])

# Top categories in Nov/2011 vs baseline (proxy for "what was being bought")
print()
print("=" * 88)
print("Top StockCodes by Nov-2011 revenue — and how Nov-2011 compares to monthly avg")
print("=" * 88)
nov_df = df[df["InvoiceMonth"] == pd.Period("2011-11","M")]
others_df = df[(df["InvoiceMonth"] != pd.Period("2011-11","M")) &
               (df["InvoiceMonth"] != pd.Period("2011-12","M"))]

top_nov = nov_df.groupby(["StockCode","Description"])["Revenue"].sum().nlargest(15)

n_other_months = others_df["InvoiceMonth"].nunique()
others_monthly_avg = (others_df.groupby(["StockCode","Description"])["Revenue"].sum() / n_other_months)

cmp = pd.DataFrame({
    "nov_2011_rev": top_nov,
    "monthly_avg_other": others_monthly_avg.reindex(top_nov.index).fillna(0),
})
cmp["lift_vs_avg"] = ((cmp["nov_2011_rev"]/cmp["monthly_avg_other"]) - 1).round(2)
print(cmp.round(2).to_string())

# ---------------------------------------------------------------------------
# Visual: monthly bars
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

for ax, col, ylab, color in [
    (axes[0], "rev_per_day",  "Revenue per day (£)", "#4C72B0"),
    (axes[1], "txn_per_day",  "Transactions per day", "#55A868"),
    (axes[2], "cust_per_day", "Active customers per day", "#C44E52"),
]:
    bars = ax.bar([str(p) for p in m.index], m[col], color=color, edgecolor="white")
    # highlight Nov-11 and grey-out Dec-11 (truncated)
    for i, p in enumerate(m.index):
        if p == pd.Period("2011-11","M"):
            bars[i].set_color("#E78A30")
        if p == pd.Period("2011-12","M"):
            bars[i].set_color("#BBBBBB")
            bars[i].set_hatch("//")
    base_mean = others[col].mean()
    ax.axhline(base_mean, ls="--", color="grey", lw=1,
               label=f"baseline mean = {base_mean:,.1f}")
    ax.set_ylabel(ylab)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", ls=":", alpha=0.4)

axes[2].set_xlabel("Month")
axes[2].tick_params(axis="x", rotation=45)
axes[0].set_title(
    "Nov-2011 surge across revenue, transactions and active customers — "
    "consistent with Holiday seasonality\n(Dec-2011 hatched: only 9 days observed)",
    fontsize=12, fontweight="bold")
plt.tight_layout()
fig_path = f"{OUT_DIR}/phase2_seasonality_nov2011.png"
plt.savefig(fig_path, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved: {fig_path}")

m.to_csv(f"{OUT_DIR}/monthly_aggregates.csv")
print(f"Saved: monthly_aggregates.csv")
