"""
=============================================================================
Phase 3 — Customer Lifetime Value (LTV) per cohort & segment
=============================================================================
Definition used:
  LTV(cohort_c, month_m) = sum_of_net_revenue(cohort_c, months 0..m)
                         / cohort_size_at_month_0

This is the "cumulative revenue per originally-acquired customer" curve.
It includes customers who churned (their contribution stops at their last
purchase) — that's the honest definition for cohort LTV.

Comparisons:
  - LTV @ month 6    : fair across cohorts with >= 6 months observed
  - LTV @ month 11   : only Dec-2010 and Jan-2011 reach this
  - Decomposition    : LTV = avg_active_customers_share * avg_monthly_spend
                     ≈ retention * spend_intensity

Caveats:
  - Dec-2011 month is truncated (9 days) and inflates noise at far end.
  - B2B cohorts have small denominators (1-21 customers) → noisy.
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

# Cohort assignment
first_purchase = df.groupby("CustomerID")["InvoiceMonth"].min().rename("CohortMonth")
df = df.merge(first_purchase, on="CustomerID", how="left")
df["MonthsSince"] = (df["InvoiceMonth"] - df["CohortMonth"]).apply(lambda x: x.n)

# ---------------------------------------------------------------------------
# Build LTV matrix per segment
# ---------------------------------------------------------------------------
def build_ltv(seg_df):
    rev = (seg_df.groupby(["CohortMonth", "MonthsSince"])["Revenue"]
                 .sum()
                 .unstack(fill_value=0))
    cohort_size = (seg_df.groupby("CohortMonth")["CustomerID"].nunique())
    # Cumulative revenue divided by initial cohort size
    cum_rev = rev.cumsum(axis=1)
    ltv = cum_rev.divide(cohort_size, axis=0)
    return rev, cum_rev, ltv, cohort_size

b2b_df    = df[df["CustomerSegment"]=="B2B"]
retail_df = df[df["CustomerSegment"]=="Retail"]

rev_b2b, cum_b2b, ltv_b2b, size_b2b       = build_ltv(b2b_df)
rev_ret, cum_ret, ltv_ret, size_ret       = build_ltv(retail_df)
rev_all, cum_all, ltv_all, size_all       = build_ltv(df)

# Align columns
all_months = sorted(set(ltv_b2b.columns) | set(ltv_ret.columns))
ltv_b2b = ltv_b2b.reindex(columns=all_months)
ltv_ret = ltv_ret.reindex(columns=all_months)
ltv_all = ltv_all.reindex(columns=all_months)

print("=" * 78)
print("LTV MATRIX — B2B  (cumulative revenue per acquired customer, £)")
print("=" * 78)
print(ltv_b2b.round(2).to_string())

print()
print("=" * 78)
print("LTV MATRIX — Retail")
print("=" * 78)
print(ltv_ret.round(2).to_string())

# ---------------------------------------------------------------------------
# Plateau estimates — fair month-6 comparison
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("LTV @ month 6 — fair comparison across mature cohorts")
print("=" * 78)
mature_cohorts_b2b = [c for c in ltv_b2b.index if 6 in ltv_b2b.columns
                      and pd.notna(ltv_b2b.loc[c, 6]) and ltv_b2b.loc[c, 6] > 0
                      and size_b2b.get(c, 0) >= 3]
mature_cohorts_ret = [c for c in ltv_ret.index if 6 in ltv_ret.columns
                      and pd.notna(ltv_ret.loc[c, 6]) and ltv_ret.loc[c, 6] > 0
                      and size_ret.get(c, 0) >= 5]

m6_b2b = pd.Series({c: ltv_b2b.loc[c, 6] for c in mature_cohorts_b2b})
m6_ret = pd.Series({c: ltv_ret.loc[c, 6] for c in mature_cohorts_ret})

print(f"\nB2B    @ month 6  (cohorts: {len(m6_b2b)}, mean cohort_size: {size_b2b[m6_b2b.index].mean():.1f}):")
print(m6_b2b.round(2).to_string())
print(f"  mean LTV @ m6: £{m6_b2b.mean():,.2f}")

print(f"\nRetail @ month 6  (cohorts: {len(m6_ret)}, mean cohort_size: {size_ret[m6_ret.index].mean():.1f}):")
print(m6_ret.round(2).to_string())
print(f"  mean LTV @ m6: £{m6_ret.mean():,.2f}")

# ---------------------------------------------------------------------------
# 12-month LTV — only Dec-2010 reaches month 12
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("LTV @ month 12 — only Dec-2010 cohort reaches this point")
print("=" * 78)
dec10 = pd.Period("2010-12","M")
ltv12_b2b = ltv_b2b.loc[dec10, 12] if 12 in ltv_b2b.columns else None
ltv12_ret = ltv_ret.loc[dec10, 12] if 12 in ltv_ret.columns else None
print(f"  Dec-2010 B2B    LTV @ m12: £{ltv12_b2b:,.2f}  (cohort size: {size_b2b[dec10]})")
print(f"  Dec-2010 Retail LTV @ m12: £{ltv12_ret:,.2f}  (cohort size: {size_ret[dec10]})")

# ---------------------------------------------------------------------------
# Calibration check vs Matheus's predictions
# ---------------------------------------------------------------------------
pred_b2b   = 5080
pred_ret   = 847
pred_ratio = 6.0

print()
print("=" * 78)
print("CALIBRATION — Matheus's predictions vs reality")
print("=" * 78)
real_ratio_m6 = m6_b2b.mean() / m6_ret.mean()
real_ratio_m12 = ltv12_b2b / ltv12_ret
print(f"\n  Prediction 1 — LTV B2B    (12m): £{pred_b2b:,.2f}")
print(f"    Real (Dec-2010 cohort, m12): £{ltv12_b2b:,.2f}  | Δ £{ltv12_b2b-pred_b2b:+,.2f}")
print(f"    Ratio real/predicted: {ltv12_b2b/pred_b2b:.2f}×")
print(f"\n  Prediction 2 — LTV Retail (12m): £{pred_ret:,.2f}")
print(f"    Real (Dec-2010 cohort, m12): £{ltv12_ret:,.2f}  | Δ £{ltv12_ret-pred_ret:+,.2f}")
print(f"    Ratio real/predicted: {ltv12_ret/pred_ret:.2f}×")
print(f"\n  Prediction 3 — Ratio B2B/Retail: {pred_ratio}×")
print(f"    Real ratio @ month 6 : {real_ratio_m6:.2f}×")
print(f"    Real ratio @ month 12: {real_ratio_m12:.2f}×")

# ---------------------------------------------------------------------------
# Decomposition: LTV = avg_orders_per_customer × avg_order_value
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("LTV DECOMPOSITION (segment-level, full window)")
print("=" * 78)
def decompose(seg_df, label):
    customers = seg_df["CustomerID"].nunique()
    invoices  = seg_df["InvoiceNo"].nunique()
    revenue   = seg_df["Revenue"].sum()
    avg_orders     = invoices / customers
    avg_order_val  = revenue / invoices
    avg_rev_cust   = revenue / customers
    print(f"\n  {label}")
    print(f"    customers          : {customers:>7,}")
    print(f"    invoices           : {invoices:>7,}")
    print(f"    revenue            : £{revenue:>15,.2f}")
    print(f"    avg orders/customer: {avg_orders:>10.2f}")
    print(f"    avg order value    : £{avg_order_val:>14,.2f}")
    print(f"    avg revenue/cust   : £{avg_rev_cust:>14,.2f}  "
          f"= {avg_orders:.2f} × £{avg_order_val:,.2f}")

decompose(b2b_df,    "B2B")
decompose(retail_df, "Retail")

# ---------------------------------------------------------------------------
# Plot — cumulative LTV trajectories per cohort, side by side
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=False)

# Color cohorts oldest-to-newest with viridis
cohort_list = list(ltv_all.index)
cmap = plt.cm.get_cmap("viridis", len(cohort_list))

for ax, mat, size, title, ylim in [
    (axes[0], ltv_b2b, size_b2b, f"B2B — cumulative LTV per cohort\n(predicted £{pred_b2b:,.0f})", None),
    (axes[1], ltv_ret, size_ret, f"Retail — cumulative LTV per cohort\n(predicted £{pred_ret:,.0f})", None),
]:
    for i, c in enumerate(mat.index):
        row = mat.loc[c].dropna()
        if len(row) == 0: continue
        n = size.get(c, 0)
        if n < 3: continue
        ax.plot(row.index, row.values,
                marker="o", markersize=4, lw=1.6,
                color=cmap(i), label=f"{c}  (n={n})")
    ax.set_xlabel("Months since acquisition")
    ax.set_ylabel("Cumulative LTV (£ per acquired customer)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(ls=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8, ncol=2)

fig.suptitle(
    f"LTV trajectories — B2B plateau ~£{m6_b2b.mean():,.0f} @ m6  |  "
    f"Retail plateau ~£{m6_ret.mean():,.0f} @ m6  |  "
    f"Ratio {real_ratio_m6:.2f}×",
    fontsize=13, fontweight="bold", y=1.02
)
plt.tight_layout()
fig_path = f"{OUT_DIR}/phase3_ltv_trajectories.png"
plt.savefig(fig_path, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved: {fig_path}")

# Save matrices
ltv_b2b.to_csv(f"{OUT_DIR}/ltv_b2b.csv")
ltv_ret.to_csv(f"{OUT_DIR}/ltv_retail.csv")
ltv_all.to_csv(f"{OUT_DIR}/ltv_allin.csv")
print(f"Saved LTV matrices.")
