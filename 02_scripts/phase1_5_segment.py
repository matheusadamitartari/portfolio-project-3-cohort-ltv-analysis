"""
=============================================================================
Phase 1.5 — Apply Decision Y(c)/option II:
B2B vs Retail segmentation by avg_invoice_value threshold.
=============================================================================

DECISION Y — option II
----------------------
Rule        : CustomerSegment = "B2B" if avg_invoice_value >= £1,000 else "Retail"
Threshold   : £1,000 — chosen as a defensible round number that sits on the
              empirical cliff between high-frequency retail customers
              (avg ~£500, e.g. CustomerID 15311 with 118 invoices) and
              clearly wholesale-shaped customers (avg £1k+, e.g. 18102, 17450).
Expected    : ~2.23% of customers (~87) classified as B2B, contributing
              ~20.56% of revenue.
Why single-feature: avg_invoice_value has a much lighter tail than
              units_per_invoice (max/p99 ratio of 4x vs 52x), making it the
              more stable, more interpretable basis for segmentation.
              Single-feature is also easier to defend in interview: one
              sentence explanation, one number to justify.

Output      : online_retail_clean.csv (overwritten) gains a new column
              CustomerSegment ∈ {"B2B", "Retail"}.
=============================================================================
"""
import pandas as pd
from pathlib import Path

SRC = "/sessions/blissful-brave-fermat/mnt/outputs/online_retail_clean.csv"
OUT = "/sessions/blissful-brave-fermat/mnt/outputs/online_retail_clean.csv"

THRESHOLD = 1000.0

df = pd.read_csv(SRC, parse_dates=["InvoiceDate"])

# Compute avg_invoice_value per customer
cust_agg = df.groupby("CustomerID").agg(
    revenue=("Revenue", "sum"),
    n_invoices=("InvoiceNo", "nunique"),
)
cust_agg["avg_invoice_value"] = cust_agg["revenue"] / cust_agg["n_invoices"]

# Segment assignment
cust_agg["CustomerSegment"] = (cust_agg["avg_invoice_value"] >= THRESHOLD).map(
    {True: "B2B", False: "Retail"}
)

# Map back onto the transactional dataset
df = df.merge(
    cust_agg[["CustomerSegment"]],
    left_on="CustomerID", right_index=True, how="left"
)
assert df["CustomerSegment"].isnull().sum() == 0, "Some rows did not get a segment!"

# ---------------------------------------------------------------------------
# Sanity reporting
# ---------------------------------------------------------------------------
print("=" * 72)
print(f"SEGMENTATION applied  (threshold: avg_invoice_value >= £{THRESHOLD:,.0f})")
print("=" * 72)

seg_summary = df.groupby("CustomerSegment").agg(
    customers=("CustomerID", "nunique"),
    invoices=("InvoiceNo", "nunique"),
    rows=("Quantity", "size"),
    revenue=("Revenue", "sum"),
)
total_cust = seg_summary["customers"].sum()
total_rev = seg_summary["revenue"].sum()
seg_summary["pct_customers"] = (seg_summary["customers"]/total_cust*100).round(2)
seg_summary["pct_revenue"]   = (seg_summary["revenue"]/total_rev*100).round(2)
seg_summary["avg_rev_per_cust"] = (seg_summary["revenue"]/seg_summary["customers"]).round(2)
print(seg_summary.to_string())

# Sanity: B2B's avg_invoice_value should all be >= threshold
b2b_ids = cust_agg[cust_agg["CustomerSegment"]=="B2B"].index
ret_ids = cust_agg[cust_agg["CustomerSegment"]=="Retail"].index
assert (cust_agg.loc[b2b_ids, "avg_invoice_value"] >= THRESHOLD).all()
assert (cust_agg.loc[ret_ids, "avg_invoice_value"] <  THRESHOLD).all()
print(f"\n  Sanity: B2B all >= £{THRESHOLD:,.0f}  |  Retail all < £{THRESHOLD:,.0f}  OK")

# Cross-check known top customers from yesterday
known_b2b   = [18102, 17450, 17511, 16684]      # expected B2B
known_retail= [15311, 13089]                     # expected Retail (high-freq)
print(f"\n  Known B2B-like customers (expected B2B):")
for cid in known_b2b:
    if cid in cust_agg.index:
        s = cust_agg.loc[cid, "CustomerSegment"]
        v = cust_agg.loc[cid, "avg_invoice_value"]
        print(f"    {cid}: £{v:>8.2f}  ->  {s}")
print(f"  Known high-frequency retail customers (expected Retail):")
for cid in known_retail:
    if cid in cust_agg.index:
        s = cust_agg.loc[cid, "CustomerSegment"]
        v = cust_agg.loc[cid, "avg_invoice_value"]
        print(f"    {cid}: £{v:>8.2f}  ->  {s}")

# Save
df.to_csv(OUT, index=False, na_rep="")
print(f"\nSaved: {OUT}  ({Path(OUT).stat().st_size/1024/1024:.2f} MB)")
print(f"Final shape: {df.shape}")
print(f"Columns    : {list(df.columns)}")
