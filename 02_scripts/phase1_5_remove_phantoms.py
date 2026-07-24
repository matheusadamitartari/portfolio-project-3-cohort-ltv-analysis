"""
=============================================================================
Phase 1.5 — Apply Decision X1: remove phantom customers (net_revenue <= 0)
=============================================================================

DECISION X1
-----------
Observed : 49 customers (1.24% of the UK identifiable base) end with
           net_revenue <= 0 over the dataset window.
Evidence : Aggregating Quantity * UnitPrice per CustomerID and inspecting
           the breakdown shows most of these customers have sales_rows = 0
           and only cancel_rows > 0. Pattern is consistent with: the
           original purchase was recorded with CustomerID null (already
           dropped in #5) while the cancellation was processed with the
           CustomerID attached. The remaining history is mutilated.
Decision : Drop these 49 customers entirely. Rationale:
            (a) LTV is undefined or negative for them.
            (b) They would enter the cohort matrix on a "first purchase"
                date that may actually be a cancellation event.
            (c) They would pollute the RFM 'low value' segment with
                non-comparable customers.
           Revenue lost is effectively zero (already <= 0 by definition);
           customer-base loss is 1.24%.

This script reads the Phase-1 cleaned file and writes the Phase-1.5 file.
=============================================================================
"""
import pandas as pd
from pathlib import Path

SRC = "/sessions/blissful-brave-fermat/mnt/outputs/online_retail_clean.csv"
OUT = "/sessions/blissful-brave-fermat/mnt/outputs/online_retail_clean.csv"  # overwrite

df = pd.read_csv(SRC, parse_dates=["InvoiceDate"])
n0, rev0, cust0, inv0 = len(df), df["Revenue"].sum(), df["CustomerID"].nunique(), df["InvoiceNo"].nunique()

print("=" * 72)
print("INPUT (Phase 1 cleaned)")
print("=" * 72)
print(f"  rows      : {n0:,}")
print(f"  revenue   : {rev0:,.2f}")
print(f"  customers : {cust0:,}")
print(f"  invoices  : {inv0:,}")

# Identify phantom customers
net_by_cust = df.groupby("CustomerID")["Revenue"].sum()
phantoms = net_by_cust[net_by_cust <= 0].index
print(f"\n  Phantom customers (net <= 0): {len(phantoms)}")
print(f"  Their combined net revenue   : {net_by_cust[phantoms].sum():,.2f}")
print(f"  Their combined row count     : {df[df['CustomerID'].isin(phantoms)].shape[0]:,}")

# Apply X1
df_clean = df[~df["CustomerID"].isin(phantoms)].copy()

n1, rev1, cust1, inv1 = len(df_clean), df_clean["Revenue"].sum(), df_clean["CustomerID"].nunique(), df_clean["InvoiceNo"].nunique()

print()
print("=" * 72)
print("AFTER X1")
print("=" * 72)
print(f"  rows      : {n1:>9,}  (-{n0-n1:,})")
print(f"  revenue   : {rev1:>13,.2f}  ({(rev1-rev0):+,.2f} change)")
print(f"  customers : {cust1:>9,}  (-{cust0-cust1})")
print(f"  invoices  : {inv1:>9,}  (-{inv0-inv1})")

# Sanity
assert (df_clean.groupby("CustomerID")["Revenue"].sum() > 0).all(), "Some customer still has net <= 0!"
print(f"\n  Sanity: all surviving customers have net_revenue > 0  OK")

# Re-export
df_clean.to_csv(OUT, index=False, na_rep="")
print(f"\nSaved: {OUT}")
print(f"Size : {Path(OUT).stat().st_size/1024/1024:.2f} MB")
