"""
=============================================================================
Project 3 — From Churn to Value: A Cohort-Based LTV Analysis in E-commerce
Phase 1 — Dataset Cleaning & Preparation
Author: Matheus Adami Tartari
Dataset: UCI Online Retail (UK e-commerce, 01-Dec-2010 to 09-Dec-2011)
=============================================================================

CLEANING DECISIONS (analyst-led, with business rationale)
---------------------------------------------------------
#5  CustomerID null  -> DROP
    Rationale: Cohort/LTV analysis requires customer identity. The 24.93% of
    rows without CustomerID cannot be attributed to any cohort and would
    distort retention curves. We accept losing ~14.85% of revenue in exchange
    for a clean unit of analysis ("identifiable customer").

#4  Country -> UK ONLY
    Rationale: 91.43% of rows and 90.18% of unique customers are UK. The
    remaining 9% is dominated by very-low-customer-count B2B accounts
    (EIRE: 3 customers / 8,196 rows; Netherlands: 9 customers / 2,371 rows)
    that would distort LTV distributions. Restricting to UK gives a
    homogeneous behavioural population: B2C-leaning, single-country.

#1  UnitPrice < 0   -> DROP
    Rationale: Only 2 rows. Both are explicit accounting adjustments
    ('Adjust bad debt', InvoiceNo prefix 'A', StockCode 'B'). Not real
    transactions. (Already removed by #5 as both have CustomerID null —
    kept here as defensive filter.)

#3  UnitPrice == 0  -> DROP  (chosen option B over keep / surgical-keep)
    Rationale: Within the cleaned scope, only 24 rows have price=0.
    Including them would inflate purchase frequency without contributing
    revenue, distorting average-ticket and therefore LTV decomposition
    (LTV = frequency x avg_ticket x lifetime).

#2  InvoiceDate parse -> datetime (M/D/YYYY HH:MM)
    Rationale: Required for cohort assignment (acquisition month) and
    months-since-acquisition retention curves.

#6  Cancellations (Quantity < 0, InvoiceNo prefix 'C') -> KEEP as negative
    Rationale: A cancellation is a real economic event for that customer.
    Letting Revenue = Quantity * UnitPrice produce negative values yields
    a "net LTV" that already accounts for returns — closer to the value
    actually captured by the business.

#8  Description null -> N/A after #5+#4
    Rationale: After applying #5 and #4 there are zero remaining nulls in
    Description. No further action needed.

#7  Outliers in Quantity / UnitPrice -> DEFERRED to Phase 1.5
    Rationale: Investigated only after the homogeneous scope is fixed,
    so we judge "outlier" relative to the right reference distribution.

OUTPUT
------
- online_retail_clean.csv (na_rep='' to avoid 'NaN' as string in Tableau)
- Stdout: before/after counts, revenue impact, sanity checks
=============================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC  = "/sessions/blissful-brave-fermat/mnt/uploads/data.csv"
OUT  = "/sessions/blissful-brave-fermat/mnt/outputs/online_retail_clean.csv"

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
# UTF-8 fails on this dataset due to Latin-1 chars in product descriptions.
df = pd.read_csv(SRC, encoding="latin-1")

n0 = len(df)
rev0 = (df["Quantity"] * df["UnitPrice"]).sum()
cust0 = df["CustomerID"].nunique()
inv0 = df["InvoiceNo"].nunique()

print("=" * 72)
print("BASELINE")
print("=" * 72)
print(f"  rows      : {n0:,}")
print(f"  revenue   : {rev0:,.2f}")
print(f"  customers : {cust0:,}  (unique CustomerID, ignoring null)")
print(f"  invoices  : {inv0:,}")
print()

# ---------------------------------------------------------------------------
# Step 1 — Decision #5 — Drop CustomerID null
# ---------------------------------------------------------------------------
before = len(df)
df = df[df["CustomerID"].notnull()].copy()
print(f"[#5] Drop CustomerID null      : -{before-len(df):,} rows  -> {len(df):,}")

# CustomerID can now be cast to integer (no more NaN)
df["CustomerID"] = df["CustomerID"].astype("int64")

# ---------------------------------------------------------------------------
# Step 2 — Decision #4 — UK only
# ---------------------------------------------------------------------------
before = len(df)
df = df[df["Country"] == "United Kingdom"].copy()
print(f"[#4] Filter United Kingdom only: -{before-len(df):,} rows  -> {len(df):,}")

# ---------------------------------------------------------------------------
# Step 3 — Decision #1 + #3 — Drop UnitPrice <= 0
# ---------------------------------------------------------------------------
before = len(df)
df = df[df["UnitPrice"] > 0].copy()
print(f"[#1+#3] Drop UnitPrice <= 0    : -{before-len(df):,} rows  -> {len(df):,}")

# ---------------------------------------------------------------------------
# Step 4 — Decision #2 — Parse InvoiceDate (M/D/YYYY H:MM)
# ---------------------------------------------------------------------------
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="%m/%d/%Y %H:%M")
print(f"[#2] InvoiceDate parsed        : "
      f"{df['InvoiceDate'].min()} -> {df['InvoiceDate'].max()}")

# ---------------------------------------------------------------------------
# Step 5 — Cancellation flag + Revenue (Decision #6: keep as negative)
# ---------------------------------------------------------------------------
df["IsCancellation"] = df["InvoiceNo"].astype(str).str.startswith("C")
df["Revenue"]        = df["Quantity"] * df["UnitPrice"]

# ---------------------------------------------------------------------------
# Step 6 — Sanity checks on the cleaned dataset
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("SANITY CHECKS — cleaned dataset")
print("=" * 72)

# 6.1 — No nulls in any column we depend on
critical_cols = ["InvoiceNo", "StockCode", "Description", "Quantity",
                 "InvoiceDate", "UnitPrice", "CustomerID", "Country", "Revenue"]
nulls = df[critical_cols].isnull().sum()
assert nulls.sum() == 0, f"Unexpected nulls remaining:\n{nulls[nulls>0]}"
print(f"  Nulls in critical columns: 0  OK")

# 6.2 — All rows are UK
assert (df["Country"] == "United Kingdom").all()
print(f"  All rows United Kingdom : OK")

# 6.3 — UnitPrice strictly positive
assert (df["UnitPrice"] > 0).all()
print(f"  UnitPrice > 0           : OK")

# 6.4 — Cancellations have Quantity < 0 (consistency check)
canc = df[df["IsCancellation"]]
print(f"  Cancellations (C-prefix): {len(canc):,} rows  "
      f"| Qty<0 share: {(canc['Quantity']<0).mean()*100:.2f}%  "
      f"| Revenue: {canc['Revenue'].sum():,.2f}")

# 6.5 — Date range
print(f"  Date range              : {df['InvoiceDate'].min().date()} "
      f"to {df['InvoiceDate'].max().date()}  "
      f"({(df['InvoiceDate'].max()-df['InvoiceDate'].min()).days} days)")

# ---------------------------------------------------------------------------
# Step 7 — Final summary
# ---------------------------------------------------------------------------
n1 = len(df)
rev1 = df["Revenue"].sum()
cust1 = df["CustomerID"].nunique()
inv1 = df["InvoiceNo"].nunique()

print()
print("=" * 72)
print("FINAL CLEANED DATASET")
print("=" * 72)
print(f"  rows      : {n1:>9,}  ({n1/n0*100:5.2f}% of baseline)")
print(f"  revenue   : {rev1:>13,.2f}  ({rev1/rev0*100:5.2f}% of baseline)")
print(f"  customers : {cust1:>9,}")
print(f"  invoices  : {inv1:>9,}")
print()

# ---------------------------------------------------------------------------
# Step 8 — Export
# ---------------------------------------------------------------------------
# na_rep="" so Tableau does not read 'NaN' as the literal string "NaN"
# (lesson from Project 2 — corrupts column types in Tableau)
df.to_csv(OUT, index=False, na_rep="")
print(f"Saved: {OUT}")
print(f"Size : {Path(OUT).stat().st_size/1024/1024:.2f} MB")
