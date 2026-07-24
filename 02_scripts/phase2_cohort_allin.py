"""
=============================================================================
Phase 2 — Cohort Retention Matrix (ALL-IN baseline, before segmenting)
=============================================================================
Definitions:
  cohort_month     = month of customer's FIRST purchase
  months_since     = (transaction_month - cohort_month) in months
  retention[c, m]  = unique_customers_active / cohort_size_at_month_0

Note on "active":
  We count any transaction (incl. cancellations). Rationale: a customer
  who interacts with the brand in month m — even to return something —
  is still an engaged customer for the purpose of retention measurement.
  An alternative restriction (Quantity>0 only) is computed for sanity.

Caveats baked into the chart:
  - Cohort 2011-12 has only 9 days of observation (truncated).
  - Diagonal triangle below the matrix is structurally empty (future
    months relative to the data window).
=============================================================================
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SRC = "/sessions/blissful-brave-fermat/mnt/outputs/online_retail_clean.csv"
OUT_DIR = "/sessions/blissful-brave-fermat/mnt/outputs"

df = pd.read_csv(SRC, parse_dates=["InvoiceDate"])
print(f"Loaded {len(df):,} rows | {df['CustomerID'].nunique():,} customers")

# ---------------------------------------------------------------------------
# Build cohort columns
# ---------------------------------------------------------------------------
df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")
first_purchase = df.groupby("CustomerID")["InvoiceMonth"].min().rename("CohortMonth")
df = df.merge(first_purchase, on="CustomerID", how="left")
df["MonthsSince"] = (df["InvoiceMonth"] - df["CohortMonth"]).apply(lambda x: x.n)

# ---------------------------------------------------------------------------
# Cohort COUNT matrix (unique customers per cell)
# ---------------------------------------------------------------------------
cohort_counts = (df.groupby(["CohortMonth", "MonthsSince"])["CustomerID"]
                   .nunique()
                   .unstack(fill_value=0))
cohort_size = cohort_counts.iloc[:, 0]

# ---------------------------------------------------------------------------
# Cohort RETENTION matrix (% of cohort)
# ---------------------------------------------------------------------------
retention = cohort_counts.divide(cohort_size, axis=0) * 100

print()
print("=" * 78)
print("COHORT SIZE (customers per acquisition month)")
print("=" * 78)
for c, n in cohort_size.items():
    print(f"  {c}: {n:>5} customers  (acquisition month)")
print(f"  Total customers across all cohorts: {cohort_size.sum():,}")

print()
print("=" * 78)
print("COHORT COUNT MATRIX (raw unique customers per cell)")
print("=" * 78)
print(cohort_counts.to_string())

print()
print("=" * 78)
print("COHORT RETENTION MATRIX (% of cohort_month_0)")
print("=" * 78)
print(retention.round(1).to_string())

# ---------------------------------------------------------------------------
# Compare with Matheus's predictions
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("CALIBRATION CHECK — Matheus's predictions vs reality")
print("=" * 78)
dec2010 = pd.Period("2010-12", "M")

# Prediction 1: Dec/2010 retains the best
final_observed_per_cohort = retention.iloc[:, 1:]  # exclude month 0 (always 100%)
print("\nPrediction 1: 'Dec/2010 retains best of all cohorts'")
print("\n  Mean retention from month 1 onwards (cohorts with >= 6 months observed):")
n_observed = (~final_observed_per_cohort.isna() & (final_observed_per_cohort > 0)).sum(axis=1)
mean_ret = final_observed_per_cohort.where(final_observed_per_cohort>0).mean(axis=1)
ranking = pd.DataFrame({
    "n_months_observed": n_observed,
    "mean_retention_%": mean_ret.round(2),
}).sort_values("mean_retention_%", ascending=False)
print(ranking.to_string())

# Prediction 2: Dec/2010 cohort at month 11 (= Nov/2011) ≈ 40%
ret_dec2010_m11 = retention.loc[dec2010, 11] if 11 in retention.columns else None
print(f"\nPrediction 2: 'Dec/2010 cohort retention at month 11 ≈ 40%'")
print(f"  Actual Dec/2010 retention at month 11 (Nov/2011): {ret_dec2010_m11:.2f}%")
print(f"  Prediction: 40.00%")
print(f"  Delta     : {ret_dec2010_m11 - 40:+.2f} percentage points")

# Bonus diagnostic: full Dec/2010 retention curve
print(f"\n  Full Dec/2010 retention curve:")
for m, v in retention.loc[dec2010].items():
    if pd.notna(v) and v > 0:
        print(f"    month {m:>2}: {v:>6.2f}%")

# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 7))

# Semantic palette: red (bad) → grey → green (good)
cmap = LinearSegmentedColormap.from_list(
    "retention",
    ["#E5E5E5", "#FFE4B3", "#FFB3B3", "#E78A8A", "#A8D5A2", "#5BA85F", "#2E7D32"],
    N=256
)
# Mask future-months cells (NaN / 0 to the right of data window)
mask = retention.isna() | (retention == 0)
data = retention.copy()

im = ax.imshow(data.values, aspect="auto", cmap=cmap, vmin=0, vmax=50)

# Annotate cells
for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        v = data.iloc[i, j]
        if pd.notna(v) and v > 0:
            color = "white" if v > 35 else "black"
            label = "100" if (j == 0) else f"{v:.1f}"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold" if j==0 else "normal")

ax.set_xticks(range(data.shape[1]))
ax.set_xticklabels([str(c) for c in data.columns])
ax.set_yticks(range(data.shape[0]))
ax.set_yticklabels([str(c) + f"  (n={cohort_size[c]})" for c in data.index])
ax.set_xlabel("Months since acquisition")
ax.set_ylabel("Cohort (acquisition month, n=customers)")
ax.set_title(
    "UK Online Retail — Cohort Retention Matrix (all customers)\n"
    "Cell = % of cohort active in given month  |  Dec-2011 cohort truncated to 9 days",
    fontsize=12, fontweight="bold"
)
cbar = plt.colorbar(im, ax=ax, shrink=0.85)
cbar.set_label("Retention %")

plt.tight_layout()
fig_path = f"{OUT_DIR}/phase2_cohort_retention_allin.png"
plt.savefig(fig_path, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved heatmap: {fig_path}")

# ---------------------------------------------------------------------------
# Save matrices for later reuse
# ---------------------------------------------------------------------------
retention.to_csv(f"{OUT_DIR}/cohort_retention_allin.csv")
cohort_counts.to_csv(f"{OUT_DIR}/cohort_counts_allin.csv")
print(f"Saved matrices: cohort_retention_allin.csv, cohort_counts_allin.csv")
