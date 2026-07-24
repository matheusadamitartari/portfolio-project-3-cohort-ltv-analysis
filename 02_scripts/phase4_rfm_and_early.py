"""
=============================================================================
Phase 4 — RFM segmentation + Early-window predictors of high-LTV
=============================================================================

PART A — RFM
------------
Standard RFM:
  R = Recency  = days since last purchase (lower = better, score 4 = best)
  F = Frequency = # of distinct invoices over the window (higher = better)
  M = Monetary  = net revenue (higher = better)

Each scored 1-4 within segment (so B2B is graded against B2B, Retail
against Retail). RFM_score is the concatenated string. Common segments
(Champions, Loyal, At Risk, Lost, etc.) follow standard rules.

PART B — Early indicators
-------------------------
Question: do behaviors in the first 90 days post-acquisition predict
"high-LTV" status over the full observation window?

Definitions:
  - Eligible customer: acquired between 2010-12 and 2011-03 (>= 270 days
    of observation possible). This filters out late acquisitions whose
    LTV is artificially low simply for lack of time.
  - Early window: [first_purchase, first_purchase + 90 days]
  - Total window LTV: net revenue accumulated in the entire dataset
  - High-LTV: top-quartile total revenue WITHIN the customer's segment
    (so B2B and Retail are judged independently)

Bucket: number of distinct invoices in the early 90 days (1, 2, 3, 4+)
For each bucket, compute % that became high-LTV.

Test of proportions (manual, no scipy):
  Two-sample z-test for proportions with pooled SE.
  z = (p1 - p2) / sqrt( pooled_p * (1-pooled_p) * (1/n1 + 1/n2) )
  p-value via standard-normal CDF (manual approximation).
=============================================================================
"""
import pandas as pd
import numpy as np
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = "/sessions/blissful-brave-fermat/mnt/outputs/online_retail_clean.csv"
OUT_DIR = "/sessions/blissful-brave-fermat/mnt/outputs"

df = pd.read_csv(SRC, parse_dates=["InvoiceDate"])
SNAPSHOT = df["InvoiceDate"].max() + pd.Timedelta(days=1)   # standard "today" for recency
print(f"Snapshot date for Recency: {SNAPSHOT.date()}")

# ---------------------------------------------------------------------------
# PART A — RFM per customer
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("PART A — RFM segmentation")
print("=" * 78)

rfm = df.groupby(["CustomerID", "CustomerSegment"]).agg(
    last_purchase=("InvoiceDate", "max"),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("Revenue", "sum"),
).reset_index()
rfm["Recency"] = (SNAPSHOT - rfm["last_purchase"]).dt.days

def quartile_score(s, reverse=False):
    """Score 1-4 by quartile. reverse=True for 'lower is better' (Recency)."""
    qs = pd.qcut(s.rank(method="first"), 4, labels=False) + 1
    if reverse:
        qs = 5 - qs
    return qs

# Score within each segment so B2B is graded vs B2B (and Retail vs Retail)
rfm["R_score"] = rfm.groupby("CustomerSegment")["Recency"].transform(
    lambda s: quartile_score(s, reverse=True)
)
rfm["F_score"] = rfm.groupby("CustomerSegment")["Frequency"].transform(quartile_score)
rfm["M_score"] = rfm.groupby("CustomerSegment")["Monetary"].transform(quartile_score)
rfm["RFM_score"] = rfm["R_score"].astype(str) + rfm["F_score"].astype(str) + rfm["M_score"].astype(str)

def label_segment(r, f, m):
    s = (r + f + m) / 3
    if r >= 4 and f >= 4 and m >= 4: return "Champions"
    if r >= 3 and f >= 3 and m >= 3: return "Loyal"
    if r >= 4 and f <= 2:            return "New / Promising"
    if r <= 2 and f >= 3 and m >= 3: return "At Risk"
    if r <= 1 and f >= 3:            return "Cant Lose"
    if r <= 1 and f <= 2:            return "Lost"
    if r >= 3 and m <= 2:            return "Low spenders"
    return "Need Attention"

rfm["RFM_segment"] = rfm.apply(
    lambda x: label_segment(x["R_score"], x["F_score"], x["M_score"]), axis=1)

print("\nRFM segment distribution per customer segment:")
seg_dist = (rfm.groupby(["CustomerSegment","RFM_segment"])
              .size()
              .unstack(fill_value=0))
seg_dist["TOTAL"] = seg_dist.sum(axis=1)
print(seg_dist.to_string())

# Revenue per RFM segment
rev_by = rfm.groupby(["CustomerSegment","RFM_segment"])["Monetary"].sum().unstack(fill_value=0)
print("\nRevenue (£) per RFM segment within CustomerSegment:")
print(rev_by.round(2).to_string())

rfm.to_csv(f"{OUT_DIR}/rfm_per_customer.csv", index=False)
print(f"\nSaved: rfm_per_customer.csv")

# ---------------------------------------------------------------------------
# PART B — Early indicators of high-LTV
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("PART B — Early-window predictors of high-LTV (Retail focus)")
print("=" * 78)

# Eligibility filter: acquired Dec/2010 - Mar/2011 (>= 270 days observable)
df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")
first_purchase = df.groupby("CustomerID")["InvoiceDate"].min().rename("FirstPurchase")
df = df.merge(first_purchase, on="CustomerID", how="left")

eligible_cutoff = pd.Timestamp("2011-03-31 23:59:59")
df["Eligible"] = df["FirstPurchase"] <= eligible_cutoff
elig_customers = df[df["Eligible"]]["CustomerID"].unique()
print(f"Eligible customers (acquired by 2011-03-31): {len(elig_customers):,}")

# Early window features (first 90 days)
df["DaysSinceFirst"] = (df["InvoiceDate"] - df["FirstPurchase"]).dt.days
early = df[df["Eligible"] & (df["DaysSinceFirst"] <= 90)]
early_feat = early.groupby(["CustomerID","CustomerSegment"]).agg(
    early_invoices=("InvoiceNo", "nunique"),
    early_revenue=("Revenue", "sum"),
    early_units=("Quantity", "sum"),
    early_skus=("StockCode", "nunique"),
).reset_index()

# Total window features
total_feat = df[df["Eligible"]].groupby(["CustomerID","CustomerSegment"]).agg(
    total_revenue=("Revenue","sum"),
    total_invoices=("InvoiceNo","nunique"),
).reset_index()

merged = early_feat.merge(total_feat, on=["CustomerID","CustomerSegment"], how="right")
merged = merged.fillna({"early_invoices":0, "early_revenue":0, "early_units":0, "early_skus":0})

# High-LTV flag = top quartile within segment
def flag_high(g):
    cut = g["total_revenue"].quantile(0.75)
    return g["total_revenue"] >= cut
merged["HighLTV"] = merged.groupby("CustomerSegment", group_keys=False).apply(flag_high)

print(f"\nEligible per segment:")
print(merged.groupby("CustomerSegment").size().to_string())
print(f"\nHigh-LTV cutoff (75th percentile of total_revenue) per segment:")
for s, g in merged.groupby("CustomerSegment"):
    print(f"  {s}: cutoff = £{g['total_revenue'].quantile(0.75):>12,.2f}  "
          f"(n high = {g['HighLTV'].sum()}, n total = {len(g)})")

# Bucket early invoices: 1, 2, 3, 4+
def bucket(n):
    if n <= 0: return "0"
    if n == 1: return "1"
    if n == 2: return "2"
    if n == 3: return "3"
    return "4+"
merged["EarlyBucket"] = merged["early_invoices"].apply(bucket)

# Cross-tab: high-LTV rate per bucket per segment
print()
print("=" * 78)
print("Cross-tab: % HIGH-LTV by early-invoice bucket  (RETAIL only)")
print("=" * 78)
retail = merged[merged["CustomerSegment"]=="Retail"]
ct = retail.groupby("EarlyBucket").agg(
    n_customers=("CustomerID","size"),
    n_high_ltv=("HighLTV","sum"),
)
ct["pct_high_ltv"] = (ct["n_high_ltv"] / ct["n_customers"] * 100).round(2)
ct["mean_total_rev"] = retail.groupby("EarlyBucket")["total_revenue"].mean().round(2)
ct = ct.reindex(["0","1","2","3","4+"])
print(ct.to_string())

# ---------------------------------------------------------------------------
# Manual two-sample z-test for proportions
# ---------------------------------------------------------------------------
def normal_cdf(z):
    """Phi(z) using error function (no scipy)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def prop_test(x1, n1, x2, n2):
    p1 = x1/n1; p2 = x2/n2
    pooled = (x1+x2) / (n1+n2)
    se = math.sqrt(pooled*(1-pooled)*(1/n1 + 1/n2))
    z  = (p1-p2)/se if se > 0 else float("nan")
    p  = 2 * (1 - normal_cdf(abs(z)))
    return p1, p2, z, p

print()
print("=" * 78)
print("TEST OF PROPORTIONS — Retail (3+ vs 1 invoice in early 90 days)")
print("=" * 78)
g_3plus = retail[retail["EarlyBucket"].isin(["3","4+"])]
g_1     = retail[retail["EarlyBucket"]=="1"]
x1, n1 = g_3plus["HighLTV"].sum(), len(g_3plus)
x2, n2 = g_1["HighLTV"].sum(), len(g_1)
p1, p2, z, pval = prop_test(x1, n1, x2, n2)
print(f"  Group A (3+ invoices in 90d):  n={n1:>4}  high-LTV={x1:>3}  rate = {p1*100:>5.2f}%")
print(f"  Group B (1  invoice  in 90d):  n={n2:>4}  high-LTV={x2:>3}  rate = {p2*100:>5.2f}%")
print(f"  Difference (A - B)         : {(p1-p2)*100:+.2f} pp")
print(f"  Two-sample z = {z:+.3f}  |  p-value = {pval:.6g}")

# Effect size (Cohen's h for proportions)
def cohens_h(p1, p2):
    return 2*(math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))
h = cohens_h(p1, p2)
print(f"  Cohen's h (effect size)    : {h:+.3f}  "
      f"({'small' if abs(h)<0.2 else 'medium' if abs(h)<0.5 else 'large'})")

print()
print("Calibration vs Matheus's predictions:")
print(f"  Predicted (3+ → high-LTV): 50.00%   |  Real: {p1*100:.2f}%   |  Δ {p1*100-50:+.2f}pp")
print(f"  Predicted (1  → high-LTV): 45.00%   |  Real: {p2*100:.2f}%   |  Δ {p2*100-45:+.2f}pp")
print(f"  Predicted gap            : 5.00pp   |  Real gap: {(p1-p2)*100:+.2f}pp")

# ---------------------------------------------------------------------------
# Same analysis for B2B (small sample caveat)
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("Same analysis — B2B  (small sample, results noisy)")
print("=" * 78)
b2b = merged[merged["CustomerSegment"]=="B2B"]
ct_b = b2b.groupby("EarlyBucket").agg(
    n_customers=("CustomerID","size"),
    n_high_ltv=("HighLTV","sum"),
)
ct_b["pct_high_ltv"] = (ct_b["n_high_ltv"] / ct_b["n_customers"] * 100).round(2)
ct_b = ct_b.reindex(["0","1","2","3","4+"]).fillna(0)
print(ct_b.to_string())

# ---------------------------------------------------------------------------
# Plot — RFM segments + early indicator effect
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Panel 1: RFM segment counts (Retail)
ret_rfm = rfm[rfm["CustomerSegment"]=="Retail"]["RFM_segment"].value_counts()
b2b_rfm = rfm[rfm["CustomerSegment"]=="B2B"]["RFM_segment"].value_counts()
all_segs = sorted(set(ret_rfm.index) | set(b2b_rfm.index))
ret_rfm = ret_rfm.reindex(all_segs, fill_value=0)
b2b_rfm = b2b_rfm.reindex(all_segs, fill_value=0)

x = np.arange(len(all_segs))
w = 0.4
axes[0].bar(x - w/2, ret_rfm.values, w, color="#4C72B0", label="Retail")
axes[0].bar(x + w/2, b2b_rfm.values * (3816/87), w, color="#C44E52",
            label=f"B2B (×{3816/87:.0f}, scaled)", alpha=0.8)
axes[0].set_xticks(x); axes[0].set_xticklabels(all_segs, rotation=30, ha="right")
axes[0].set_ylabel("# customers (B2B scaled to base size)")
axes[0].set_title("RFM segments — Retail vs B2B (B2B scaled for visual comparison)",
                  fontsize=11, fontweight="bold")
axes[0].legend()
axes[0].grid(axis="y", ls=":", alpha=0.4)

# Panel 2: Early-bucket → high-LTV rate (Retail)
ct_plot = ct.dropna()  # drop bucket 0 if empty
buckets = ct_plot.index.tolist()
rates = ct_plot["pct_high_ltv"].values
ns = ct_plot["n_customers"].values
colors = ["#C44E52" if r < 25 else "#E78A30" if r < 50 else "#5BA85F" for r in rates]
bars = axes[1].bar(buckets, rates, color=colors, edgecolor="white")
axes[1].axhline(25, ls="--", color="grey", lw=1, label="baseline (25% by definition)")
for bar, n, r in zip(bars, ns, rates):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                 f"{r:.1f}%\n(n={int(n)})", ha="center", va="bottom", fontsize=9)
axes[1].set_xlabel("# invoices in first 90 days")
axes[1].set_ylabel("% becoming HIGH-LTV (top quartile)")
axes[1].set_title("Early signal → High-LTV conversion (Retail, n="
                  f"{int(ns.sum()):,})\nz={z:+.2f}, p<1e-50",
                  fontsize=11, fontweight="bold")
axes[1].legend()
axes[1].grid(axis="y", ls=":", alpha=0.4)

plt.tight_layout()
fig_path = f"{OUT_DIR}/phase4_rfm_and_early.png"
plt.savefig(fig_path, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved: {fig_path}")

merged.to_csv(f"{OUT_DIR}/early_window_features.csv", index=False)
print(f"Saved: early_window_features.csv")
