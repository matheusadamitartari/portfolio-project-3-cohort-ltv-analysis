"""
=============================================================================
Phase 2 — Cohort Retention Matrix SEGMENTED (B2B vs Retail)
=============================================================================
Same definition as the all-in version, but split by CustomerSegment.

Important caveat:
  B2B has only 87 customers across the whole dataset. Each B2B cohort will
  have ~5-15 customers, which means retention percentages there are noisy
  (small denominator). Cells with cohort_size < 10 are flagged in the chart.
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
df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")

# Cohort assignment (must be done within each segment? NO — we keep the
# customer's actual first-purchase month regardless of segment.)
first_purchase = df.groupby("CustomerID")["InvoiceMonth"].min().rename("CohortMonth")
df = df.merge(first_purchase, on="CustomerID", how="left")
df["MonthsSince"] = (df["InvoiceMonth"] - df["CohortMonth"]).apply(lambda x: x.n)

# ---------------------------------------------------------------------------
# Build per-segment matrices
# ---------------------------------------------------------------------------
def build(seg_df):
    counts = (seg_df.groupby(["CohortMonth","MonthsSince"])["CustomerID"]
                    .nunique()
                    .unstack(fill_value=0))
    size = counts.iloc[:, 0]
    ret = counts.divide(size, axis=0) * 100
    return counts, size, ret

b2b   = df[df["CustomerSegment"]=="B2B"]
retail= df[df["CustomerSegment"]=="Retail"]

b2b_counts,  b2b_size,  b2b_ret  = build(b2b)
ret_counts,  ret_size,  ret_ret  = build(retail)

# Align cohort indices (B2B might miss months)
all_cohorts = sorted(set(b2b_size.index) | set(ret_size.index))
all_months  = sorted(set(b2b_ret.columns) | set(ret_ret.columns))
b2b_ret = b2b_ret.reindex(index=all_cohorts, columns=all_months)
ret_ret = ret_ret.reindex(index=all_cohorts, columns=all_months)
b2b_size = b2b_size.reindex(all_cohorts, fill_value=0)
ret_size = ret_size.reindex(all_cohorts, fill_value=0)

print("=" * 78)
print("COHORT SIZES per segment")
print("=" * 78)
sizes = pd.DataFrame({
    "B2B_size":   b2b_size,
    "Retail_size":ret_size,
})
sizes["B2B_share_%"] = (sizes["B2B_size"]/(sizes["B2B_size"]+sizes["Retail_size"])*100).round(2)
print(sizes.to_string())
print(f"\n  Total B2B customers acquired: {b2b_size.sum()}")
print(f"  Total Retail customers acquired: {ret_size.sum()}")

# ---------------------------------------------------------------------------
# Mean retention per cohort (months 1+) per segment
# ---------------------------------------------------------------------------
def mean_ret(matrix):
    sub = matrix.iloc[:, 1:]
    return sub.where(sub > 0).mean(axis=1)

mean_b2b    = mean_ret(b2b_ret)
mean_retail = mean_ret(ret_ret)

print()
print("=" * 78)
print("Mean retention per cohort (months 1+) — B2B vs Retail")
print("=" * 78)
mean_df = pd.DataFrame({
    "B2B_mean_%":    mean_b2b.round(2),
    "Retail_mean_%": mean_retail.round(2),
    "B2B_size":      b2b_size,
    "Retail_size":   ret_size,
})
print(mean_df.to_string())

# Simple aggregate for plateau estimate
# Use cohorts with at least 6 months observed
def plateau(matrix, size, min_months=6, min_size=5):
    valid = matrix.copy()
    valid = valid.iloc[:, 1:]                          # drop month 0
    n_obs = (~valid.isna() & (valid > 0)).sum(axis=1)
    keep = (n_obs >= min_months) & (size >= min_size)
    return valid.loc[keep].where(valid.loc[keep] > 0).mean().mean()

print()
print("=" * 78)
print("PLATEAU ESTIMATE — average retention across mature cohorts (>=6 months)")
print("=" * 78)
plat_b2b    = plateau(b2b_ret, b2b_size)
plat_retail = plateau(ret_ret, ret_size)
print(f"  B2B    plateau ~ {plat_b2b:.2f}%")
print(f"  Retail plateau ~ {plat_retail:.2f}%")

# ---------------------------------------------------------------------------
# CALIBRATION CHECK vs Matheus's predictions
# ---------------------------------------------------------------------------
print()
print("=" * 78)
print("CALIBRATION CHECK — predictions vs reality")
print("=" * 78)
pred_winner   = "Retail"     # 'B2B retém menos que Retail'
pred_plat_b2b    = 40
pred_plat_retail = 60
real_winner = "Retail" if plat_retail > plat_b2b else "B2B"

print(f"\nPrediction 1: 'B2B retains LESS than Retail at the plateau'")
print(f"  Predicted winner: Retail   |   Actual winner: {real_winner}   |   "
      f"{'CORRECT' if real_winner == pred_winner else 'WRONG'}")

print(f"\nPrediction 2: 'B2B plateau ≈ 40%'")
print(f"  Actual: {plat_b2b:.2f}%   |   Delta: {plat_b2b - pred_plat_b2b:+.2f} pp")

print(f"\nPrediction 3: 'Retail plateau ≈ 60%'")
print(f"  Actual: {plat_retail:.2f}%   |   Delta: {plat_retail - pred_plat_retail:+.2f} pp")

# Prediction 4: seasonality affects equally
# Compute Nov-2011 lift in transactions/day for each segment
df_seg_month = df.groupby(["CustomerSegment","InvoiceMonth"]).agg(
    txn=("InvoiceNo","nunique")
).reset_index()
days_in_month = {p: (9 if p == pd.Period("2011-12","M") else p.asfreq("D","end").day)
                 for p in df_seg_month["InvoiceMonth"].unique()}
df_seg_month["days"] = df_seg_month["InvoiceMonth"].map(days_in_month)
df_seg_month["txn_per_day"] = df_seg_month["txn"]/df_seg_month["days"]

def nov_lift(segment):
    sub = df_seg_month[df_seg_month["CustomerSegment"]==segment]
    nov  = sub[sub["InvoiceMonth"]==pd.Period("2011-11","M")]["txn_per_day"].iloc[0]
    base = sub[(sub["InvoiceMonth"]!=pd.Period("2011-11","M")) &
               (sub["InvoiceMonth"]!=pd.Period("2011-12","M"))]["txn_per_day"]
    return nov, base.mean(), (nov/base.mean()-1)*100

n_b2b, b_b2b, lift_b2b      = nov_lift("B2B")
n_ret, b_ret, lift_retail   = nov_lift("Retail")

print(f"\nPrediction 4: 'Nov seasonality affects B2B and Retail equally'")
print(f"  B2B    Nov-2011 txn/day: {n_b2b:>6.2f}  |  baseline: {b_b2b:>6.2f}  |  lift: {lift_b2b:+6.1f}%")
print(f"  Retail Nov-2011 txn/day: {n_ret:>6.2f}  |  baseline: {b_ret:>6.2f}  |  lift: {lift_retail:+6.1f}%")
print(f"  Diff in lift: {lift_retail - lift_b2b:+.1f} pp  "
      f"({'Retail more affected' if lift_retail > lift_b2b else 'B2B more affected' if lift_b2b > lift_retail else 'equal'})")

# ---------------------------------------------------------------------------
# Side-by-side heatmaps
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(20, 7), sharey=True)
cmap = LinearSegmentedColormap.from_list(
    "retention",
    ["#E5E5E5", "#FFE4B3", "#FFB3B3", "#E78A8A", "#A8D5A2", "#5BA85F", "#2E7D32"],
    N=256
)

for ax, mat, size, title in [
    (axes[0], b2b_ret, b2b_size, f"B2B — small cohorts (87 customers total, plateau ~{plat_b2b:.1f}%)"),
    (axes[1], ret_ret, ret_size, f"Retail (3,816 customers, plateau ~{plat_retail:.1f}%)"),
]:
    im = ax.imshow(mat.values, aspect="auto", cmap=cmap, vmin=0, vmax=70)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iloc[i, j]
            if pd.notna(v) and v > 0:
                color = "white" if v > 45 else "black"
                weight = "bold" if j == 0 else "normal"
                # tag tiny cohorts visually
                noisy = size.iloc[i] < 10
                txt = ("100" if j == 0 else f"{v:.0f}") + ("*" if noisy and j > 0 else "")
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=8, color=color, fontweight=weight)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([str(c) for c in mat.columns])
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels([f"{c}  (n={size[c]})" for c in mat.index])
    ax.set_xlabel("Months since acquisition")
    ax.set_title(title, fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, shrink=0.85)

axes[0].set_ylabel("Cohort (acquisition month, n=customers)")
fig.suptitle(
    "Cohort Retention — B2B vs Retail  |  Cells with * are noisy (cohort < 10 customers)",
    fontsize=13, fontweight="bold", y=1.02
)
plt.tight_layout()
fig_path = f"{OUT_DIR}/phase2_cohort_retention_segmented.png"
plt.savefig(fig_path, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved: {fig_path}")

b2b_ret.to_csv(f"{OUT_DIR}/cohort_retention_b2b.csv")
ret_ret.to_csv(f"{OUT_DIR}/cohort_retention_retail.csv")
