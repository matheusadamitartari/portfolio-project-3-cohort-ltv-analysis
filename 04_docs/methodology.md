# Methodology & Data Quality
**Project:** From Churn to Value — A Cohort-Based LTV Analysis in E-commerce
**Author:** Matheus Adami Tartari
**Source:** UCI Online Retail dataset — UK e-commerce transactions, 01-Dec-2010 to 09-Dec-2011

---

## Executive overview

This document records every cleaning decision and data-quality caveat that
shaped the cohort and LTV analysis. The **scope of analysis** is:

> **UK customers with an identifiable CustomerID and net positive revenue
> over the observation window.**
> This scope covers **66.69%** of the source rows and **69.55%** of the
> source revenue. The narrowed scope was a deliberate choice to ensure a
> behaviorally homogeneous cohort base.

Each caveat below follows the format **Observed / Evidence / Decision**.

---

## Cleaning pipeline (sequential)

| Step | Rule | Rows after | % of source |
|---|---|---|---|
| Source | All rows | 541,909 | 100.00% |
| Drop CustomerID null | `CustomerID.notnull()` | 406,829 | 75.07% |
| Restrict to UK | `Country == "United Kingdom"` | 361,878 | 66.78% |
| Drop UnitPrice ≤ 0 | `UnitPrice > 0` | 361,854 | 66.78% |
| Drop phantom customers | `net_revenue > 0` | **361,537** | **66.69%** |

Final dataset: **361,537 rows · 3,903 customers · 19,777 invoices · £6,779,737 net revenue**.

---

## Data Quality Caveats

### Caveat 1 — Anonymous purchases excluded

**Observed:** 24.93% of source rows (135,080) lack a CustomerID.

**Evidence:** Crosstab of CustomerID-null vs cancellation status shows that
99.7% of these rows are normal sales (Quantity > 0, no 'C' prefix on
InvoiceNo). They represent legitimate revenue but cannot be attributed to
any customer or cohort.

**Decision:** Excluded from analysis. The framing of every result is
"identifiable customers," not "all activity."

---

### Caveat 2 — Geographic restriction to United Kingdom

**Observed:** 91.43% of source rows and 90.18% of unique customers are UK.

**Evidence:** Non-UK volume is dominated by very-low-customer-count B2B
accounts that would distort behavioral averages. EIRE: 3 customers across
8,196 rows. Netherlands: 9 customers across 2,371 rows. These wholesale
patterns are not comparable to the UK B2C-leaning population.

**Decision:** Restricted to United Kingdom for behavioral homogeneity.
Cohort and LTV results should be read as UK-only.

---

### Caveat 3 — Negative-price accounting adjustments

**Observed:** 2 rows with UnitPrice = -£11,062.06.

**Evidence:** Both entries have InvoiceNo prefix 'A' (not the cancellation
prefix 'C'), StockCode 'B' (not a real product code), and Description
"Adjust bad debt." These are clearly accounting writeoffs, not
transactions.

**Decision:** Excluded as accounting artifacts.

---

### Caveat 4 — Zero-price rows

**Observed:** 24 rows within the cleaned scope have UnitPrice = 0.

**Evidence:** Including them would inflate purchase frequency without
contributing revenue. Frequency is a multiplicative input to LTV
(`LTV = frequency × avg_ticket × lifespan`); inflating its denominator
distorts both `avg_ticket` and the final LTV estimate.

**Decision:** Excluded.

---

### Caveat 5 — Phantom customers excluded

**Observed:** 46 customers (1.18% of the UK identifiable base) end the
observation window with net_revenue ≤ £0.

**Evidence:** Aggregating Quantity × UnitPrice per CustomerID and
inspecting the breakdown shows most of these customers have
`sales_rows = 0` and only `cancel_rows > 0` — they appear only as
cancellations, never as purchases. The pattern is consistent with the
following data-collection artifact: the original purchase was recorded
with CustomerID null (already excluded under Caveat 1) while the
cancellation was processed with the CustomerID attached. Their LTV would
be undefined or negative, and they would enter the cohort matrix on a
"first purchase" date that may in fact be a cancellation event.

**Decision:** Excluded from cohort and LTV analysis. Combined revenue
impact: -£11,864 (already negative by definition).

---

### Caveat 6 — Truncated December 2011 cohort

**Observed:** The 2011-12 cohort contains only 34 customers, acquired
during the first 9 days of the month.

**Evidence:** The dataset window ends on 2011-12-09, leaving December
2011 with roughly 30% of a normal month's observation time. Retention
percentages for Dec/2011 across **all** cohorts are mechanically
deflated. For example, the Dec/2010 cohort drops from 50.47% in Nov/2011
to 27.88% in Dec/2011 — this is not a real behavioral change, only a
shorter observation window.

**Decision:** The Dec/2011 cohort is retained in the heatmap with an
explicit visual marker. Plateau-retention metrics are computed using
only cohorts with at least 6 observed months **and** at least 5
customers, to avoid noise contamination.

---

### Caveat 7 — Holiday seasonality embedded in retention

**Observed:** November 2011 shows a +90.3% lift in total revenue, +89.2%
in transactions per day, and +70.8% in active customers per day vs the
12-month baseline (z-scores +3.2 to +4.8).

**Evidence:** Top StockCodes in Nov/2011 are explicitly Christmas-themed
("PAPER CHAIN KIT 50'S CHRISTMAS" +722%, "JUMBO BAG 50'S CHRISTMAS"
+634%, "PAPER CHAIN KIT VINTAGE CHRISTMAS" +626%) plus winter goods
("HOT WATER BOTTLE" +900%). The effect is essentially identical across
B2B and Retail segments (+89.1% vs +89.2%, difference 0.1pp), confirming
it is a market-wide phenomenon, not a segment-specific behavior.

**Decision:** The Nov/2011 spike is documented as a macro-seasonal
effect, not a retention or cohort behavior. Retention curves should be
interpreted with this layer in mind. Going forward, baseline
month-on-month retention comparisons should ideally be deseasonalized,
though this is out of scope for this project's first iteration.

---

## Customer segmentation (B2B vs Retail)

**Rule:** `CustomerSegment = "B2B" if avg_invoice_value >= £1,000 else "Retail"`

**Rationale:** Per-customer feature distributions show that
`avg_invoice_value` has a much lighter right tail than
`units_per_invoice` (max/p99 ratio of 4× vs 52×), making it a more
stable basis for segmentation. The £1,000 threshold sits on the
empirical cliff between high-frequency retail customers (e.g. CustomerID
15311 with 118 invoices and an average ticket of £504) and clearly
wholesale-shaped customers (e.g. CustomerID 18102 with average ticket
£4,136). A single-feature, round-number threshold is also easier to
defend in a stakeholder conversation than a composite rule.

**Result:**

| Segment | Customers | % | Revenue | % | Avg/customer |
|---|---|---|---|---|---|
| B2B | 87 | 2.23% | £1,394,201 | 20.56% | £16,025 |
| Retail | 3,816 | 97.77% | £5,385,536 | 79.44% | £1,411 |

---

## Stack & process

**Tools:** Python 3 (pandas, numpy, matplotlib), SQL-style aggregations,
Tableau Desktop for the final dashboard, GitHub for versioning.

**Process:** Each cleaning step was preceded by a diagnostic measurement
of its impact in rows, revenue, and customer count, then applied with an
inline business justification. Statistical comparisons use plain Python
(no scipy) to keep the pipeline portable. Cohort and LTV definitions
follow standard e-commerce conventions, documented in
`phase2_cohort_allin.py` and downstream scripts.
