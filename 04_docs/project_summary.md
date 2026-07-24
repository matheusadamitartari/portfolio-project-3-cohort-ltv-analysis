# Project Summary — From Churn to Value
Cohort-Based LTV Analysis in UK E-commerce

**Author:** Matheus Adami Tartari
**Positioning:** Customer Retention Analytics

---

## TL;DR

Analisei 541k transações do UCI Online Retail (UK, Dec 2010–Dec 2011), segmentei 3.903 customers em B2B vs Retail, calculei cohort retention + LTV, e identifiquei o **achado principal do projeto**: Retail customers que fazem 4+ compras nos primeiros 90 dias são **10.5× mais propensos** a virar high-LTV (64% vs 6%). Diferença estatisticamente forte (z=+20.08, Cohen's h=+1.13, p<1e-50).

---

## Business questions

1. Quais cohorts de clientes geram mais valor ao longo do tempo?
2. Como identificar high-value customers nos primeiros 90 dias pra otimizar aquisição e retenção?
3. B2B e Retail exigem estratégias de retenção diferentes?

---

## Escopo final

| | Source | Analisado |
|---|---|---|
| Rows | 541.909 | **361.537** (66.7%) |
| Revenue | £9,7M | **£6,78M** (69.6%) |
| Customers | 4.372 | **3.903** |
| Invoices | 25.900 | **19.777** |

**Scope statement:** UK customers with identifiable CustomerID and positive net revenue.

**Segmentação:**
- **B2B** — 87 customers (2.23%) · £1,39M (20.56%) · avg £16k/customer
- **Retail** — 3.816 customers (97.77%) · £5,39M (79.44%) · avg £1,4k/customer

---

## Key insights (para entrevista)

### 1. Early signal é dramático (diferencial do projeto)
Retail com 4+ compras em 90d → **64.1%** viram high-LTV
Retail com 1 compra em 90d → **6.1%**
**Lift: 10.5×** · z=+20.08 · Cohen's h=+1.13 (large)

### 2. B2B retém 1.57× mais que Retail no platô
B2B plateau retention: **42.24%** · Retail: **26.74%**
Padrão de wholesale (re-orders programados, switching cost operacional), não SaaS.

### 3. LTV divergence entre segmentos
Dec/2010 cohort @ 12 meses: **B2B £48.875 · Retail £3.024 · ratio 16.16×**
Decomposição: B2B vence em frequência (1.77×) E ticket (6.41×).

### 4. Dec/2010 é classe própria
Mean retention (mês 1+): **37.82%** vs ~22-25% das outras cohorts. **9.5pp acima da segunda colocada.** Curva é PLATÔ, não decaimento.

### 5. Holiday seasonality afeta ambos segmentos igualmente
Nov/2011: +89.2% transactions/dia · z=+4.79
B2B lift: +89.1% · Retail lift: +89.2% (diferença 0.1pp)
Fenômeno de mercado, não de segmento.

### 6. RFM concentração de revenue
B2B Champions: 16 customers (18.4%) → **75.5% do revenue B2B**
Retail Champions: 424 customers (11.1%) → 43.8% do revenue Retail
**Concentração 4× maior em B2B** = risco de perda por churn de conta única.

---

## Executive recommendations

**1. Early Intervention (Retail):**
Target: customers entrando no mês 4 com ≤ 2 purchases.
Action: reengagement campaign com recomendações.
Timing: dia 75-90 pós-aquisição.
Why: essa coorte tem só 6-17% de chance de high-LTV natural; alavancagem máxima.

**2. B2B Account Management:**
Target: 16 B2B Champions.
Action: named account manager + QBR quarterly.
Why: concentração 4× maior de revenue exige gestão dedicada.

**3. Holiday Campaign:**
Target: todos os segmentos.
Action: push de aquisição pré-Holiday (Out); retention campaign pós-Holiday (Jan).
Why: +89% de transactions em Nov não recorre mensalmente; failure to retain queima o investimento sazonal.

---

## Stack técnico

- **Python 3** (pandas, numpy, matplotlib) — cleaning, cohort math, LTV, RFM
- **Estatística manual** sem scipy — z-test, Cohen's h, prop test
- **Tableau Desktop** — dashboard final (Tableau Public)
- **GitHub** — versionamento e portfolio

---

## Decisões de modelagem tomadas

1. **CustomerID null (24.93%)** → excluído (sem ID, sem cohort)
2. **Country** → UK only (91.4% dos dados; resto é B2B internacional distorce médias)
3. **UnitPrice ≤ 0** → excluído (ajustes contábeis + inflam frequency)
4. **Cancelamentos (Qty<0)** → mantidos como negativos (LTV líquido)
5. **46 phantom customers** (net ≤ 0) → excluídos (histórico mutilado)
6. **Threshold B2B** = `avg_invoice_value ≥ £1.000` (cliff empírico + defensável)
7. **High-LTV** = top quartile dentro do segment
8. **Cohort** = mês da primeira compra

Documentação completa em `04_docs/methodology.md`.
