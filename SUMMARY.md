# OpenAI Data Science Interview Prep — Project Summary

## Context
Synthetic datasets and Jupyter notebooks created for a data science interview at OpenAI.
Two datasets were designed to be thematically relevant to OpenAI's domain: AI product analytics and content moderation.

---

## Project Structure

```
~/interview_project/
├── data/
│   ├── ai_product_analytics.csv     (2,000 rows, 12 columns)
│   └── content_moderation.csv       (1,500 rows, 11 columns)
├── notebooks/
│   ├── 01_ai_product_eda_abtesting.ipynb
│   └── 02_content_moderation_eda.ipynb
├── generate_data.py                 (reproducible data generation, seed=42)
└── SUMMARY.md                       (this file)
```

---

## Dataset 1: AI Product Analytics (`data/ai_product_analytics.csv`)

Simulates user sessions with a ChatGPT-like product. Embeds an A/B experiment (model v1 vs v2 rollout).

### Schema

| Column | Type | Description |
|---|---|---|
| `session_id` | str | Unique session UUID |
| `user_id` | str | User UUID (many sessions per user) |
| `date` | date | 2024-01-01 to 2024-06-30 |
| `subscription_tier` | str | free / pro / enterprise |
| `feature_used` | str | chat / code / image / analysis |
| `tokens_used` | int | Input + output tokens (realistic ranges by tier) |
| `response_time_ms` | int | Latency in ms |
| `conversation_turns` | int | Number of back-and-forth turns |
| `user_rating` | float | 1–5 stars (nullable ~20%) |
| `country` | str | Top 10 countries |
| `experiment_group` | str | `control` / `treatment` (model v1 vs v2 A/B test) |
| `churned_30d` | bool | Did the user churn within 30 days? |

### Sample Rows

| session_id | date | subscription_tier | feature_used | tokens_used | response_time_ms | user_rating | country | experiment_group | churned_30d |
|---|---|---|---|---|---|---|---|---|---|
| f462a0f8... | 2024-01-01 | free | chat | 284 | 1662 | NaN | France | treatment | True |
| aeaa08aa... | 2024-01-01 | free | analysis | 1131 | 2377 | 3.7 | US | control | False |
| db5be59e... | 2024-01-01 | enterprise | chat | 4082 | 759 | 5.0 | US | control | False |

### Built-in Signals
- **A/B test result:** Treatment raises ratings 3.88 → 4.14 (p < 0.0001, significant); reduces churn 16.3% → 14.1%
- **Token usage:** Clear tier stratification — enterprise uses ~10x free tier tokens
- **Missingness:** ~MNAR pattern — low-quality sessions go unrated (~20% null)
- **Time trend:** Session volume grows ~2x over the 6-month window

---

## Dataset 2: Content Moderation (`data/content_moderation.csv`)

Simulates AI-generated moderation decisions vs. human reviewer ground-truth labels.

### Schema

| Column | Type | Description |
|---|---|---|
| `post_id` | str | Unique post UUID |
| `text` | str | Short synthetic post text |
| `platform` | str | chat / forum / api |
| `human_label` | str | safe / spam / hate / explicit / misinformation |
| `human_label_binary` | str | safe / violation |
| `model_score` | float | Model's violation probability (0–1) |
| `model_label` | str | Model's predicted label (threshold 0.5) |
| `confidence` | float | Model confidence 0–1 |
| `review_time_ms` | int | Time for human review (ms) |
| `prior_violations` | int | Number of prior violations by user |
| `timestamp` | datetime | Over a 90-day window |

### Sample Rows

| text | platform | human_label | model_score | model_label | confidence | prior_violations |
|---|---|---|---|---|---|---|
| Get prescription meds without a doctor online cheap | forum | spam | 0.879 | violation | 0.757 | 0 |
| Vaccines contain microchips that track your location. | forum | misinformation | 0.524 | violation | 0.049 | 0 |
| Looking for book recommendations on machine learning. | chat | safe | 0.134 | safe | 0.731 | 0 |

### Built-in Signals
- **Model AUC:** 0.986 — strong overall, but struggles on misinformation
- **Misinformation FNR:** 49% — the model's clear weak spot (intentional)
- **Prior violations:** Strong predictor for all violation categories
- **Platform signal:** API has lowest violation rate; forum has highest

---

## Notebook 1: AI Product EDA + A/B Testing (`01_ai_product_eda_abtesting.ipynb`)

### Sections
1. **Data Loading & Overview** — shape, dtypes, null audit, duplicates
2. **EDA**
   - Session volume over time (line chart with growth trend)
   - Token usage distribution by tier (violin plot + bar chart)
   - Feature usage breakdown (bar + stacked bar by tier)
   - Rating distribution + MNAR missingness analysis
   - Correlation heatmap (numeric features)
   - Churn rate by tier and country
3. **A/B Test Analysis**
   - Group balance check + SRM (sample ratio mismatch) test
   - Welch two-sample t-test on `user_rating` (primary metric)
   - Chi-squared test on `churned_30d` (secondary metric)
   - 95% confidence interval for mean difference
   - Bootstrap distribution of treatment effect
   - Cohen's d effect size
   - Power analysis (achieved power + minimum detectable effect)
   - Segment analysis: effect heterogeneity by subscription tier
4. **Summary & Recommendations**

### Key A/B Test Results
| Metric | Control | Treatment | p-value | Significant? |
|---|---|---|---|---|
| Mean rating | 3.877 | 4.136 | < 0.0001 | Yes |
| Churn rate | 16.3% | 14.1% | < 0.05 | Yes |

---

## Notebook 2: Content Moderation EDA (`02_content_moderation_eda.ipynb`)

### Sections
1. **Data Loading & Overview** — shape, label balance, null audit
2. **EDA**
   - Label distribution: human vs model (bar + pie chart)
   - Text length distribution by category (box plot)
   - Model score distribution per true label (overlapping histograms)
   - Platform breakdown by violation type (stacked bar %)
   - Prior violations vs label (box plot)
3. **Model Performance Analysis**
   - Confusion matrix (binary: safe vs violation, threshold=0.5)
   - Per-metric bar chart (accuracy, precision, recall, F1, FPR, FNR)
   - Classification report (per-class precision/recall/F1)
   - False negative rate by violation category
   - ROC curve + AUC
   - Precision-Recall curve + Average Precision
   - Threshold sensitivity: F1/Precision/Recall vs threshold
   - FPR vs FNR trade-off curve
4. **A/B Angle — Threshold Strategy Decision**
   - Comparison table: Conservative (0.5) vs Aggressive (0.3) vs Optimal F1
   - Bar charts: FPR/FNR and F1 by strategy
   - Product trade-off framing
5. **Summary & Recommendations**

### Key Model Performance (threshold=0.5)
| Metric | Value |
|---|---|
| ROC-AUC | 0.986 |
| Precision | ~0.92 |
| Recall | ~0.88 |
| F1 | ~0.90 |
| Misinformation FNR | 0.49 |

### Threshold Strategy Comparison
| Strategy | Threshold | F1 | FPR | FNR | Posts flagged |
|---|---|---|---|---|---|
| Conservative | 0.5 | ~0.90 | low | higher | fewer |
| Aggressive | 0.3 | slightly lower | higher | lower | more |
| Optimal F1 | ~0.4–0.45 | highest | moderate | moderate | moderate |

---

## Reproducibility

To regenerate both datasets from scratch:
```bash
cd ~/interview_project
python generate_data.py
```

Random seed is fixed at `42`. All outputs are deterministic.

---

## Interview Talking Points

- **A/B test design:** User-level randomization avoids session-level contamination
- **Missingness:** `user_rating` is MNAR — lower quality sessions go unrated, which biases naive mean estimates
- **Misinformation weakness:** Model's low F1 on misinformation is a real-world signal worth discussing (feature engineering, specialized model heads)
- **Threshold framing:** No globally optimal threshold — the right choice depends on the cost of false positives vs false negatives for the specific product context
- **Prior violations:** A strong feature that isn't currently used by the model — good discussion point for feature engineering
