# India Public Opinion & Voter Sentiment Analytics Engine

I built an end-to-end analytics pipeline to study public opinion and swing-voter behavior in India using **real, free, publicly available survey and election datasets** (123,360 total rows).

Everything runs on **Python, PostgreSQL, Excel, Streamlit, and Power BI**.

---

## Why I Built This

Most portfolio projects use toy, pre-cleaned CSVs. I wanted to build something closer to real analytics work: take authentic Indian survey and election data, handle messy real-world data issues, design a proper relational SQL database, run formal statistical tests, train explainable ML models without target leakage, and publish the findings for both technical and non-technical stakeholders.

---

## Datasets Used (123,360 Authentic Rows)

| Dataset | Size | How I Used It |
| :--- | :---: | :--- |
| **Pew Research Center — India Survey (2019–2020)** | 29,999 respondents | Main individual-level survey (normalized to 239,992 response rows across 8 questions) |
| **TCPD / Lok Dhaba — General Elections** | 91,669 rows | Historical Lok Sabha turnout, winning margins, and party vote-share trends |
| **World Values Survey (WVS) — Wave 7 India (2023)** | 1,692 respondents | Institutional trust benchmark (Police, Courts, Govt, Political Parties, Parliament) |

> Raw downloads are kept out of this repo via `.gitignore` to respect dataset redistribution terms. You can download them free from Pew Research Center (`DOI: 10.58094/rfte-a185`), Lok Dhaba (Ashoka University), and the World Values Survey portal.

---

## What I Did in This Project

### 1. Data Cleaning Showcase (Before → After)
To prove the ETL pipeline handles real messiness without ever modifying the original files, I wrote `src/inject_mess.py` to introduce reproducible India-specific flaws into a working copy (`seed=42`), then cleaned and audited everything with Pandas in `src/clean_and_load.py`:

- **Deduplication:** `30,598` messy rows (`599` exact & near duplicates) → **`29,999` unique respondents (100% recovered)**
- **Label standardization:** Fixed messy zone names (`"north"`, `"N. India"`, `"NORTH "`), urban/rural tags (`"Metro"`, `"Village"`), and party labels (`"B.J.P."`, `"Congress"`, `"Prefer not to say"`) into canonical lookup codes
- **Date parsing:** Standardized `4,499` mixed date formats (`DD/MM/YYYY`, `Mon DD, YYYY`, `YYYY-MM-DD`) into ISO `YYYY-MM-DD` with `0` unparseable dates
- **Outliers & refusals:** Caught `120` invalid survey weights (negative or `> 20`, imputed to median `0.683`) and `118` invalid/refused age codes (`-5`, `152`, `998`, `999`)

Full audit trail: `data/exports/data_quality_report.csv`.

### 2. Normalized PostgreSQL Schema (3NF)
I designed a 5-table relational schema in `sql/schema_postgres.sql` with foreign keys, `CHECK` constraints, indexes, and an analytics view (`vw_voter_analytics`):
- **Dimensions:** `regions` (12), `parties` (5), `questions` (8)
- **Core tables:** `respondents` (29,999) and `responses` (239,992)
- Reusable CTE and window-function queries live in `sql/analytics_queries.sql`.

### 3. Statistical Hypothesis Testing
Using `scipy` and `statsmodels` (`src/stats_analysis.py`), I ran Chi-square tests (with Cramér's V effect sizes) and two-proportion z-tests against swing/undecided voter status:
- **Strongest significant differences (`p < 0.05`):** Interview Language (`z = -25.13`, `p = 2.31e-139`), Indian Zonal Council (`χ² = 568.97`, `p = 1.02e-120`), Caste Category (`χ² = 63.97`), Age Group (`χ² = 50.55`), Monthly Income (`χ² = 40.67`), Education (`χ² = 16.50`), and Gender (`χ² = 7.64`).
- **Notable non-finding:** Urban vs. Rural swing voter share showed **no statistically significant difference** (`p = 0.816`).

### 4. Predictive Modeling (Zero Target Leakage)
In `src/train_model.py`, I predicted `is_swing_voter` (`24,882` labeled rows, `66.82%` positive rate) using demographics, zone, urban/rural status, economic hardship, democracy preference, religion salience, and social media usage. Party preference and favorability columns were **strictly excluded** from features to avoid leakage.

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test F1 |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** (baseline + odds ratios) | `0.6472 ± 0.0086` | `0.6432` | `0.6283` |
| **XGBoost Classifier** (feature gain importance) | **`0.6856 ± 0.0102`** | **`0.6826`** | **`0.6892`** |

### 5. Interactive Dashboard, Excel Workbook & Power BI
- **Streamlit + Plotly (`app/dashboard.py`):** 4-tab web app (Executive Overview, Statistical Deep Dive, ML Insights & Live Swing Probability Simulator, Historical TCPD & WVS Context). Connects live to PostgreSQL when available and falls back automatically to `data/processed/` CSVs.
- **Excel Stakeholder Report (`reports/india_voter_sentiment_report.xlsx`):** 7 tabs generated via `openpyxl`, featuring `XLOOKUP` zone summaries, an embedded chart, conditional formatting for `p < 0.05`, model comparison, a 5,000-row Pivot-ready Excel Table, and TCPD election trends.
- **Power BI Ready:** Clean star-schema CSVs (`regions`, `parties`, `questions`, `respondents`, `responses`, plus TCPD & WVS benchmarks) exported to `data/exports/powerbi/`.

---

## Project Structure

```text
├── app/dashboard.py              # Interactive Streamlit + Plotly app
├── sql/
│   ├── schema_postgres.sql       # Normalized PostgreSQL DDL + vw_voter_analytics
│   └── analytics_queries.sql     # KPI, CTE & window-function queries
├── src/
│   ├── inject_mess.py            # Reproducible India messy-data injector
│   ├── clean_and_load.py         # Pandas ETL, normalizer & PostgreSQL loader
│   ├── db_postgres.py            # SQLAlchemy + psycopg2 helper
│   ├── stats_analysis.py         # Chi-square, Cramer's V, z-tests & plots
│   ├── train_model.py            # Logistic Regression & XGBoost pipelines
│   └── export_excel.py           # Automated stakeholder .xlsx generator
├── data/
│   ├── processed/                # Cleaned normalized CSVs (PostgreSQL fallback)
│   └── exports/                  # Audit logs, stats, metrics & Power BI CSVs
├── models/                       # Saved scikit-learn / XGBoost .joblib pipelines
├── reports/
│   ├── figures/                  # Generated charts (PNG)
│   └── india_voter_sentiment_report.xlsx
├── .env.example
└── requirements.txt
```

---

## How to Run Locally

```powershell
# 1. Install dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. (Optional) Configure PostgreSQL
# Copy .env.example to .env, add your local postgres password, create database 'voter_sentiment_india'
python src/db_postgres.py
python src/clean_and_load.py --load-pg-only

# 3. Run the Streamlit dashboard (works immediately with CSV fallback even without PostgreSQL)
streamlit run app/dashboard.py
```

To regenerate the entire pipeline from the raw Pew, TCPD, and WVS files (after placing them in `data/raw_authentic/`):

```powershell
python src/inject_mess.py
python src/clean_and_load.py
python src/stats_analysis.py
python src/train_model.py
python src/export_excel.py
```

---

## Dashboard Screenshots

### 1. Executive Overview
![Executive Overview](assets/01_executive_overview.png)

### 2. Statistical Deep Dive — Chi-Square & Two-Proportion z-Tests
![Statistical Tests](assets/02_statistical_tests.png)

### 3. Interactive Cross-Tabulation Heatmap (Age Group vs. Urban/Rural)
![Cross-Tab Heatmap](assets/03_crosstab_heatmap.png)

### 4. ML Insights, Feature Importance & Live Swing Voter Simulator
![ML Insights and Simulator](assets/04_ml_insights_simulator.png)

### 5. Historical Context — TCPD Lok Sabha & WVS India (2023)
![Historical Context](assets/05_historical_context_tcpd_wvs.png)

---

## Key Visuals

All charts are saved under `reports/figures/`:
- `swing_by_zone.png` — Swing/undecided voter share by Indian zonal council
- `party_share_by_zone.png` — Party preference breakdown across zones
- `heatmap_age_urban_swing.png` — Swing rate heatmap (Age Group × Urban/Rural)
- `economic_hardship_urban_rural.png` — Food, healthcare & housing hardship gap
- `roc_comparison.png` & `feature_importance.png` — Model ROC curves and top XGBoost drivers
