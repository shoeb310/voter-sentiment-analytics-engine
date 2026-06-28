"""Interactive Streamlit Dashboard — India Public Opinion & Voter Sentiment Analytics Engine.

Automatically reads from PostgreSQL when configured & running; seamlessly falls back to
cleaned normalized CSVs in data/processed/ so the app works immediately on any machine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PROC_DIR = PROJECT_ROOT / "data" / "processed"
EXPORT_DIR = PROJECT_ROOT / "data" / "exports"
PBI_DIR = EXPORT_DIR / "powerbi"
MODEL_DIR = PROJECT_ROOT / "models"

st.set_page_config(
    page_title="India Voter Sentiment Analytics Engine",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, str]:
    """Load analytic dataset from PostgreSQL if reachable, else cleaned CSVs."""
    source = "CSV Fallback (data/processed/)"
    try:
        from src.db_postgres import get_engine, test_connection

        test_connection()
        engine = get_engine()
        resp = pd.read_sql("SELECT * FROM respondents", engine)
        reg = pd.read_sql("SELECT region_id, zone, urban_rural_type FROM regions", engine)
        pty = pd.read_sql("SELECT party_id, party_code, alliance FROM parties", engine)
        res = pd.read_sql("SELECT respondent_id, question_id, sentiment_score FROM responses", engine)
        q = pd.read_sql("SELECT question_id, question_code FROM questions", engine)
        source = "PostgreSQL (live)"
    except Exception:
        resp = pd.read_csv(PROC_DIR / "respondents.csv")
        reg = pd.read_csv(PROC_DIR / "regions.csv")[["region_id", "zone", "urban_rural_type"]]
        pty = pd.read_csv(PROC_DIR / "parties.csv")[["party_id", "party_code", "alliance"]]
        res = pd.read_csv(PROC_DIR / "responses.csv")[["respondent_id", "question_id", "sentiment_score"]]
        q = pd.read_csv(PROC_DIR / "questions.csv")[["question_id", "question_code"]]

    df = resp.merge(reg, on="region_id", how="left").merge(pty, on="party_id", how="left")
    res_q = res.merge(q, on="question_id", how="left")
    piv = res_q.pivot_table(
        index="respondent_id",
        columns="question_code",
        values="sentiment_score",
        aggfunc="first",
    ).reset_index()
    return df.merge(piv, on="respondent_id", how="left"), source


@st.cache_resource
def load_models():
    xgb_path = MODEL_DIR / "xgb_swing.joblib"
    lr_path = MODEL_DIR / "logreg_swing.joblib"
    xgb_m = joblib.load(xgb_path) if xgb_path.exists() else None
    lr_m = joblib.load(lr_path) if lr_path.exists() else None
    return xgb_m, lr_m


def main() -> None:
    df, data_source = load_data()
    st.title("India Public Opinion & Voter Sentiment Analytics Engine")
    st.caption(
        f"Authentic Datasets: Pew India 2019-2020 (n=29,999) · TCPD Lok Sabha (91,669) · WVS India 2023 (1,692)  |  Data Source: **{data_source}**"
    )

    # Sidebar Filters
    st.sidebar.header("Filter Voters")
    zones = sorted(df["zone"].dropna().unique().tolist())
    sel_zones = st.sidebar.multiselect("Indian Zone", zones, default=zones)

    urbans = sorted(df["urban_rural_type"].dropna().unique().tolist())
    sel_urban = st.sidebar.multiselect("Urban / Rural", urbans, default=urbans)

    ages = sorted([a for a in df["age_group"].dropna().unique().tolist() if a != "Unknown"])
    sel_ages = st.sidebar.multiselect("Age Group", ages, default=ages)

    incomes = sorted([i for i in df["income_bracket"].dropna().unique().tolist() if i != "No Response"])
    sel_inc = st.sidebar.multiselect("Income Bracket", incomes, default=incomes)

    filt = df[
        df["zone"].isin(sel_zones)
        & df["urban_rural_type"].isin(sel_urban)
        & (df["age_group"].isin(sel_ages) | (df["age_group"] == "Unknown"))
        & (df["income_bracket"].isin(sel_inc) | (df["income_bracket"] == "No Response"))
    ].copy()

    if filt.empty:
        st.warning("No respondents match your current filters. Adjust sidebar selections.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Executive Overview", "Statistical Deep Dive", "ML Insights & Simulator", "Historical Context (TCPD & WVS)"]
    )

    # ---- Tab 1: Executive Overview ----
    with tab1:
        valid = filt.dropna(subset=["is_swing_voter"])
        swing_pct = 100.0 * valid["is_swing_voter"].mean() if len(valid) else 0.0
        bjp_pct = 100.0 * (filt["party_code"] == "BJP").mean()
        inc_pct = 100.0 * (filt["party_code"] == "INC").mean()
        food_hard = 100.0 * (filt["Q_POV_FOOD"].dropna() == -1).mean() if "Q_POV_FOOD" in filt else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Respondents", f"{len(filt):,}")
        c2.metric("Swing / Undecided %", f"{swing_pct:.1f}%")
        c3.metric("BJP / INC Closest %", f"{bjp_pct:.1f}% / {inc_pct:.1f}%")
        c4.metric("Food Hardship %", f"{food_hard:.1f}%")

        col_l, col_r = st.columns(2)
        with col_l:
            z_grp = (
                valid.groupby("zone", as_index=False)["is_swing_voter"]
                .mean()
                .assign(swing_pct=lambda d: d["is_swing_voter"] * 100)
                .sort_values("swing_pct", ascending=False)
            )
            fig_z = px.bar(
                z_grp,
                x="zone",
                y="swing_pct",
                color="swing_pct",
                color_continuous_scale="Viridis",
                title="Swing Voter Share (%) by Indian Zonal Council",
                labels={"zone": "Zone", "swing_pct": "Swing Voter %"},
            )
            st.plotly_chart(fig_z, use_container_width=True)

        with col_r:
            p_grp = (
                filt.groupby(["zone", "party_code"], as_index=False)
                .size()
                .rename(columns={"size": "count"})
            )
            fig_p = px.bar(
                p_grp,
                x="zone",
                y="count",
                color="party_code",
                barmode="stack",
                title="Party Preference Composition by Zone",
                labels={"zone": "Zone", "count": "Respondents", "party_code": "Party"},
            )
            st.plotly_chart(fig_p, use_container_width=True)

        # Economic hardship comparison
        hard_rows = []
        for col, lbl in [("Q_POV_FOOD", "Food"), ("Q_POV_HEALTH", "Healthcare"), ("Q_POV_HOUSING", "Housing / Rent")]:
            if col in filt:
                for ur in sorted(filt["urban_rural_type"].dropna().unique()):
                    s = filt.loc[filt["urban_rural_type"] == ur, col].dropna()
                    if len(s):
                        hard_rows.append({"Category": lbl, "Area": ur, "Hardship %": round(100.0 * (s == -1).mean(), 2)})
        if hard_rows:
            fig_h = px.bar(
                pd.DataFrame(hard_rows),
                x="Category",
                y="Hardship %",
                color="Area",
                barmode="group",
                title="Reported Economic Hardship (Past Year): Urban vs. Rural",
            )
            st.plotly_chart(fig_h, use_container_width=True)

    # ---- Tab 2: Statistical Deep Dive ----
    with tab2:
        st.subheader("Chi-Square Tests & Two-Proportion z-Tests")
        stats_path = EXPORT_DIR / "statistical_tests.csv"
        if stats_path.exists():
            stats_df = pd.read_csv(stats_path)
            st.dataframe(stats_df, use_container_width=True, hide_index=True)

        st.subheader("Interactive Cross-Tabulation Heatmap (Swing %)")
        x_dim = st.selectbox("Row Dimension", ["age_group", "income_bracket", "caste_category", "education_level", "zone"])
        y_dim = st.selectbox("Column Dimension", ["urban_rural_type", "gender", "language", "zone"])
        valid = filt.dropna(subset=["is_swing_voter"])
        if x_dim != y_dim and len(valid):
            heat = pd.pivot_table(valid, values="is_swing_voter", index=x_dim, columns=y_dim, aggfunc="mean") * 100
            fig_hm = px.imshow(
                heat.round(1),
                text_auto=True,
                color_continuous_scale="YlOrRd",
                title=f"Swing Voter %: {x_dim} vs. {y_dim}",
                labels={"color": "Swing %"},
            )
            st.plotly_chart(fig_hm, use_container_width=True)

    # ---- Tab 3: ML Insights & Simulator ----
    with tab3:
        metrics_path = EXPORT_DIR / "model_metrics.json"
        imp_path = EXPORT_DIR / "feature_importance.csv"
        if metrics_path.exists():
            m_data = json.loads(metrics_path.read_text(encoding="utf-8"))
            st.subheader("Model Performance (5-Fold Stratified CV + Holdout Test)")
            st.dataframe(
                pd.DataFrame([{k: v for k, v in m.items() if k != "confusion_matrix"} for m in m_data["models"]]),
                use_container_width=True,
                hide_index=True,
            )
        if imp_path.exists():
            imp_df = pd.read_csv(imp_path).head(15).iloc[::-1]
            fig_imp = px.bar(
                imp_df,
                x="xgb_importance",
                y="feature",
                orientation="h",
                title="Top 15 Predictors of Swing Voter Status (XGBoost Gain Share)",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        xgb_m, lr_m = load_models()
        if xgb_m is not None:
            st.subheader("Live Voter Swing Probability Simulator")
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                s_zone = st.selectbox("Zone", ["North", "South", "East", "West", "Central", "Northeast"], key="sim_z")
                s_urb = st.selectbox("Area", ["Urban", "Rural"], key="sim_u")
                s_age = st.selectbox("Age Group", ["18-25", "26-34", "35-44", "45-59", "60+"], key="sim_a")
            with sc2:
                s_gen = st.selectbox("Gender", ["Male", "Female"], key="sim_g")
                s_inc = st.selectbox("Income", ["Rs. 10,000 and below", "Rs. 10,001 and above"], key="sim_i")
                s_edu = st.selectbox("Education", ["No Formal Schooling", "Primary", "Lower Secondary", "Upper Secondary", "College Graduate+"], key="sim_e")
            with sc3:
                s_caste = st.selectbox("Caste Category", ["General", "OBC", "SC", "ST", "MBC"], key="sim_c")
                s_lang = st.selectbox("Language", ["Hindi", "Non-Hindi Regional"], key="sim_l")
                s_food = st.selectbox("Food Hardship?", ["No (-no hardship)", "Yes (hardship)"], key="sim_f")

            row = pd.DataFrame(
                [
                    {
                        "zone": s_zone,
                        "urban_rural_type": s_urb,
                        "age_group": s_age,
                        "gender": s_gen,
                        "income_bracket": s_inc,
                        "education_level": s_edu,
                        "caste_category": s_caste,
                        "language": s_lang,
                        "Q_POV_FOOD": -1 if s_food.startswith("Yes") else 1,
                        "Q_POV_HEALTH": 1,
                        "Q_POV_HOUSING": 1,
                        "Q_DEMOCRACY": 1,
                        "Q_RELIGION_IMP": 2,
                        "Q_SOCIAL_MEDIA": 1,
                    }
                ]
            )
            prob_xgb = float(xgb_m.predict_proba(row)[0, 1]) * 100
            prob_lr = float(lr_m.predict_proba(row)[0, 1]) * 100 if lr_m is not None else prob_xgb
            st.metric("Predicted Swing Voter Probability (XGBoost)", f"{prob_xgb:.1f}%", delta=f"LogReg: {prob_lr:.1f}%")

    # ---- Tab 4: Historical Context (TCPD & WVS) ----
    with tab4:
        st.subheader("TCPD / Lok Dhaba — Historical Lok Sabha Trends (91,669 Candidate Rows)")
        tcpd_yr_path = PBI_DIR / "tcpd_yearly_trends.csv"
        if tcpd_yr_path.exists():
            t_yr = pd.read_csv(tcpd_yr_path)
            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(x=t_yr["year"], y=t_yr["avg_turnout_pct"], mode="lines+markers", name="Avg Turnout %"))
            fig_t.add_trace(go.Scatter(x=t_yr["year"], y=t_yr["avg_winning_margin_pct"], mode="lines+markers", name="Avg Winning Margin %"))
            fig_t.update_layout(title="India Lok Sabha Turnout vs. Winning Margin (%)", xaxis_title="Election Year", yaxis_title="Percentage (%)")
            st.plotly_chart(fig_t, use_container_width=True)

        st.subheader("WVS Wave 7 India (2023) — Institutional Trust Benchmark (n=1,692)")
        wvs_path = PBI_DIR / "wvs_india_2023_trust.csv"
        if wvs_path.exists():
            wvs_df = pd.read_csv(wvs_path)
            fig_w = px.bar(
                wvs_df.sort_values("trust_pct", ascending=False),
                x="institution",
                y="trust_pct",
                title="% Expressing 'A Great Deal' or 'Quite a Lot' of Confidence (WVS India 2023)",
                labels={"institution": "Institution", "trust_pct": "Trust %"},
            )
            st.plotly_chart(fig_w, use_container_width=True)


if __name__ == "__main__":
    main()
