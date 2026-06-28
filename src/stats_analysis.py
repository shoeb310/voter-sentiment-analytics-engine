"""Statistical & demographic analysis on cleaned India voter sentiment data.

Runs:
  - Cross-tabulations of swing voter % and party preference across Zone, Urban/Rural,
    Age Group, Income Bracket, Gender, Caste Category, and Education.
  - Chi-square tests of independence with Cramer's V effect size.
  - Two-proportion z-tests (Urban vs Rural, Lower vs Higher Income, Hindi vs Non-Hindi).
  - Saves CSV tables to data/exports/ and publication-ready PNGs to reports/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportions_ztest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
EXPORT_DIR = PROJECT_ROOT / "data" / "exports"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

sns.set_theme(style="whitegrid", palette="deep")


def load_analytic_frame() -> pd.DataFrame:
    """Load cleaned normalized CSVs (works identically to PostgreSQL vw_voter_analytics)."""
    resp = pd.read_csv(PROC_DIR / "respondents.csv")
    reg = pd.read_csv(PROC_DIR / "regions.csv")
    pty = pd.read_csv(PROC_DIR / "parties.csv")
    res = pd.read_csv(PROC_DIR / "responses.csv")
    q = pd.read_csv(PROC_DIR / "questions.csv")

    df = resp.merge(reg[["region_id", "zone", "urban_rural_type"]], on="region_id", how="left")
    df = df.merge(pty[["party_id", "party_code", "alliance"]], on="party_id", how="left")

    # Pivot key question sentiment scores to respondent level
    res_q = res.merge(q[["question_id", "question_code"]], on="question_id", how="left")
    piv = res_q.pivot_table(
        index="respondent_id",
        columns="question_code",
        values="sentiment_score",
        aggfunc="first",
    ).reset_index()
    return df.merge(piv, on="respondent_id", how="left")


def cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    denom = n * max(1, min(r - 1, c - 1))
    return float(np.sqrt(chi2 / denom))


def run_chi_square_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run Chi-square tests of independence vs. is_swing_voter."""
    valid = df.dropna(subset=["is_swing_voter"]).copy()
    dims = [
        ("zone", "Indian Zonal Council"),
        ("urban_rural_type", "Urban vs Rural"),
        ("age_group", "Age Group"),
        ("income_bracket", "Monthly Income Bracket"),
        ("gender", "Gender"),
        ("caste_category", "Caste Category"),
        ("education_level", "Education Level"),
        ("language", "Interview Language"),
    ]
    rows = []
    for col, label in dims:
        sub = valid[valid[col].notna() & (~valid[col].isin(["Unknown", "No Response"]))]
        ct = pd.crosstab(sub[col], sub["is_swing_voter"])
        chi2, p_val, dof, _ = chi2_contingency(ct)
        v = cramers_v(chi2, len(sub), ct.shape[0], ct.shape[1])
        rows.append(
            {
                "test_type": "Chi-Square",
                "dimension": label,
                "comparison": f"{col} vs Swing Voter",
                "n_sample": int(len(sub)),
                "statistic": round(float(chi2), 3),
                "dof": int(dof),
                "p_value": float(f"{p_val:.4e}"),
                "effect_size_cramers_v": round(v, 4),
                "significant_at_0_05": "Yes" if p_val < 0.05 else "No",
            }
        )
    return pd.DataFrame(rows)


def run_proportion_ztests(df: pd.DataFrame) -> pd.DataFrame:
    """Run two-proportion z-tests comparing swing voter rates between key groups."""
    valid = df.dropna(subset=["is_swing_voter"]).copy()
    comparisons = [
        ("urban_rural_type", "Urban", "Rural", "Urban vs Rural"),
        ("income_bracket", "Rs. 10,000 and below", "Rs. 10,001 and above", "Lower vs Higher Income"),
        ("gender", "Female", "Male", "Female vs Male"),
        ("language", "Hindi", "Non-Hindi Regional", "Hindi vs Non-Hindi"),
    ]
    rows = []
    for col, g1, g2, label in comparisons:
        s1 = valid.loc[valid[col] == g1, "is_swing_voter"]
        s2 = valid.loc[valid[col] == g2, "is_swing_voter"]
        if len(s1) == 0 or len(s2) == 0:
            continue
        count = np.array([int(s1.sum()), int(s2.sum())])
        nobs = np.array([len(s1), len(s2)])
        z_stat, p_val = proportions_ztest(count, nobs)
        p1, p2 = count[0] / nobs[0], count[1] / nobs[1]
        rows.append(
            {
                "test_type": "Two-Proportion z-test",
                "dimension": label,
                "comparison": f"{g1} ({p1*100:.1f}%) vs {g2} ({p2*100:.1f}%)",
                "n_sample": int(nobs.sum()),
                "statistic": round(float(z_stat), 3),
                "dof": 1,
                "p_value": float(f"{p_val:.4e}"),
                "effect_size_cramers_v": round(abs(p1 - p2), 4),
                "significant_at_0_05": "Yes" if p_val < 0.05 else "No",
            }
        )
    return pd.DataFrame(rows)


def build_zone_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create zone-level KPI summary used by Excel XLOOKUP, Streamlit, and Power BI."""
    valid = df.dropna(subset=["is_swing_voter"]).copy()
    z = (
        valid.groupby("zone", as_index=False)
        .agg(
            respondents=("respondent_id", "count"),
            swing_voters=("is_swing_voter", "sum"),
            swing_pct=("is_swing_voter", lambda s: round(100.0 * s.mean(), 2)),
            bjp_pref_pct=("party_code", lambda s: round(100.0 * (s == "BJP").mean(), 2)),
            inc_pref_pct=("party_code", lambda s: round(100.0 * (s == "INC").mean(), 2)),
            other_undecided_pct=("party_code", lambda s: round(100.0 * s.isin(["OTHER", "UNDECIDED"]).mean(), 2)),
            food_hardship_pct=("Q_POV_FOOD", lambda s: round(100.0 * (s == -1).mean(), 2)),
            health_hardship_pct=("Q_POV_HEALTH", lambda s: round(100.0 * (s == -1).mean(), 2)),
            housing_hardship_pct=("Q_POV_HOUSING", lambda s: round(100.0 * (s == -1).mean(), 2)),
        )
        .sort_values("swing_pct", ascending=False)
    )
    return z


def generate_figures(df: pd.DataFrame, zone_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    valid = df.dropna(subset=["is_swing_voter"]).copy()

    # 1. Swing Voter % by Indian Zone
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=zone_df, x="zone", y="swing_pct", palette="viridis", ax=ax)
    ax.set_title("Swing / Undecided Voter Share by Indian Zonal Council (Pew India, n=29,999)")
    ax.set_xlabel("Indian Zone")
    ax.set_ylabel("Swing Voter Share (%)")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "swing_by_zone.png", dpi=150)
    plt.close(fig)

    # 2. Party Preference Share by Zone (Stacked bar)
    ct_pty = pd.crosstab(valid["zone"], valid["party_code"], normalize="index") * 100
    cols = [c for c in ["BJP", "INC", "OTHER", "UNDECIDED", "NO_RESPONSE"] if c in ct_pty.columns]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ct_pty[cols].plot(kind="bar", stacked=True, ax=ax, colormap="tab10")
    ax.set_title("Party Preference Distribution Across Indian Zones (%)")
    ax.set_xlabel("Indian Zone")
    ax.set_ylabel("Share of Respondents (%)")
    ax.legend(title="Party", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "party_share_by_zone.png", dpi=150)
    plt.close(fig)

    # 3. Heatmap: Swing % by Age Group x Urban/Rural
    sub = valid[~valid["age_group"].isin(["Unknown"]) & ~valid["urban_rural_type"].isin(["Unknown"])]
    heat = pd.pivot_table(sub, values="is_swing_voter", index="age_group", columns="urban_rural_type", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.heatmap(heat, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "Swing Voter %"}, ax=ax)
    ax.set_title("Swing Voter Rate (%): Age Group vs. Urban/Rural")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "heatmap_age_urban_swing.png", dpi=150)
    plt.close(fig)

    # 4. Economic Hardship Rates (Food, Health, Housing) Urban vs Rural
    hard = []
    for col, lbl in [("Q_POV_FOOD", "Food"), ("Q_POV_HEALTH", "Healthcare"), ("Q_POV_HOUSING", "Housing/Rent")]:
        for ur in ["Urban", "Rural"]:
            s = valid.loc[valid["urban_rural_type"] == ur, col].dropna()
            hard.append({"Hardship": lbl, "Area": ur, "Pct": 100.0 * (s == -1).mean()})
    hard_df = pd.DataFrame(hard)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=hard_df, x="Hardship", y="Pct", hue="Area", ax=ax)
    ax.set_title("Reported Economic Hardship in Past Year: Urban vs. Rural India")
    ax.set_ylabel("% Reporting Hardship")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "economic_hardship_urban_rural.png", dpi=150)
    plt.close(fig)


def main() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_analytic_frame()

    chi_df = run_chi_square_tests(df)
    z_df = run_proportion_ztests(df)
    stats_all = pd.concat([chi_df, z_df], ignore_index=True)
    stats_all.to_csv(EXPORT_DIR / "statistical_tests.csv", index=False)

    zone_df = build_zone_summary(df)
    zone_df.to_csv(EXPORT_DIR / "zone_summary.csv", index=False)

    generate_figures(df, zone_df)
    print(f"Saved statistical tests ({len(stats_all)} tests) -> {EXPORT_DIR / 'statistical_tests.csv'}")
    print(f"Saved zone summary ({len(zone_df)} zones) -> {EXPORT_DIR / 'zone_summary.csv'}")
    print(f"Saved 4 figures -> {FIG_DIR}")
    print("\nTop Statistical Results:")
    print(stats_all[["test_type", "dimension", "statistic", "p_value", "significant_at_0_05"]].to_string(index=False))


if __name__ == "__main__":
    main()
