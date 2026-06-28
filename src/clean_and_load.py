"""Pandas data-cleaning pipeline, relational normalizer, Power BI exporter & PostgreSQL loader.

Reads:
  - data/raw/pew_india_messy.csv          (29,999 authentic Pew India 2020 rows + injected mess)
  - data/raw_authentic/tcpd_elections/tcpd_general_elections.csv (91,669 rows)
  - data/raw_authentic/wvs_india_2023/wvs_wave7_india_numeric.csv (1,692 rows, sep=';')

Writes:
  - data/processed/{regions,parties,questions,respondents,responses}.csv
  - data/exports/powerbi/{...}.csv        (Star-schema CSVs ready for Power BI Desktop)
  - data/exports/data_quality_report.{csv,json}
  - Loads all 5 normalized tables into PostgreSQL if .env & server are available.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MESSY_CSV = PROJECT_ROOT / "data" / "raw" / "pew_india_messy.csv"
TCPD_CSV = PROJECT_ROOT / "data" / "raw_authentic" / "tcpd_elections" / "tcpd_general_elections.csv"
WVS_CSV = PROJECT_ROOT / "data" / "raw_authentic" / "wvs_india_2023" / "wvs_wave7_india_numeric.csv"

PROC_DIR = PROJECT_ROOT / "data" / "processed"
PBI_DIR = PROJECT_ROOT / "data" / "exports" / "powerbi"
EXPORT_DIR = PROJECT_ROOT / "data" / "exports"

# Canonical standardization dictionaries (handles messy labels)
ZONE_CANON = {
    "north": "North",
    "n. india": "North",
    "south": "South",
    "s. zone": "South",
    "south india": "South",
    "east": "East",
    "e-region": "East",
    "west": "West",
    "w. india": "West",
    "central": "Central",
    "c. zone": "Central",
    "northeast": "Northeast",
    "north-east": "Northeast",
    "ne india": "Northeast",
    "n.e.": "Northeast",
}

URBAN_CANON = {
    "urban": "Urban",
    "metro": "Urban",
    "city": "Urban",
    "rural": "Rural",
    "village": "Rural",
}

PARTY_CANON = {
    "bjp": "BJP",
    "b.j.p.": "BJP",
    "bharatiya janata party": "BJP",
    "inc": "INC",
    "congress": "INC",
    "indian national congress": "INC",
    "other": "OTHER",
    "regional/other": "OTHER",
    "undecided": "UNDECIDED",
    "no party": "UNDECIDED",
    "none": "UNDECIDED",
    "don't know": "UNDECIDED",
    "refused": "NO_RESPONSE",
    "prefer not to say": "NO_RESPONSE",
}

PARTIES_DIM = [
    ("BJP", "Bharatiya Janata Party", "NDA"),
    ("INC", "Indian National Congress", "INDIA"),
    ("OTHER", "Other / Regional Party", "Other"),
    ("UNDECIDED", "Undecided / No Party", "None"),
    ("NO_RESPONSE", "Refused / No Response", "None"),
]

AGE_GROUP_MAP = {1: "18-25", 2: "26-34", 3: "35-44", 4: "45-59", 5: "60+"}
AGE_MIDPOINT_MAP = {1: 22, 2: 30, 3: 40, 4: 52, 5: 67}
GENDER_MAP = {1: "Male", 2: "Female"}
INCOME_MAP = {1: "Rs. 10,000 and below", 2: "Rs. 10,001 and above"}
CASTE_MAP = {
    1: "General",
    2: "SC",
    3: "ST",
    4: "OBC",
    5: "MBC",
    96: "No Caste System",
    97: "None",
}
EDU_MAP = {
    0: "No Formal Schooling",
    1: "Primary",
    2: "Lower Secondary",
    3: "Upper Secondary",
    4: "Post-Secondary Non-Tertiary",
    5: "College Graduate+",
}
LANG_MAP = {1: "Hindi", 2: "Non-Hindi Regional"}

# Survey questions extracted into QUESTIONS + RESPONSES normalized tables
QUESTION_SPECS = [
    {
        "col": "QPTY2a",
        "question_code": "Q_FAV_BJP",
        "category": "Politics",
        "question_text": "Favorability opinion of the Bharatiya Janata Party (BJP)",
        "scale_type": "Likert-4",
        "label_map": {1: "Very favorable", 2: "Somewhat favorable", 3: "Somewhat unfavorable", 4: "Very unfavorable"},
        "score_map": {1: 2, 2: 1, 3: -1, 4: -2},
    },
    {
        "col": "QPTY2b",
        "question_code": "Q_FAV_INC",
        "category": "Politics",
        "question_text": "Favorability opinion of the Indian National Congress (INC)",
        "scale_type": "Likert-4",
        "label_map": {1: "Very favorable", 2: "Somewhat favorable", 3: "Somewhat unfavorable", 4: "Very unfavorable"},
        "score_map": {1: 2, 2: 1, 3: -1, 4: -2},
    },
    {
        "col": "QPOVa",
        "question_code": "Q_POV_FOOD",
        "category": "Economy",
        "question_text": "Lacked money in past year to buy food family needed (1=No hardship, -1=Hardship)",
        "scale_type": "Binary",
        "label_map": {1: "Yes (Had hardship)", 2: "No (No hardship)"},
        "score_map": {1: -1, 2: 1},
    },
    {
        "col": "QPOVb",
        "question_code": "Q_POV_HEALTH",
        "category": "Healthcare",
        "question_text": "Lacked money in past year for medical and health care needed",
        "scale_type": "Binary",
        "label_map": {1: "Yes (Had hardship)", 2: "No (No hardship)"},
        "score_map": {1: -1, 2: 1},
    },
    {
        "col": "QPOVc",
        "question_code": "Q_POV_HOUSING",
        "category": "Infrastructure",
        "question_text": "Lacked money in past year to pay rent or housing costs",
        "scale_type": "Binary",
        "label_map": {1: "Yes (Had hardship)", 2: "No (No hardship)"},
        "score_map": {1: -1, 2: 1},
    },
    {
        "col": "Q10",
        "question_code": "Q_DEMOCRACY",
        "category": "Governance",
        "question_text": "Preference for democratic government vs. leader with a strong hand",
        "scale_type": "Binary",
        "label_map": {1: "Democratic government", 2: "Strong-hand leader"},
        "score_map": {1: 1, 2: -1},
    },
    {
        "col": "Q35",
        "question_code": "Q_RELIGION_IMP",
        "category": "Social",
        "question_text": "How important is religion in your life?",
        "scale_type": "Likert-4",
        "label_map": {1: "Very important", 2: "Somewhat important", 3: "Not too important", 4: "Not at all important"},
        "score_map": {1: 2, 2: 1, 3: -1, 4: -2},
    },
    {
        "col": "Q81",
        "question_code": "Q_SOCIAL_MEDIA",
        "category": "Social",
        "question_text": "Uses social media apps such as Facebook or WhatsApp",
        "scale_type": "Binary",
        "label_map": {1: "Yes", 2: "No"},
        "score_map": {1: 1, 2: -1},
    },
]


def _normalize_text(series: pd.Series, mapping: dict[str, str], default: str) -> tuple[pd.Series, int]:
    """Strip, lowercase, map messy text variants to canonical labels; count fixed rows."""
    cleaned = series.astype(str).str.strip().str.lower()
    cleaned = cleaned.replace({"nan": np.nan, "none": np.nan, "n/a": np.nan, "": np.nan})
    mapped = cleaned.map(mapping)
    # Count rows where original non-null text differed from canonical output
    orig_non_null = series.notna() & (~series.astype(str).str.strip().str.lower().isin({"nan", "n/a", ""}))
    fixed_count = int((orig_non_null & (series.astype(str) != mapped.fillna(""))).sum())
    return mapped.fillna(default), fixed_count


def clean_and_normalize() -> dict[str, pd.DataFrame]:
    """Load messy CSV, clean all issues, log audit report, and build 5 normalized tables."""
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    PBI_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MESSY_CSV, low_memory=False)
    rows_before = len(df)
    audit_rows: list[dict[str, object]] = []

    def record(step: str, metric: str, before: object, after: object) -> None:
        audit_rows.append({"step": step, "metric": metric, "before": str(before), "after": str(after)})

    # 1. Deduplicate by respondent QRID (prefer rows with fewer nulls)
    df["_nulls"] = df.isna().sum(axis=1)
    df = df.sort_values("_nulls").drop_duplicates(subset=["QRID"], keep="first").drop(columns=["_nulls"])
    df = df.sort_values("QRID").reset_index(drop=True)
    dups_removed = rows_before - len(df)
    record("Deduplication", "Exact & near duplicate QRIDs removed", rows_before, len(df))

    # 2. Standardize messy categorical labels
    df["zone"], z_fixed = _normalize_text(df["zone_raw"], ZONE_CANON, "Unknown")
    record("Label Standardization", "Zone labels normalized", f"{z_fixed} messy", "6 canonical zones + Unknown")

    df["urban_rural_type"], u_fixed = _normalize_text(df["urban_raw"], URBAN_CANON, "Unknown")
    record("Label Standardization", "Urban/Rural labels normalized", f"{u_fixed} messy", "Urban / Rural / Unknown")

    df["party_code"], p_fixed = _normalize_text(df["party_raw"], PARTY_CANON, "NO_RESPONSE")
    record("Label Standardization", "Party labels normalized", f"{p_fixed} messy", "5 canonical party codes")

    # Fill Unknown zone/urban back from numeric REGION/Urban codes when missing in messy text
    fallback_zone = {1: "Northeast", 2: "North", 3: "Central", 4: "East", 5: "West", 6: "South"}
    fallback_urb = {1: "Urban", 2: "Rural"}
    mask_z = df["zone"] == "Unknown"
    df.loc[mask_z, "zone"] = df.loc[mask_z, "REGION"].map(fallback_zone).fillna("Unknown")
    mask_u = df["urban_rural_type"] == "Unknown"
    df.loc[mask_u, "urban_rural_type"] = df.loc[mask_u, "Urban"].map(fallback_urb).fillna("Unknown")

    # 3. Parse mixed date formats into ISO YYYY-MM-DD
    parsed_dates = pd.to_datetime(df["interview_date_raw"], format="mixed", dayfirst=True, errors="coerce")
    bad_dates = int(parsed_dates.isna().sum())
    df["survey_wave_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    record("Date Parsing", "Mixed date strings standardized to ISO", f"{len(df)} mixed", f"{bad_dates} unparseable")

    # 4. Outlier handling: survey weight must be in (0, 20]
    raw_wt = pd.to_numeric(df["weight"], errors="coerce")
    wt_outliers = int(((raw_wt <= 0) | (raw_wt > 20) | raw_wt.isna()).sum())
    valid_wt_median = float(raw_wt[(raw_wt > 0) & (raw_wt <= 20)].median())
    df["survey_weight"] = raw_wt.where((raw_wt > 0) & (raw_wt <= 20), valid_wt_median).round(4)
    record("Outlier Handling", "Survey weights outside (0, 20] imputed to median", wt_outliers, f"0 (median={valid_wt_median:.3f})")

    # 5. Outlier handling & sentinel cleaning: QAGErec must be in {1..5}
    raw_age_code = pd.to_numeric(df["QAGErec"], errors="coerce")
    age_outliers = int((~raw_age_code.isin([1, 2, 3, 4, 5])).sum())
    valid_age_code = raw_age_code.where(raw_age_code.isin([1, 2, 3, 4, 5]), np.nan)
    df["age_group"] = valid_age_code.map(AGE_GROUP_MAP).fillna("Unknown")
    df["age"] = valid_age_code.map(AGE_MIDPOINT_MAP).astype("Int64")
    record("Outlier Handling", "Invalid/refused QAGErec codes (incl. -5, 152, 998, 999)", age_outliers, "Set to Unknown/NULL")

    # 6. Other demographic mappings (sentinel 96/97/98/99 handled cleanly)
    df["gender"] = pd.to_numeric(df["QGEN"], errors="coerce").map(GENDER_MAP).fillna("No Response")
    df["income_bracket"] = pd.to_numeric(df["QINCINDrec"], errors="coerce").map(INCOME_MAP).fillna("No Response")
    df["education_level"] = pd.to_numeric(df["ISCED"], errors="coerce").map(EDU_MAP).fillna("No Response")
    df["caste_category"] = pd.to_numeric(df["QCASTE"], errors="coerce").map(CASTE_MAP).fillna("No Response")
    df["language"] = pd.to_numeric(df["QMLangRec"], errors="coerce").map(LANG_MAP).fillna("Unknown")
    df["religion_group"] = "Not Extracted"  # Kept anonymized/optional in summary schema

    # 7. Target variable: is_swing_voter
    # Definition grounded in authentic survey response:
    # 1 = Undecided/No party, OR likes/dislikes both BJP & INC ambiguously, OR Other/unaligned
    # 0 = Clear allegiance to BJP or INC (excluding Don't Know/Refused)
    q_bjp = pd.to_numeric(df["QPTY2a"], errors="coerce")
    q_inc = pd.to_numeric(df["QPTY2b"], errors="coerce")
    both_fav = q_bjp.isin([1, 2]) & q_inc.isin([1, 2])
    both_unfav = q_bjp.isin([3, 4]) & q_inc.isin([3, 4])

    df["is_swing_voter"] = np.where(
        df["party_code"] == "NO_RESPONSE",
        np.nan,
        np.where(
            df["party_code"].isin(["UNDECIDED", "OTHER"]) | both_fav | both_unfav,
            1,
            0,
        ),
    )
    swing_rate = round(100.0 * pd.Series(df["is_swing_voter"]).dropna().mean(), 2)
    record("Feature Engineering", "Swing voter label derived (QPTYrec + BJP/INC favorability)", "Raw codes", f"{swing_rate}% swing")

    # Build Dimension 1: REGIONS
    regions = (
        df[["zone", "urban_rural_type"]]
        .drop_duplicates()
        .sort_values(["zone", "urban_rural_type"])
        .reset_index(drop=True)
    )
    regions.insert(0, "region_id", np.arange(1, len(regions) + 1))
    regions["state_ut"] = regions["zone"] + " India (Zonal Council)"
    regions["population_weight"] = 100
    regions = regions[["region_id", "state_ut", "zone", "urban_rural_type", "population_weight"]]

    # Build Dimension 2: PARTIES
    parties = pd.DataFrame(PARTIES_DIM, columns=["party_code", "party_name", "alliance"])
    parties.insert(0, "party_id", np.arange(1, len(parties) + 1))

    # Build Dimension 3: QUESTIONS
    questions = pd.DataFrame(
        [
            {
                "question_id": i + 1,
                "question_code": q["question_code"],
                "category": q["category"],
                "question_text": q["question_text"],
                "scale_type": q["scale_type"],
            }
            for i, q in enumerate(QUESTION_SPECS)
        ]
    )

    # Map FKs onto RESPONDENTS
    reg_lookup = regions.set_index(["zone", "urban_rural_type"])["region_id"].to_dict()
    pty_lookup = parties.set_index("party_code")["party_id"].to_dict()

    respondents = pd.DataFrame(
        {
            "respondent_id": df["QRID"].astype("int64"),
            "region_id": [reg_lookup[(z, u)] for z, u in zip(df["zone"], df["urban_rural_type"])],
            "party_id": df["party_code"].map(pty_lookup).astype("int64"),
            "age": df["age"],
            "age_group": df["age_group"],
            "gender": df["gender"],
            "income_bracket": df["income_bracket"],
            "education_level": df["education_level"],
            "religion_group": df["religion_group"],
            "caste_category": df["caste_category"],
            "survey_wave_date": df["survey_wave_date"],
            "language": df["language"],
            "survey_weight": df["survey_weight"],
            "is_swing_voter": pd.Series(df["is_swing_voter"]).astype("Int64"),
        }
    )

    # Build Fact Table: RESPONSES (long format: 29,999 x 8 ≈ 240,000 rows)
    resp_chunks = []
    for idx, q in enumerate(QUESTION_SPECS):
        q_id = idx + 1
        vals = pd.to_numeric(df[q["col"]], errors="coerce")
        valid_keys = set(q["label_map"].keys())
        is_missing = (~vals.isin(valid_keys)).astype("int8")
        chunk = pd.DataFrame(
            {
                "respondent_id": df["QRID"].astype("int64").values,
                "question_id": q_id,
                "response_value": vals.map(q["label_map"]).fillna("Missing / Refused").values,
                "sentiment_score": vals.map(q["score_map"]).astype("Int64").values,
                "is_missing_flag": is_missing.values,
            }
        )
        resp_chunks.append(chunk)
    responses = pd.concat(resp_chunks, ignore_index=True)
    responses.insert(0, "response_id", np.arange(1, len(responses) + 1))
    record("Normalization", "Responses fact table rows created", len(df), f"{len(responses):,} rows (8 questions)")

    # Save audit report
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(EXPORT_DIR / "data_quality_report.csv", index=False)
    (EXPORT_DIR / "data_quality_report.json").write_text(
        json.dumps(
            {
                "rows_before": rows_before,
                "rows_after": len(respondents),
                "duplicates_removed": dups_removed,
                "responses_rows": len(responses),
                "steps": audit_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Export cleaned CSVs to both processed/ and exports/powerbi/
    tables = {
        "regions": regions,
        "parties": parties,
        "questions": questions,
        "respondents": respondents,
        "responses": responses,
    }
    for name, tbl in tables.items():
        tbl.to_csv(PROC_DIR / f"{name}.csv", index=False)
        tbl.to_csv(PBI_DIR / f"{name}.csv", index=False)

    # Export companion authentic benchmarks for Power BI & Streamlit
    _export_companion_benchmarks()

    print(f"Cleaned {len(respondents):,} unique respondents -> {len(responses):,} response rows.")
    print(f"Saved normalized CSVs to {PROC_DIR} and Power BI CSVs to {PBI_DIR}")
    return tables


def _export_companion_benchmarks() -> None:
    """Export compact authentic summaries from TCPD General Elections (91k) & WVS India (1.7k)."""
    if TCPD_CSV.exists():
        tcpd = pd.read_csv(
            TCPD_CSV,
            usecols=["year", "state_acronym", "party", "votes", "valid_votes", "turnout_percentage", "vote_share_percentage", "position", "margin_percentage"],
            low_memory=False,
        )
        # Winner margin & turnout trend by year + major party vote share
        tcpd_year = (
            tcpd[tcpd["position"] == 1]
            .groupby("year", as_index=False)
            .agg(
                constituencies=("position", "count"),
                avg_turnout_pct=("turnout_percentage", "mean"),
                avg_winning_margin_pct=("margin_percentage", "mean"),
                close_contests_under_5pct=("margin_percentage", lambda s: int((s < 5).sum())),
            )
        )
        tcpd_year.round(2).to_csv(PBI_DIR / "tcpd_yearly_trends.csv", index=False)

        top_parties = ["BJP", "INC", "CPI(M)", "SP", "BSP", "DMK", "AITC", "TDP", "JD(U)", "SHS"]
        tcpd_party = (
            tcpd[tcpd["party"].isin(top_parties) & (tcpd["year"] >= 1989)]
            .groupby(["year", "party"], as_index=False)
            .agg(
                candidates=("party", "count"),
                seats_won=("position", lambda s: int((s == 1).sum())),
                total_votes=("votes", "sum"),
                avg_vote_share_pct=("vote_share_percentage", "mean"),
            )
        )
        tcpd_party.round(2).to_csv(PBI_DIR / "tcpd_party_trends.csv", index=False)
        print(f"Exported TCPD election trends from {len(tcpd):,} authentic rows.")

    if WVS_CSV.exists():
        wvs = pd.read_csv(WVS_CSV, sep=";", low_memory=False)
        # Summary of key trust-in-institution questions (Q69 Police, Q70 Courts, Q71 Govt, Q72 Parties, Q73 Parliament)
        trust_cols = {
            "Q69": "Police",
            "Q70": "Courts",
            "Q71": "Government",
            "Q72": "Political Parties",
            "Q73": "Parliament",
        }
        rows = []
        for col, label in trust_cols.items():
            if col in wvs.columns:
                valid = wvs[col][wvs[col].isin([1, 2, 3, 4])]
                # 1=Great deal, 2=Quite a lot, 3=Not very much, 4=None at all
                pct_trust = round(100.0 * valid.isin([1, 2]).mean(), 2)
                rows.append({"institution": label, "question_code": col, "valid_n": int(len(valid)), "trust_pct": pct_trust})
        pd.DataFrame(rows).to_csv(PBI_DIR / "wvs_india_2023_trust.csv", index=False)
        print(f"Exported WVS Wave 7 India 2023 trust benchmark from {len(wvs):,} authentic rows.")


def load_into_postgres(tables: dict[str, pd.DataFrame] | None = None) -> bool:
    """Initialize schema and bulk-load all 5 normalized tables into PostgreSQL."""
    try:
        from src.db_postgres import get_engine, init_schema, test_connection
    except ImportError:
        from db_postgres import get_engine, init_schema, test_connection

    try:
        version = test_connection()
        print(f"Connected to PostgreSQL: {version}")
    except Exception as exc:
        print(f"\n[PostgreSQL skipped] Could not connect yet: {exc}")
        print("-> Install PostgreSQL, create database 'voter_sentiment_india', copy .env.example -> .env,")
        print("   then run: python src/clean_and_load.py --load-pg-only\n")
        return False

    if tables is None:
        tables = {
            name: pd.read_csv(PROC_DIR / f"{name}.csv")
            for name in ("regions", "parties", "questions", "respondents", "responses")
        }

    init_schema()
    engine = get_engine()
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            # Explicit insert respecting IDENTITY primary keys
            for tbl_name in ("regions", "parties", "questions", "respondents", "responses"):
                df = tables[tbl_name]
                cols = list(df.columns)
                col_list = ", ".join(cols)
                override = "OVERRIDING SYSTEM VALUE" if tbl_name != "respondents" else ""
                placeholders = ", ".join(["%s"] * len(cols))
                sql = f"INSERT INTO {tbl_name} ({col_list}) {override} VALUES ({placeholders})"

                # Convert pandas NA/NaN to None cleanly
                clean_rows = [
                    tuple(None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row)
                    for row in df.itertuples(index=False, name=None)
                ]
                from psycopg2.extras import execute_batch

                execute_batch(cur, sql, clean_rows, page_size=5000)
                print(f"  Loaded {len(clean_rows):,} rows into PostgreSQL table '{tbl_name}'.")
        raw_conn.commit()
    finally:
        raw_conn.close()

    print("PostgreSQL load completed successfully!")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean messy Pew India survey & load PostgreSQL.")
    parser.add_argument("--load-pg-only", action="store_true", help="Skip cleaning and only load CSVs into PostgreSQL.")
    args = parser.parse_args()

    if args.load_pg_only:
        load_into_postgres(None)
    else:
        tables = clean_and_normalize()
        load_into_postgres(tables)


if __name__ == "__main__":
    main()
