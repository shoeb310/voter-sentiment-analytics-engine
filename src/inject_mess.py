"""Inject controlled, reproducible India-specific messy artifacts into authentic Pew India 2020 data.

Never modifies data/raw_authentic/. Writes data/raw/pew_india_messy.csv and an audit log
to data/exports/mess_injection_log.json so the cleaning pipeline can prove 100% recovery.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_CSV = PROJECT_ROOT / "data" / "raw_authentic" / "pew_india_2020" / "pew_india_2020.csv"
OUT_DIR = PROJECT_ROOT / "data" / "raw"
LOG_PATH = PROJECT_ROOT / "data" / "exports" / "mess_injection_log.json"
OUT_CSV = OUT_DIR / "pew_india_messy.csv"

REGION_TEXT_MAP = {
    1: "Northeast",
    2: "North",
    3: "Central",
    4: "East",
    5: "West",
    6: "South",
}

URBAN_TEXT_MAP = {1: "Urban", 2: "Rural"}

PARTY_TEXT_MAP = {
    1: "BJP",
    2: "INC",
    24: "Other",
    25: "Undecided",
    98: "Don't know",
    99: "Refused",
}

MESSY_REGION_VARIANTS = {
    "North": ["north", "NORTH ", "N. India", "  North  "],
    "South": ["south", "SOUTH", "S. Zone ", "South India"],
    "East": ["east", "EAST ", "E-Region"],
    "West": ["west", "WEST ", "W. India"],
    "Central": ["central", "CENTRAL", "C. Zone "],
    "Northeast": ["northeast", "North-East", "NE India ", "N.E."],
}

MESSY_URBAN_VARIANTS = {
    "Urban": ["urban", "URBAN ", "Metro", " City"],
    "Rural": ["rural", "RURAL ", "Village", " rural "],
}

MESSY_PARTY_VARIANTS = {
    "BJP": ["B.J.P.", "bjp ", "Bharatiya Janata Party"],
    "INC": ["Congress", "inc ", "Indian National Congress"],
    "Other": ["Regional/Other", "other ", "OTHER"],
    "Undecided": ["undecided ", "No party", "None"],
}

KEEP_COLS = [
    "QRID",
    "weight",
    "QMLangRec",
    "REGION",
    "Urban",
    "QGEN",
    "QAGErec",
    "QEDU",
    "ISCED",
    "QINCINDrec",
    "QCASTE",
    "QPTYrec",
    "QPTY2a",
    "QPTY2b",
    "QPOVa",
    "QPOVb",
    "QPOVc",
    "Q10",
    "Q35",
    "Q81",
]


def main(seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading authentic Pew India 2020 from {SRC_CSV.name}...")
    df = pd.read_csv(SRC_CSV, usecols=KEEP_COLS, low_memory=False)
    original_rows = len(df)

    # Convert key categoricals to readable strings so we can showcase messy label cleaning
    df["zone_raw"] = df["REGION"].map(REGION_TEXT_MAP)
    df["urban_raw"] = df["Urban"].map(URBAN_TEXT_MAP)
    df["party_raw"] = df["QPTYrec"].map(PARTY_TEXT_MAP)

    # Add a synthetic interview date inside the real fieldwork window (2019-11-17 to 2020-03-23)
    start_ts = pd.Timestamp("2019-11-17")
    end_ts = pd.Timestamp("2020-03-23")
    n_days = (end_ts - start_ts).days + 1
    rand_days = rng.integers(0, n_days, size=len(df))
    dates = start_ts + pd.to_timedelta(rand_days, unit="D")
    df["interview_date_raw"] = dates.strftime("%Y-%m-%d")

    log: dict[str, int] = {"original_authentic_rows": original_rows}

    # 1. Inject mixed date formats (DD/MM/YYYY and Mon DD, YYYY) on 15% of rows
    date_idx = rng.choice(df.index, size=int(0.15 * len(df)), replace=False)
    half = len(date_idx) // 2
    df.loc[date_idx[:half], "interview_date_raw"] = dates[date_idx[:half]].strftime("%d/%m/%Y")
    df.loc[date_idx[half:], "interview_date_raw"] = dates[date_idx[half:]].strftime("%b %d, %Y")
    log["mixed_date_formats_injected"] = int(len(date_idx))

    # 2. Inject messy zone labels (6%)
    zone_idx = rng.choice(df.index, size=int(0.06 * len(df)), replace=False)
    for i in zone_idx:
        clean_val = df.at[i, "zone_raw"]
        if clean_val in MESSY_REGION_VARIANTS:
            df.at[i, "zone_raw"] = rng.choice(MESSY_REGION_VARIANTS[clean_val])
    log["messy_zone_labels_injected"] = int(len(zone_idx))

    # 3. Inject messy urban/rural labels (5%)
    urb_idx = rng.choice(df.index, size=int(0.05 * len(df)), replace=False)
    for i in urb_idx:
        clean_val = df.at[i, "urban_raw"]
        if clean_val in MESSY_URBAN_VARIANTS:
            df.at[i, "urban_raw"] = rng.choice(MESSY_URBAN_VARIANTS[clean_val])
    log["messy_urban_labels_injected"] = int(len(urb_idx))

    # 4. Inject messy party labels (5%)
    pty_idx = rng.choice(df.index, size=int(0.05 * len(df)), replace=False)
    for i in pty_idx:
        clean_val = df.at[i, "party_raw"]
        if clean_val in MESSY_PARTY_VARIANTS:
            df.at[i, "party_raw"] = rng.choice(MESSY_PARTY_VARIANTS[clean_val])
    log["messy_party_labels_injected"] = int(len(pty_idx))

    # 5. Inject nulls / sentinel strings on selected columns (~3% each)
    for col, token in [
        ("zone_raw", "N/A"),
        ("urban_raw", None),
        ("party_raw", "Prefer not to say"),
        ("QPOVa", 99),
        ("QPOVb", np.nan),
        ("Q10", 98),
    ]:
        null_idx = rng.choice(df.index, size=int(0.025 * len(df)), replace=False)
        df.loc[null_idx, col] = token
        log[f"nulls_or_refusals_{col}"] = int(len(null_idx))

    # 6. Inject numeric outliers in survey weight & QAGErec
    wt_out_idx = rng.choice(df.index, size=120, replace=False)
    df.loc[wt_out_idx[:60], "weight"] = -rng.uniform(0.5, 5.0, size=60).round(2)
    df.loc[wt_out_idx[60:], "weight"] = rng.uniform(50.0, 250.0, size=60).round(2)
    log["weight_outliers_injected"] = 120

    age_out_idx = rng.choice(df.index, size=90, replace=False)
    df.loc[age_out_idx[:45], "QAGErec"] = -5
    df.loc[age_out_idx[45:], "QAGErec"] = 152
    log["age_code_outliers_injected"] = 90

    # 7. Inject exact & near duplicate rows (~2%)
    n_dups = int(0.02 * len(df))
    dup_rows = df.sample(n=n_dups, random_state=seed).copy()
    # Make half of them near-duplicates with extra whitespace
    half_dup = n_dups // 2
    dup_rows.iloc[:half_dup, dup_rows.columns.get_loc("zone_raw")] = (
        dup_rows.iloc[:half_dup]["zone_raw"].astype(str) + "  "
    )
    log["duplicate_rows_injected"] = int(n_dups)

    df_messy = pd.concat([df, dup_rows], ignore_index=True)
    # Shuffle rows so duplicates aren't all at the bottom
    df_messy = df_messy.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    log["final_messy_rows"] = int(len(df_messy))

    df_messy.to_csv(OUT_CSV, index=False)
    LOG_PATH.write_text(json.dumps(log, indent=2), encoding="utf-8")

    print(f"Saved messy dataset: {OUT_CSV} ({len(df_messy):,} rows, {len(df_messy.columns)} cols)")
    print(f"Audit log saved to:  {LOG_PATH}")


if __name__ == "__main__":
    main()
