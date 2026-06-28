"""Generate stakeholder-ready Excel workbook: reports/india_voter_sentiment_report.xlsx

Includes:
  - Executive_Summary  (KPI cards, dynamic XLOOKUP zone table, embedded bar chart)
  - Zone_Lookup        (Clean zone-level summary referenced by XLOOKUP)
  - Statistical_Tests  (Chi-square & z-tests with conditional formatting for p < 0.05)
  - Model_Comparison   (Logistic Regression vs XGBoost metrics + top 20 feature importances)
  - Clean_Sample_Data  (5,000-row Excel Table ready for one-click Pivot Tables)
  - TCPD_Election_Ctx  (Authentic Lok Sabha yearly turnout & winning margin trends)
  - HowTo_Pivot_Tables (3-step stakeholder guide)
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.worksheet.table import Table, TableStyleInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
EXPORT_DIR = PROJECT_ROOT / "data" / "exports"
PBI_DIR = EXPORT_DIR / "powerbi"
OUT_XLSX = PROJECT_ROOT / "reports" / "india_voter_sentiment_report.xlsx"

HEADER_FILL = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
TITLE_FONT = Font(color="1B365D", bold=True, size=15)
KPI_FILL = PatternFill(start_color="EBF2FA", end_color="EBF2FA", fill_type="solid")
SIG_GREEN = PatternFill(start_color="D4EDDA", end_color="D4EDDA", fill_type="solid")
SIG_GRAY = PatternFill(start_color="E2E3E5", end_color="E2E3E5", fill_type="solid")


def _style_header(ws, row_idx: int, max_col: int) -> None:
    for c in range(1, max_col + 1):
        cell = ws.cell(row=row_idx, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _auto_fit(ws, min_width: int = 12, max_width: int = 38) -> None:
    for col_idx, col in enumerate(ws.columns, start=1):
        max_len = 0
        col_letter = get_column_letter(col_idx)
        for cell in col:
            val = "" if cell.value is None else str(cell.value)
            if val.startswith("="):
                continue
            max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = max(min_width, min(max_width, max_len + 3))


def main() -> None:
    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    zone_df = pd.read_csv(EXPORT_DIR / "zone_summary.csv")
    stats_df = pd.read_csv(EXPORT_DIR / "statistical_tests.csv")
    imp_df = pd.read_csv(EXPORT_DIR / "feature_importance.csv")
    metrics = json.loads((EXPORT_DIR / "model_metrics.json").read_text(encoding="utf-8"))
    dq = json.loads((EXPORT_DIR / "data_quality_report.json").read_text(encoding="utf-8"))

    # Prepare 5,000-row Excel-friendly respondent sample
    resp = pd.read_csv(PROC_DIR / "respondents.csv")
    reg = pd.read_csv(PROC_DIR / "regions.csv")
    pty = pd.read_csv(PROC_DIR / "parties.csv")
    sample = (
        resp.merge(reg[["region_id", "zone", "urban_rural_type"]], on="region_id", how="left")
        .merge(pty[["party_id", "party_code", "alliance"]], on="party_id", how="left")
        [
            [
                "respondent_id",
                "survey_wave_date",
                "zone",
                "urban_rural_type",
                "age_group",
                "gender",
                "income_bracket",
                "education_level",
                "caste_category",
                "language",
                "party_code",
                "alliance",
                "is_swing_voter",
            ]
        ]
        .sample(n=min(5000, len(resp)), random_state=42)
    )

    wb = Workbook()

    # --- Sheet 1: Executive_Summary ---
    ws = wb.active
    ws.title = "Executive_Summary"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "India Public Opinion & Voter Sentiment — Executive Summary"
    ws["A1"].font = TITLE_FONT
    ws.merge_cells("A1:G1")
    ws["A2"] = "Source: Pew India 2019-2020 (n=29,999 authentic rows) | Companion: TCPD Lok Sabha & WVS India 2023"
    ws["A2"].font = Font(italic=True, color="555555")
    ws.merge_cells("A2:G2")

    # KPI Cards row 4-5
    kpis = [
        ("Cleaned Respondents", f"{dq['rows_after']:,}"),
        ("Duplicates Removed", f"{dq['duplicates_removed']:,}"),
        ("Swing Voter Share", f"{metrics['positive_rate_pct']:.1f}%"),
        ("Best Model (ROC-AUC)", f"{max(m['test_roc_auc'] for m in metrics['models']):.3f}"),
        ("Normalized Responses", f"{dq['responses_rows']:,}"),
    ]
    for i, (label, val) in enumerate(kpis):
        col = i + 1
        c_lbl = ws.cell(row=4, column=col, value=label)
        c_val = ws.cell(row=5, column=col, value=val)
        c_lbl.fill = KPI_FILL
        c_val.fill = KPI_FILL
        c_lbl.font = Font(bold=True, size=10, color="1B365D")
        c_val.font = Font(bold=True, size=14, color="000000")
        c_lbl.alignment = Alignment(horizontal="center")
        c_val.alignment = Alignment(horizontal="center")

    # Dynamic XLOOKUP Zone Lookup Table (starts row 8)
    ws["A7"] = "Zone Summary (Powered by XLOOKUP formulas referencing 'Zone_Lookup')"
    ws["A7"].font = Font(bold=True, size=11, color="1B365D")
    headers = [
        "Zone",
        "Respondents",
        "Swing Voter %",
        "BJP Pref %",
        "INC Pref %",
        "Food Hardship %",
        "Health Hardship %",
    ]
    for j, h in enumerate(headers, start=1):
        ws.cell(row=8, column=j, value=h)
    _style_header(ws, 8, len(headers))

    lookup_end = len(zone_df) + 1
    for i, zname in enumerate(zone_df["zone"].tolist(), start=9):
        ws.cell(row=i, column=1, value=zname)
        ws.cell(row=i, column=2, value=f"=XLOOKUP(A{i},Zone_Lookup!$A$2:$A${lookup_end},Zone_Lookup!$B$2:$B${lookup_end})")
        ws.cell(row=i, column=3, value=f"=XLOOKUP(A{i},Zone_Lookup!$A$2:$A${lookup_end},Zone_Lookup!$D$2:$D${lookup_end})")
        ws.cell(row=i, column=4, value=f"=XLOOKUP(A{i},Zone_Lookup!$A$2:$A${lookup_end},Zone_Lookup!$E$2:$E${lookup_end})")
        ws.cell(row=i, column=5, value=f"=XLOOKUP(A{i},Zone_Lookup!$A$2:$A${lookup_end},Zone_Lookup!$F$2:$F${lookup_end})")
        ws.cell(row=i, column=6, value=f"=XLOOKUP(A{i},Zone_Lookup!$A$2:$A${lookup_end},Zone_Lookup!$H$2:$H${lookup_end})")
        ws.cell(row=i, column=7, value=f"=XLOOKUP(A{i},Zone_Lookup!$A$2:$A${lookup_end},Zone_Lookup!$I$2:$I${lookup_end})")

    # Embedded Bar Chart: Swing Voter % by Zone
    chart = BarChart()
    chart.type = "col"
    chart.title = "Swing Voter Share (%) by Indian Zone"
    chart.y_axis.title = "Swing %"
    chart.style = 10
    data_ref = Reference(ws, min_col=3, min_row=8, max_row=8 + len(zone_df))
    cats_ref = Reference(ws, min_col=1, min_row=9, max_row=8 + len(zone_df))
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    chart.legend = None
    chart.width = 18
    chart.height = 10
    ws.add_chart(chart, "A17")
    _auto_fit(ws)

    # --- Sheet 2: Zone_Lookup ---
    ws_z = wb.create_sheet("Zone_Lookup")
    for r in dataframe_to_rows(zone_df, index=False, header=True):
        ws_z.append(r)
    _style_header(ws_z, 1, zone_df.shape[1])
    _auto_fit(ws_z)

    # --- Sheet 3: Statistical_Tests ---
    ws_s = wb.create_sheet("Statistical_Tests")
    for r in dataframe_to_rows(stats_df, index=False, header=True):
        ws_s.append(r)
    _style_header(ws_s, 1, stats_df.shape[1])
    sig_col = "I"
    ws_s.conditional_formatting.add(
        f"{sig_col}2:{sig_col}{len(stats_df)+1}",
        CellIsRule(operator="equal", formula=['"Yes"'], fill=SIG_GREEN),
    )
    ws_s.conditional_formatting.add(
        f"{sig_col}2:{sig_col}{len(stats_df)+1}",
        CellIsRule(operator="equal", formula=['"No"'], fill=SIG_GRAY),
    )
    _auto_fit(ws_s)

    # --- Sheet 4: Model_Comparison ---
    ws_m = wb.create_sheet("Model_Comparison")
    m_df = pd.DataFrame(
        [
            {k: v for k, v in m.items() if k != "confusion_matrix"}
            for m in metrics["models"]
        ]
    )
    for r in dataframe_to_rows(m_df, index=False, header=True):
        ws_m.append(r)
    _style_header(ws_m, 1, m_df.shape[1])
    ws_m.append([])
    ws_m.append(["Top 20 Feature Importances (XGBoost & Logistic Regression Odds Ratios)"])
    ws_m.cell(row=ws_m.max_row, column=1).font = Font(bold=True, color="1B365D")
    start_imp = ws_m.max_row + 1
    for r in dataframe_to_rows(imp_df.head(20), index=False, header=True):
        ws_m.append(r)
    _style_header(ws_m, start_imp, 4)
    _auto_fit(ws_m)

    # --- Sheet 5: Clean_Sample_Data (Excel Table for Pivot Tables) ---
    ws_d = wb.create_sheet("Clean_Sample_Data")
    for r in dataframe_to_rows(sample, index=False, header=True):
        ws_d.append(r)
    _style_header(ws_d, 1, sample.shape[1])
    tbl_ref = f"A1:M{len(sample)+1}"
    tbl = Table(displayName="VoterSampleTable", ref=tbl_ref)
    tbl.tableStyleInfo = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
    ws_d.add_table(tbl)
    _auto_fit(ws_d, min_width=11, max_width=24)

    # --- Sheet 6: TCPD_Election_Ctx ---
    tcpd_path = PBI_DIR / "tcpd_yearly_trends.csv"
    if tcpd_path.exists():
        tcpd_df = pd.read_csv(tcpd_path)
        ws_t = wb.create_sheet("TCPD_Election_Ctx")
        for r in dataframe_to_rows(tcpd_df, index=False, header=True):
            ws_t.append(r)
        _style_header(ws_t, 1, tcpd_df.shape[1])
        _auto_fit(ws_t)

    # --- Sheet 7: HowTo_Pivot_Tables ---
    ws_h = wb.create_sheet("HowTo_Pivot_Tables")
    instructions = [
        ["How to Add Interactive Pivot Tables in Excel / Excel for Web"],
        [""],
        ["1. Open the 'Clean_Sample_Data' tab and click any cell inside the formatted table (VoterSampleTable)."],
        ["2. Go to Insert -> PivotTable -> New Worksheet."],
        ["3. Drag 'zone' to Rows, 'urban_rural_type' to Columns, and 'is_swing_voter' (set to Average) to Values."],
        ["4. Add Slicers for 'age_group', 'income_bracket', and 'caste_category' for instant stakeholder filtering."],
        [""],
        ["Note on XLOOKUP: Requires Excel 2021+, Microsoft 365, Excel for the Web (free), or LibreOffice Calc 24.8+."],
    ]
    for row in instructions:
        ws_h.append(row)
    ws_h["A1"].font = TITLE_FONT
    ws_h.column_dimensions["A"].width = 95

    wb.save(OUT_XLSX)
    print(f"Saved Excel stakeholder report -> {OUT_XLSX}")


if __name__ == "__main__":
    main()
