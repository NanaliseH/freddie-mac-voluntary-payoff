"""Compare five-year and full-follow-up voluntary-payoff models using LTV.

This script reads the corrected 2015 survival cohort created by
03_payoff_timing_analysis.py. It runs two cause-specific Cox models using
Original LTV as the only predictor: one through 60 months and one through all
available follow-up. It does not edit source data or earlier analysis files.

The hazard ratio is reported per 10 percentage-point increase in LTV. Other
termination codes are treated as competing events (censored in this
cause-specific model). Delayed entry is retained. Same-month entry/exit records
are shifted 0.01 month earlier at entry only for CoxPHFitter's strict entry
requirement; the original month columns remain unchanged in the source cohort.
"""

from pathlib import Path

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test


DATA_FOLDER = Path(
    r"D:\Users\nanah\Desktop\Senior Seminar Project\Sample Data\analysis_outputs"
)
INPUT_FILE = DATA_FOLDER / "2015_survival_timing_cohort_schema_corrected.csv"
SUMMARY_FILE = DATA_FOLDER / "2015_ltv_cox_comparison_schema_corrected.csv"
PH_FILE = DATA_FOLDER / "2015_ltv_cox_ph_checks_schema_corrected.csv"
HORIZONS = [("5-year", 60), ("full follow-up", None)]
SAME_MONTH_EPSILON = 0.01


def prepare_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}. Run 03_payoff_timing_analysis.py first."
        )

    data = pd.read_csv(INPUT_FILE)
    data["Original LTV"] = pd.to_numeric(data["Original LTV"], errors="coerce")
    # Freddie Mac uses 999 for unavailable LTV. HARP loans can have legitimate
    # LTV values above 105%, so retain those values rather than treating them
    # as errors. See the official user guide for the origination-year ranges.
    data.loc[data["Original LTV"].eq(999), "Original LTV"] = pd.NA
    data["LTV_per_10_percentage_points"] = data["Original LTV"] / 10
    data["VoluntaryEvent"] = data["EventType"].eq(1).astype(int)
    data["EntryTime"] = pd.to_numeric(data["EntryTime"], errors="coerce")
    data["DurationTime"] = pd.to_numeric(data["DurationTime"], errors="coerce")
    data = data.dropna(subset=["LTV_per_10_percentage_points", "EntryTime", "DurationTime"])
    return data


def fit_horizon(data, horizon_name, horizon_months):
    model_data = data.copy()
    if horizon_months is None:
        model_data["ModelDuration"] = model_data["DurationTime"]
        model_data["ModelEvent"] = model_data["VoluntaryEvent"]
    else:
        # One-based model time 60 represents scheduled-payment months 0 through 59.
        model_data["ModelDuration"] = model_data["DurationTime"].clip(upper=horizon_months)
        model_data["ModelEvent"] = (
            model_data["VoluntaryEvent"].eq(1)
            & model_data["DurationTime"].le(horizon_months)
        ).astype(int)
        # Loans first observed after the chosen window do not contribute to it.
        model_data = model_data.loc[model_data["EntryTime"].le(horizon_months)].copy()

    model_data["ModelEntry"] = model_data["EntryTime"].astype(float)
    model_data["ModelDuration"] = model_data["ModelDuration"].astype(float)
    tied = model_data["ModelEntry"].ge(model_data["ModelDuration"])
    tied_count = int(tied.sum())
    model_data.loc[tied, "ModelEntry"] = (
        model_data.loc[tied, "ModelDuration"] - SAME_MONTH_EPSILON
    )

    fit_data = model_data[[
        "LTV_per_10_percentage_points", "ModelDuration", "ModelEvent", "ModelEntry"
    ]].copy()
    fitter = CoxPHFitter()
    fitter.fit(
        fit_data,
        duration_col="ModelDuration",
        event_col="ModelEvent",
        entry_col="ModelEntry",
    )

    row = fitter.summary.loc["LTV_per_10_percentage_points"]
    summary = {
        "FollowUpWindow": horizon_name,
        "LoansInModel": len(model_data),
        "VoluntaryPayoffEvents": int(model_data["ModelEvent"].sum()),
        "CompetingTerminationsWithinWindow": int(
            (model_data["EventType"].eq(2)
             & model_data["DurationTime"].le(horizon_months)).sum()
        ) if horizon_months is not None else int(model_data["EventType"].eq(2).sum()),
        "SameMonthEntryExitAdjustedForCox": tied_count,
        "HazardRatioPer10PointLTVIncrease": float(row["exp(coef)"]),
        "CI95Lower": float(row["exp(coef) lower 95%"]),
        "CI95Upper": float(row["exp(coef) upper 95%"]),
        "PValue": float(row["p"]),
    }

    # lifelines does not implement Schoenfeld residuals for left-truncated
    # (delayed-entry) fits. Check the proportional-hazards assumption on a
    # clearly labeled sensitivity subset whose records start at model time 1.
    diagnostic_data = model_data.loc[model_data["EntryTime"].eq(1), [
        "LTV_per_10_percentage_points", "ModelDuration", "ModelEvent"
    ]].copy()
    diagnostic_fitter = CoxPHFitter()
    diagnostic_fitter.fit(
        diagnostic_data,
        duration_col="ModelDuration",
        event_col="ModelEvent",
    )
    ph_result = proportional_hazard_test(
        diagnostic_fitter, diagnostic_data, time_transform="rank"
    )
    ph_p = float(ph_result.summary.loc["LTV_per_10_percentage_points", "p"])
    ph_row = {
        "FollowUpWindow": horizon_name,
        "DiagnosticSubsetLoans": len(diagnostic_data),
        "Test": "Schoenfeld residual proportional-hazards test (rank time)",
        "PValue": ph_p,
        "InterpretationHint": (
            "Diagnostic uses loans first observed at month 0 only because "
            "lifelines does not calculate Cox residuals with delayed entry. "
            "A small p-value suggests the LTV effect may change over time."
        ),
    }
    return summary, ph_row


def main():
    existing = [path for path in (SUMMARY_FILE, PH_FILE) if path.exists()]
    if existing:
        raise FileExistsError(
            "Output already exists; this script will not overwrite it: "
            + ", ".join(str(path) for path in existing)
        )

    data = prepare_data()
    results = []
    ph_results = []
    for name, months in HORIZONS:
        result, ph_result = fit_horizon(data, name, months)
        results.append(result)
        ph_results.append(ph_result)

    result_table = pd.DataFrame(results)
    ph_table = pd.DataFrame(ph_results)
    result_table.to_csv(SUMMARY_FILE, index=False)
    ph_table.to_csv(PH_FILE, index=False)

    print("Input loans with usable Original LTV:", f"{len(data):,}")
    print("Original LTV missing or marked unavailable:", f"{50_000 - len(data):,}")
    print("\nCause-specific Cox model results (hazard ratio per 10 LTV percentage points):")
    print(result_table[[
        "FollowUpWindow", "LoansInModel", "VoluntaryPayoffEvents",
        "HazardRatioPer10PointLTVIncrease", "CI95Lower", "CI95Upper", "PValue",
    ]].to_string(index=False, float_format=lambda value: f"{value:.4g}"))
    print("\nProportional-hazards check p-values:")
    print(ph_table[["FollowUpWindow", "PValue"]].to_string(index=False))
    print("\nSaved model comparison:", SUMMARY_FILE)
    print("Saved proportional-hazards checks:", PH_FILE)
    print("Earlier scripts, source data, and analysis outputs were not changed.")


if __name__ == "__main__":
    main()
