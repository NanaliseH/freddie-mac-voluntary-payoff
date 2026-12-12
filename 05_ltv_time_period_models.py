"""Check whether the LTV/payoff association changes across mortgage age.

This script fits separate cause-specific Cox models over follow-up intervals.
It keeps delayed entry and the same event definitions as scripts 03 and 04.
Each estimate is an association within the named period among loans still
under observation and at risk during that period.
"""

from pathlib import Path

import pandas as pd
from lifelines import CoxPHFitter


DATA_FOLDER = Path(
    r"D:\Users\nanah\Desktop\Senior Seminar Project\Sample Data\analysis_outputs"
)
INPUT_FILE = DATA_FOLDER / "2015_survival_timing_cohort_schema_corrected.csv"
OUTPUT_FILE = DATA_FOLDER / "2015_ltv_time_period_hazard_ratios.csv"
SAME_MONTH_EPSILON = 0.01


def main():
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Output already exists; this script will not overwrite it: {OUTPUT_FILE}"
        )
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Could not find: {INPUT_FILE}")

    data = pd.read_csv(INPUT_FILE)
    data["Original LTV"] = pd.to_numeric(data["Original LTV"], errors="coerce")
    data.loc[data["Original LTV"].eq(999), "Original LTV"] = pd.NA
    data["LTV_per_10_percentage_points"] = data["Original LTV"] / 10
    data["EntryTime"] = pd.to_numeric(data["EntryTime"], errors="coerce")
    data["DurationTime"] = pd.to_numeric(data["DurationTime"], errors="coerce")
    data["VoluntaryEvent"] = data["EventType"].eq(1).astype(int)
    data = data.dropna(subset=[
        "LTV_per_10_percentage_points", "EntryTime", "DurationTime"
    ])

    max_time = int(data["DurationTime"].max())
    bins = [
        (0, 12, "0-12 months"),
        (12, 24, "12-24 months"),
        (24, 36, "24-36 months"),
        (36, 60, "36-60 months"),
        (60, 84, "60-84 months"),
        (84, 108, "84-108 months"),
        (108, 132, "108-132 months"),
        (132, max_time + 1, "132+ months"),
    ]

    results = []
    for lower, upper, label in bins:
        if lower >= max_time:
            continue
        at_risk = data.loc[
            data["DurationTime"].gt(lower)
            & data["EntryTime"].lt(upper)
        ].copy()
        if at_risk.empty:
            continue

        at_risk["ModelEntry"] = at_risk["EntryTime"].clip(lower=lower).astype(float)
        at_risk["ModelDuration"] = at_risk["DurationTime"].clip(upper=upper).astype(float)
        at_risk["ModelEvent"] = (
            at_risk["VoluntaryEvent"].eq(1)
            & at_risk["DurationTime"].le(upper)
            & at_risk["DurationTime"].gt(lower)
        ).astype(int)

        ties = at_risk["ModelEntry"].ge(at_risk["ModelDuration"])
        tie_count = int(ties.sum())
        at_risk.loc[ties, "ModelEntry"] = (
            at_risk.loc[ties, "ModelDuration"] - SAME_MONTH_EPSILON
        )

        fit_data = at_risk[[
            "LTV_per_10_percentage_points", "ModelDuration", "ModelEvent", "ModelEntry"
        ]]
        model = CoxPHFitter()
        model.fit(
            fit_data,
            duration_col="ModelDuration",
            event_col="ModelEvent",
            entry_col="ModelEntry",
        )
        coefficient = model.summary.loc["LTV_per_10_percentage_points"]
        results.append({
            "FollowUpPeriod": label,
            "LoansAtRiskOrEnteringInPeriod": len(at_risk),
            "VoluntaryPayoffEventsInPeriod": int(at_risk["ModelEvent"].sum()),
            "SameMonthEntryExitAdjustedForCox": tie_count,
            "HazardRatioPer10PointLTVIncrease": float(coefficient["exp(coef)"]),
            "CI95Lower": float(coefficient["exp(coef) lower 95%"]),
            "CI95Upper": float(coefficient["exp(coef) upper 95%"]),
            "PValue": float(coefficient["p"]),
        })

    output = pd.DataFrame(results)
    output.to_csv(OUTPUT_FILE, index=False)
    print("Period-specific cause-specific Cox results:")
    print(output.to_string(index=False, float_format=lambda value: f"{value:.4g}"))
    print("\nSaved period results:", OUTPUT_FILE)
    print(
        "Interpretation: compare estimates across periods; these are within-period "
        "associations and are not adjusted for other origination characteristics."
    )


if __name__ == "__main__":
    main()
