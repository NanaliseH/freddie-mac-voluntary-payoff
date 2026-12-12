"""Fit five-year adjusted Cox models separately by mortgage-age period."""
from pathlib import Path
import pandas as pd
from lifelines import CoxPHFitter

BASE = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project\Sample Data\analysis_outputs")
INPUT = BASE / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
OUTPUT = BASE / "2015_2020_period_models_boundary_corrected.csv"
FEATURES = ["LTV10", "CreditScore50", "Original Interest Rate", "Term60",
            "HARP_Y", "Occupancy_P", "Occupancy_S", "Purpose_N", "Purpose_P"]
EPSILON = 0.01

def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Will not overwrite: {OUTPUT}")
    d = pd.read_csv(INPUT, low_memory=False)
    d["EntryTime"] = pd.to_numeric(d["EntryTime"], errors="coerce").astype(float)
    d["DurationTime"] = pd.to_numeric(d["DurationTime"], errors="coerce").astype(float)
    d = d.loc[d["EntryTime"].le(60)].copy()
    d["HARP_Y"] = d["HARP Indicator"].eq("Y").astype(int)
    d["Occupancy_P"] = d["Occupancy Status"].eq("P").astype(int)
    d["Occupancy_S"] = d["Occupancy Status"].eq("S").astype(int)
    d["Purpose_N"] = d["Loan Purpose"].eq("N").astype(int)
    d["Purpose_P"] = d["Loan Purpose"].eq("P").astype(int)
    rows = []
    periods = [(0, 12, "Months 1-12"), (12, 24, "Months 13-24"),
               (24, 36, "Months 25-36"), (36, 60, "Months 37-60")]
    for lower, upper, label in periods:
        part = d.loc[d["DurationTime"].gt(lower) & d["EntryTime"].le(upper)].copy()
        part = part.dropna(subset=FEATURES)
        part["ModelEntry"] = part["EntryTime"].clip(lower=lower).astype(float)
        part["PeriodDuration"] = part["DurationTime"].clip(upper=upper).astype(float)
        part["PeriodEvent"] = (part["EventType"].eq(1) & part["DurationTime"].gt(lower)
                                & part["DurationTime"].le(upper)).astype(int)
        tied = part["ModelEntry"].ge(part["PeriodDuration"])
        tie_count = int(tied.sum())
        part.loc[tied, "ModelEntry"] = part.loc[tied, "PeriodDuration"] - EPSILON
        fit = part[FEATURES + ["OriginationVintage", "PeriodDuration", "PeriodEvent", "ModelEntry"]]
        model = CoxPHFitter()
        model.fit(fit, duration_col="PeriodDuration", event_col="PeriodEvent",
                  entry_col="ModelEntry", strata=["OriginationVintage"])
        summary = model.summary.reset_index().rename(columns={"covariate": "Predictor"})
        for _, c in summary.iterrows():
            rows.append({"FollowUpPeriod": label, "Predictor": c["Predictor"],
                         "HazardRatio": c["exp(coef)"],
                         "CI95Lower": c["exp(coef) lower 95%"],
                         "CI95Upper": c["exp(coef) upper 95%"], "PValue": c["p"],
                         "N": len(fit), "VoluntaryEvents": int(part["PeriodEvent"].sum()),
                         "SameMonthEntryExitAdjusted": tie_count})
        print(f"Finished {label}: n={len(fit):,}, events={int(part['PeriodEvent'].sum()):,}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT, index=False)
    print("\nLTV adjusted estimates:")
    print(out.loc[out["Predictor"].eq("LTV10")].to_string(index=False))
    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
