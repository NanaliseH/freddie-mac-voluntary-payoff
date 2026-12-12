"""Re-fit pooled five-year survival models with an exact 60-month cutoff.

In the saved cohort, DurationTime = month index + 1. Thus duration 60 is
exactly 60 observed monthly intervals from month index 0 through 59. The
earlier pooled-model draft extended to duration 61; this script replaces those
model estimates with boundary-corrected outputs and does not overwrite files.
"""
from pathlib import Path
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

BASE = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project\Sample Data\analysis_outputs")
INPUT = BASE / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
CORE_OUTPUT = BASE / "2015_2020_five_year_models_boundary_corrected.csv"
PERIOD_OUTPUT = BASE / "2015_2020_period_models_boundary_corrected.csv"
PH_OUTPUT = BASE / "2015_2020_ph_diagnostic_boundary_corrected.csv"
HORIZON = 60.0
EPSILON = 0.01
FORMULA = (
    "LTV10 + CreditScore50 + Q('Original Interest Rate') + Term60 + "
    "C(Q('HARP Indicator')) + C(Q('Occupancy Status')) + C(Q('Loan Purpose'))"
)
FEATURES = ["LTV10", "CreditScore50", "Original Interest Rate", "Term60",
            "HARP_Y", "Occupancy_P", "Occupancy_S", "Purpose_N", "Purpose_P"]


def read_and_prepare():
    d = pd.read_csv(INPUT, low_memory=False)
    for col in ["EntryTime", "DurationTime", "EventType", "Original Interest Rate",
                "LTV10", "CreditScore50", "Term60", "DTI10"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    # Include loans observed at any point before the five-year endpoint.
    d = d.loc[d["EntryTime"].le(HORIZON)].copy()
    d["EntryTime"] = d["EntryTime"].astype(float)
    d["ModelDuration"] = d["DurationTime"].clip(upper=HORIZON).astype(float)
    d["ModelEvent"] = (d["EventType"].eq(1) & d["DurationTime"].le(HORIZON)).astype(int)
    same = d["EntryTime"].ge(d["ModelDuration"])
    d.loc[same, "EntryTime"] = d.loc[same, "ModelDuration"] - EPSILON
    d["HARP Indicator"] = d["HARP Indicator"].astype(str).str.strip().replace({"": "N", "9": "N"})
    d["Occupancy Status"] = d["Occupancy Status"].astype(str).str.strip()
    d["Loan Purpose"] = d["Loan Purpose"].astype(str).str.strip()
    d["HARP_Y"] = d["HARP Indicator"].eq("Y").astype(int)
    d["Occupancy_P"] = d["Occupancy Status"].eq("P").astype(int)
    d["Occupancy_S"] = d["Occupancy Status"].eq("S").astype(int)
    d["Purpose_N"] = d["Loan Purpose"].eq("N").astype(int)
    d["Purpose_P"] = d["Loan Purpose"].eq("P").astype(int)
    return d


def model_rows(model, data, model_name, window):
    s = model.summary.reset_index().rename(columns={"covariate": "Predictor"})
    s.insert(0, "Model", model_name)
    s.insert(1, "FollowUpPeriod", window)
    s["N"] = len(data)
    s["VoluntaryEvents"] = int(data["ModelEvent"].sum()) if "ModelEvent" in data else int(data["PeriodEvent"].sum())
    return s


def fit_core_models(d):
    out = []
    base_required = ["LTV10", "CreditScore50", "Original Interest Rate", "Term60",
                     "HARP Indicator", "Occupancy Status", "Loan Purpose",
                     "EntryTime", "ModelDuration"]
    core_data = d.dropna(subset=base_required).copy()
    core = CoxPHFitter()
    core.fit(core_data, duration_col="ModelDuration", event_col="ModelEvent",
             entry_col="EntryTime", strata=["OriginationVintage"], formula=FORMULA)
    out.append(model_rows(core, core_data, "Core model, all vintages", "0-60 months"))

    nonharp = d.loc[d["HARP Indicator"].eq("N")].copy()
    nonharp_core = nonharp.dropna(subset=base_required).copy()
    model = CoxPHFitter()
    model.fit(nonharp_core, duration_col="ModelDuration", event_col="ModelEvent",
              entry_col="EntryTime", strata=["OriginationVintage"], formula=FORMULA)
    out.append(model_rows(model, nonharp_core, "Core model, non-HARP DTI subset", "0-60 months"))

    dti_data = nonharp.dropna(subset=base_required + ["DTI10"]).copy()
    dti = CoxPHFitter()
    dti.fit(dti_data, duration_col="ModelDuration", event_col="ModelEvent",
            entry_col="EntryTime", strata=["OriginationVintage"],
            formula=FORMULA + " + DTI10")
    out.append(model_rows(dti, dti_data, "DTI sensitivity, non-HARP only", "0-60 months"))
    return pd.concat(out, ignore_index=True), core, core_data


def fit_period_models(d):
    rows = []
    periods = [(0, 12, "Months 1-12"), (12, 24, "Months 13-24"),
               (24, 36, "Months 25-36"), (36, 60, "Months 37-60")]
    for lower, upper, label in periods:
        part = d.loc[d["DurationTime"].gt(lower) & d["EntryTime"].le(upper)].copy()
        part = part.dropna(subset=FEATURES)
        part["PeriodEntry"] = part["EntryTime"].clip(lower=lower).astype(float)
        part["PeriodDuration"] = part["DurationTime"].clip(upper=upper).astype(float)
        part["PeriodEvent"] = (
            part["EventType"].eq(1) & part["DurationTime"].gt(lower)
            & part["DurationTime"].le(upper)
        ).astype(int)
        ties = part["PeriodEntry"].ge(part["PeriodDuration"])
        tie_count = int(ties.sum())
        part.loc[ties, "PeriodEntry"] = part.loc[ties, "PeriodDuration"] - EPSILON
        fit = part[FEATURES + ["OriginationVintage", "PeriodDuration", "PeriodEvent", "PeriodEntry"]].copy()
        model = CoxPHFitter()
        model.fit(fit, duration_col="PeriodDuration", event_col="PeriodEvent",
                  entry_col="PeriodEntry", strata=["OriginationVintage"])
        summary = model.summary.reset_index().rename(columns={"covariate": "Predictor"})
        for _, coef in summary.iterrows():
            rows.append({
                "FollowUpPeriod": label, "Predictor": coef["Predictor"],
                "HazardRatio": coef["exp(coef)"], "CI95Lower": coef["exp(coef) lower 95%"],
                "CI95Upper": coef["exp(coef) upper 95%"], "PValue": coef["p"],
                "N": len(fit), "VoluntaryEvents": int(part["PeriodEvent"].sum()),
                "SameMonthEntryExitAdjusted": tie_count,
            })
        print(f"Finished {label}: n={len(fit):,}, events={int(part['PeriodEvent'].sum()):,}", flush=True)
    return pd.DataFrame(rows)


def fit_ph_diagnostic(d, core_data):
    # Schoenfeld residuals are unavailable with delayed entry in lifelines.
    # Use the loans observed by the first scheduled month for this diagnostic.
    diag = core_data.loc[core_data["EntryTime"].le(1.0)].copy()
    model = CoxPHFitter()
    model.fit(diag, duration_col="ModelDuration", event_col="ModelEvent",
              strata=["OriginationVintage"], formula=FORMULA)
    ph = proportional_hazard_test(model, diag, time_transform="rank").summary.reset_index()
    ph = ph.rename(columns={"index": "Predictor"})
    ph.insert(0, "DiagnosticSubset", "Entry by first scheduled month; 60 monthly intervals")
    ph["N"] = len(diag)
    ph["VoluntaryEvents"] = int(diag["ModelEvent"].sum())
    return ph


def main():
    for path in [CORE_OUTPUT, PERIOD_OUTPUT, PH_OUTPUT]:
        if path.exists():
            raise FileExistsError(f"Will not overwrite existing output: {path}")
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)
    d = read_and_prepare()
    core, _, core_data = fit_core_models(d)
    core.to_csv(CORE_OUTPUT, index=False)
    periods = fit_period_models(d)
    periods.to_csv(PERIOD_OUTPUT, index=False)
    ph = fit_ph_diagnostic(d, core_data)
    ph.to_csv(PH_OUTPUT, index=False)
    print("\nCore-model LTV rows:")
    print(core.loc[core["Predictor"].eq("LTV10"), ["Model", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p", "N", "VoluntaryEvents"]].to_string(index=False))
    print("\nPeriod-model LTV rows:")
    print(periods.loc[periods["Predictor"].eq("LTV10")].to_string(index=False))
    print("\nSaved corrected outputs:")
    for path in [CORE_OUTPUT, PERIOD_OUTPUT, PH_OUTPUT]:
        print(path)


if __name__ == "__main__":
    main()
