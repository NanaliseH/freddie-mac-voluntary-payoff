"""Year-stratified payoff curves for the pooled 2015-2020 cohort.

Reads the saved pooled cohort from script 06 and writes new, separate outputs.
Each vintage gets its own discrete Aalen-Johansen curve; the sample-level curve
is the equal-weight average of the six vintage-specific curves.
"""

from pathlib import Path

import pandas as pd
BASE = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project\Sample Data\analysis_outputs")
INPUT = BASE / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
CURVES = BASE / "2015_2020_vintage_specific_payoff_curves_final.csv"
CHECKPOINTS = BASE / "2015_2020_five_year_cif_checkpoints_final.csv"


def cumulative_incidence(frame):
    max_month = int(frame["ExitMonth"].max())
    survival, cif = 1.0, 0.0
    result = []
    for month in range(max_month + 1):
        risk = frame["EntryMonth"].le(month) & frame["ExitMonth"].ge(month)
        n = int(risk.sum())
        event = int((frame["ExitMonth"].eq(month) & frame["EventType"].eq(1)).sum())
        other = int((frame["ExitMonth"].eq(month) & frame["EventType"].eq(2)).sum())
        if n:
            cif += survival * event / n
            survival *= 1 - (event + other) / n
        result.append({"MonthsAfterFirstScheduledPayment": month + 1,
                       "VintageCIF": cif, "AtRiskAtStartOfMonth": n,
                       "VoluntaryPayoffsThisMonth": event,
                       "OtherTerminationsThisMonth": other})
    return pd.DataFrame(result)


def main():
    outputs = [CURVES, CHECKPOINTS]
    exist = [p for p in outputs if p.exists()]
    if exist:
        raise FileExistsError("Will not overwrite: " + ", ".join(map(str, exist)))
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)
    data = pd.read_csv(INPUT, low_memory=False)
    curves = []
    checkpoints = []
    for vintage, subset in data.groupby("OriginationVintage", sort=True):
        curve = cumulative_incidence(subset)
        curve.insert(0, "OriginationVintage", vintage)
        curves.append(curve)
        selected = curve.loc[curve["MonthsAfterFirstScheduledPayment"].isin([12, 24, 36, 48, 60])].copy()
        checkpoints.append(selected)
    all_curves = pd.concat(curves, ignore_index=True)
    all_curves.to_csv(CURVES, index=False)
    cp = pd.concat(checkpoints, ignore_index=True)
    avg = cp.groupby("MonthsAfterFirstScheduledPayment", as_index=False).agg(
        EqualVintageAverageCIF=("VintageCIF", "mean"),
        MinVintageCIF=("VintageCIF", "min"), MaxVintageCIF=("VintageCIF", "max"))
    avg.insert(0, "OriginationVintage", "Equal-weight average")
    pd.concat([cp, avg], ignore_index=True).to_csv(CHECKPOINTS, index=False)

    print("Equal-weight average of six vintage-specific CIF curves:")
    print(avg.to_string(index=False))
    print("\nSaved:")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
