"""Pooled 2015-2020 Freddie Mac prepayment analysis.

Creates new analysis outputs only; source files and earlier outputs are left alone.
The primary horizon is 60 months from the first scheduled payment. Later observed
follow-up is retained in the cohort and summarized as context. Zero Balance Code
01 is voluntary payoff; other nonblank codes are competing terminations.
"""

from pathlib import Path

import pandas as pd
from lifelines import CoxPHFitter


PROJECT = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project")
DATA_ROOT = PROJECT / "Sample Data"
OUTPUT = DATA_ROOT / "analysis_outputs"
YEARS = range(2015, 2021)
CHUNK_SIZE = 150_000
PRIMARY_DURATION = 60.0
TIE_EPSILON = 0.01

ORIG_COLUMNS = [
    "Credit Score", "First Payment Date", "First Time Homebuyer Flag",
    "Maturity Date", "MSA", "Mortgage Insurance Percentage", "Number of Units",
    "Occupancy Status", "Original CLTV", "Original DTI Ratio", "Original UPB",
    "Original LTV", "Original Interest Rate", "Channel",
    "Prepayment Penalty Mortgage Flag", "Amortization Type", "Property State",
    "Property Type", "Postal Code", "Loan Sequence Number", "Loan Purpose",
    "Original Loan Term", "Number of Borrowers", "Seller Name",
    "Super Conforming Flag", "Pre-HARP Loan Sequence Number",
    "Special Eligibility Program", "HARP Indicator", "Property Valuation Method",
    "Interest Only Indicator", "VantageScore 4.0",
]

PERF_COLUMNS = [
    "Loan Sequence Number", "Monthly Reporting Period", "Current Actual UPB",
    "Current Loan Delinquency Status", "Loan Age",
    "Remaining Months to Legal Maturity", "Defect Settlement Date",
    "Modification Flag", "Zero Balance Code", "Zero Balance Effective Date",
    "Current Interest Rate", "Current Deferred UPB",
    "Due Date of Last Paid Installment", "MI Recoveries", "Net Sales Proceeds",
    "Non MI Recoveries", "Expenses", "Legal Costs",
    "Maintenance and Preservation Costs", "Taxes and Insurance",
    "Miscellaneous Expenses", "Actual Loss Calculation", "Modification Cost",
    "Step Modification Flag", "Deferred Payment Plan", "Estimated Loan-to-Value",
    "Zero Balance Removal UPB", "Delinquent Accrued Interest",
    "Delinquency Due to Disaster", "Borrower Assistance Status Code",
    "Current Month Modification Cost", "Interest Bearing UPB", "Unverified Field 33",
    "Unverified Field 34", "Unverified Field 35",
]


def month_index(values):
    value = values.astype("string").str.strip()
    year = pd.to_numeric(value.str[:4], errors="coerce")
    month = pd.to_numeric(value.str[4:6], errors="coerce")
    return (year * 12 + month).where(month.between(1, 12))


def load_year(year):
    folder = DATA_ROOT / f"sample_{year}"
    orig_path = folder / f"sample_orig_{year}.txt"
    perf_path = folder / f"sample_perf_{year}.txt"
    if not orig_path.exists() or not perf_path.exists():
        raise FileNotFoundError(f"Missing origination or performance file in {folder}")
    loans = pd.read_csv(orig_path, sep="|", header=None, names=ORIG_COLUMNS,
                        dtype=str, keep_default_na=False)
    loans["Loan Sequence Number"] = loans["Loan Sequence Number"].str.strip()
    loans["_FirstPaymentIndex"] = month_index(loans["First Payment Date"])
    loans["OriginationVintage"] = str(year)
    if loans["Loan Sequence Number"].duplicated().any():
        raise ValueError(f"Duplicate loan IDs in {orig_path}")
    pay_month = loans.set_index("Loan Sequence Number")["_FirstPaymentIndex"]
    period_parts, term_parts = [], []
    reader = pd.read_csv(
        perf_path, sep="|", header=None, names=PERF_COLUMNS,
        usecols=[0, 1, 8], dtype=str, keep_default_na=False,
        chunksize=CHUNK_SIZE, low_memory=False,
    )
    for chunk_no, chunk in enumerate(reader, start=1):
        chunk["Loan Sequence Number"] = chunk["Loan Sequence Number"].str.strip()
        chunk = chunk.loc[chunk["Loan Sequence Number"].isin(pay_month.index)].copy()
        if chunk.empty:
            continue
        chunk["_ReportIndex"] = month_index(chunk["Monthly Reporting Period"])
        chunk["_Month"] = chunk["_ReportIndex"] - chunk["Loan Sequence Number"].map(pay_month)
        period_parts.append(chunk.groupby("Loan Sequence Number", as_index=False).agg(
            FirstPerformanceMonth=("_Month", "min"), LastPerformanceMonth=("_Month", "max")
        ))
        code = chunk["Zero Balance Code"].str.strip()
        terminal = chunk.loc[code.ne(""), ["Loan Sequence Number", "_Month", "Zero Balance Code"]]
        if not terminal.empty:
            term_parts.append(terminal.rename(columns={
                "_Month": "TerminationMonth", "Zero Balance Code": "TerminationCode"
            }))
        if chunk_no % 10 == 0:
            print(f"{year}: read performance chunk {chunk_no}", flush=True)
    if not period_parts:
        raise ValueError(f"No matching performance rows for {year}")
    periods = pd.concat(period_parts, ignore_index=True).groupby(
        "Loan Sequence Number", as_index=False
    ).agg(FirstPerformanceMonth=("FirstPerformanceMonth", "min"),
          LastPerformanceMonth=("LastPerformanceMonth", "max"))
    if term_parts:
        terms = pd.concat(term_parts, ignore_index=True).sort_values(
            ["Loan Sequence Number", "TerminationMonth"]
        ).drop_duplicates("Loan Sequence Number", keep="first")
    else:
        terms = pd.DataFrame(columns=["Loan Sequence Number", "TerminationMonth", "TerminationCode"])
    cohort = loans.merge(periods, on="Loan Sequence Number", how="inner", validate="one_to_one")
    cohort = cohort.merge(terms, on="Loan Sequence Number", how="left", validate="one_to_one")
    code = cohort["TerminationCode"].fillna("").astype(str).str.strip()
    cohort["EventType"] = 0
    cohort.loc[code.eq("01"), "EventType"] = 1
    cohort.loc[code.ne("") & code.ne("01"), "EventType"] = 2
    cohort["ExitMonth"] = cohort["TerminationMonth"].where(
        cohort["EventType"].ne(0), cohort["LastPerformanceMonth"]
    )
    cohort["EntryMonth"] = pd.to_numeric(cohort["FirstPerformanceMonth"], errors="coerce").clip(lower=0)
    cohort["ExitMonth"] = pd.to_numeric(cohort["ExitMonth"], errors="coerce").clip(lower=0)
    if cohort[["EntryMonth", "ExitMonth"]].isna().any().any():
        raise ValueError(f"Invalid entry/exit month in {year}")
    bad = cohort["ExitMonth"] < cohort["EntryMonth"]
    if bad.any():
        raise ValueError(f"{int(bad.sum())} {year} loans exit before first observed month")
    cohort["EntryTime"] = cohort["EntryMonth"] + 1
    cohort["DurationTime"] = cohort["ExitMonth"] + 1
    return cohort


def clean_predictors(data):
    data = data.copy()
    for col in ["Credit Score", "Original LTV", "Original DTI Ratio",
                "Original Interest Rate", "Original Loan Term"]:
        data[col] = pd.to_numeric(data[col].astype(str).str.strip(), errors="coerce")
    data.loc[data["Credit Score"].eq(9999), "Credit Score"] = pd.NA
    data.loc[data["Original LTV"].eq(999), "Original LTV"] = pd.NA
    data.loc[data["Original DTI Ratio"].eq(999), "Original DTI Ratio"] = pd.NA
    data["HARP Indicator"] = data["HARP Indicator"].astype(str).str.strip().replace({"": "N", "9": "N"})
    data["Occupancy Status"] = data["Occupancy Status"].astype(str).str.strip()
    data["Loan Purpose"] = data["Loan Purpose"].astype(str).str.strip()
    data["LTV10"] = data["Original LTV"] / 10
    data["CreditScore50"] = data["Credit Score"] / 50
    data["Term60"] = data["Original Loan Term"] / 60
    data["DTI10"] = data["Original DTI Ratio"] / 10
    return data


def truncate_five_years(data):
    # DurationTime is month index + 1, so 60 is exactly 60 monthly intervals.
    data = data.loc[data["EntryTime"].le(PRIMARY_DURATION)].copy()
    data["EntryTime"] = pd.to_numeric(data["EntryTime"], errors="coerce").astype(float)
    data["ModelDuration"] = pd.to_numeric(data["DurationTime"], errors="coerce").clip(
        upper=PRIMARY_DURATION
    ).astype(float)
    data["ModelEvent"] = (
        data["EventType"].eq(1) & data["DurationTime"].le(PRIMARY_DURATION)
    ).astype(int)
    tied = data["EntryTime"].ge(data["ModelDuration"])
    data.loc[tied, "EntryTime"] = data.loc[tied, "ModelDuration"] - TIE_EPSILON
    return data


def fit_model(data, formula, name):
    required = ["LTV10", "CreditScore50", "Original Interest Rate", "Term60",
                "HARP Indicator", "Occupancy Status", "Loan Purpose",
                "EntryTime", "ModelDuration"]
    if "DTI10" in formula:
        required.append("DTI10")
    data = data.dropna(subset=required)
    if data.empty or data["ModelEvent"].sum() == 0:
        raise ValueError(f"No modelable records/events for {name}")
    model = CoxPHFitter()
    model.fit(data, duration_col="ModelDuration", event_col="ModelEvent",
              entry_col="EntryTime", strata=["OriginationVintage"], formula=formula)
    result = model.summary.reset_index().rename(columns={"covariate": "Predictor"})
    result.insert(0, "Model", name)
    result["N"] = len(data)
    result["Events"] = int(data["ModelEvent"].sum())
    return model, result, data


def main():
    OUTPUT.mkdir(exist_ok=True)
    cohort_path = OUTPUT / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
    cif_path = OUTPUT / "2015_2020_pooled_cumulative_incidence_boundary_corrected.csv"
    results_path = OUTPUT / "2015_2020_five_year_adjusted_models_boundary_corrected.csv"
    summary_path = OUTPUT / "2015_2020_vintage_summary_boundary_corrected.csv"
    paths = [cohort_path, cif_path, results_path, summary_path]
    exists = [p for p in paths if p.exists()]
    if exists:
        raise FileExistsError("Will not overwrite existing outputs: " + ", ".join(map(str, exists)))

    cohorts = []
    for year in YEARS:
        part = load_year(year)
        print(f"{year}: matched {len(part):,} loans", flush=True)
        cohorts.append(part)
    data = clean_predictors(pd.concat(cohorts, ignore_index=True))
    data.to_csv(cohort_path, index=False)
    print(f"Saved pooled cohort ({len(data):,} loans): {cohort_path}", flush=True)

    # Discrete monthly Aalen-Johansen estimate, preserving tied monthly events.
    max_month = int(data["ExitMonth"].max())
    survival, cif = 1.0, 0.0
    incidence = []
    for month in range(max_month + 1):
        at_risk = data["EntryMonth"].le(month) & data["ExitMonth"].ge(month)
        n_risk = int(at_risk.sum())
        voluntary = int((data["ExitMonth"].eq(month) & data["EventType"].eq(1)).sum())
        competing = int((data["ExitMonth"].eq(month) & data["EventType"].eq(2)).sum())
        if n_risk:
            cif += survival * voluntary / n_risk
            survival *= 1 - (voluntary + competing) / n_risk
        incidence.append({"MonthsAfterFirstScheduledPayment": month + 1,
                          "EstimatedCumulativeIncidenceVoluntaryPayoff": cif,
                          "LoansAtRiskAtStartOfMonth": n_risk,
                          "VoluntaryPayoffsThisMonth": voluntary,
                          "OtherTerminationsThisMonth": competing})
    pd.DataFrame(incidence).to_csv(cif_path, index=False)

    five = truncate_five_years(data)
    formula = "LTV10 + CreditScore50 + Q('Original Interest Rate') + Term60 + C(Q('HARP Indicator')) + C(Q('Occupancy Status')) + C(Q('Loan Purpose'))"
    main_model, main_result, _ = fit_model(five, formula, "Core model, 5 years")
    # DTI is unavailable for nearly all HARP loans, so compare models in the
    # non-HARP complete-DTI subset and add DTI only in the sensitivity model.
    nonharp = five.loc[five["HARP Indicator"].eq("N")].copy()
    sensitivity_formula = formula + " + DTI10"
    _, nonharp_result, nonharp_used = fit_model(nonharp, formula, "Core model, non-HARP DTI subset")
    _, dti_result, dti_used = fit_model(nonharp, sensitivity_formula, "DTI sensitivity, non-HARP only")
    all_results = pd.concat([main_result, nonharp_result, dti_result], ignore_index=True)
    all_results.to_csv(results_path, index=False)

    # Reporting counts by vintage, including performance horizon and event types.
    rows = []
    for vintage, part in data.groupby("OriginationVintage", sort=True):
        rows.append({
            "OriginationVintage": vintage,
            "MatchedLoans": len(part),
            "VoluntaryPayoffsObserved": int(part["EventType"].eq(1).sum()),
            "OtherTerminationsObserved": int(part["EventType"].eq(2).sum()),
            "RightCensored": int(part["EventType"].eq(0).sum()),
            "MedianObservedFollowUpMonths": float(part["ExitMonth"].median()),
            "AtLeast60MonthsObservedOrEvent": int(part["ExitMonth"].ge(59).sum()),
            "LateEntryAfterMonth0": int(part["EntryMonth"].gt(0).sum()),
        })
    pd.DataFrame(rows).to_csv(summary_path, index=False)

    print("\nFive-year primary cumulative-incidence checkpoints:")
    print(pd.DataFrame(incidence).query("MonthsAfterFirstScheduledPayment in [12,24,36,48,60]").to_string(index=False))
    print("\nCore adjusted five-year Cox model, stratified by origination vintage:")
    print(main_result[["Predictor", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p", "N", "Events"]].to_string(index=False))
    print(f"\nDTI comparison counts: non-HARP core n={len(nonharp_used):,}; DTI model n={len(dti_used):,}")
    print("\nVintage coverage:")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nSaved outputs:")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
