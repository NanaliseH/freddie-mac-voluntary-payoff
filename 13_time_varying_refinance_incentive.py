"""Pilot time-varying model with Freddie Mac PMMS refinance incentive.

Uses an equal-sized reproducible loan sample from each 2015-2020 vintage to
keep the monthly start/stop Cox model practical on a student computer. Each
loan-month's incentive is original note rate minus the monthly average Freddie
Mac 30-year fixed mortgage rate. Positive values mean the market average was
below the loan's original rate. This is a market proxy, not an individual
borrower's available refinance quote.

Source: Freddie Mac PMMS historical CSV, https://www.freddiemac.com/pmms/docs/PMMS_history.csv
Creates new outputs only and refuses to overwrite existing files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
from scipy.stats import chi2


PROJECT = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project")
DATA_ROOT = PROJECT / "Sample Data"
OUTPUT = DATA_ROOT / "analysis_outputs"
COHORT = OUTPUT / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
PMMS = OUTPUT / "PMMS_history.csv"
YEARS = range(2015, 2021)
LOANS_PER_VINTAGE = 3000
RANDOM_SEED = 20261021
CHUNK_SIZE = 150_000
HORIZON = 60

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

BASE_FORMULA = (
    "LTV10 + CreditScore50 + Q('Original Interest Rate') + Term60 + "
    "C(Q('HARP Indicator')) + C(Q('Occupancy Status')) + C(Q('Loan Purpose'))"
)


def month_index(values):
    value = values.astype("string").str.strip()
    year = pd.to_numeric(value.str[:4], errors="coerce")
    month = pd.to_numeric(value.str[4:6], errors="coerce")
    return year * 12 + month


def load_monthly_market_rate():
    rates = pd.read_csv(PMMS)
    rates["date"] = pd.to_datetime(rates["date"], errors="coerce")
    rates["pmms30"] = pd.to_numeric(rates["pmms30"], errors="coerce")
    rates = rates.dropna(subset=["date", "pmms30"]).copy()
    rates["CalendarMonth"] = rates["date"].dt.year * 12 + rates["date"].dt.month
    monthly = rates.groupby("CalendarMonth", as_index=False).agg(
        MarketRate30YearPercent=("pmms30", "mean"),
        WeeklyObservations=("pmms30", "size"),
    )
    needed_start, needed_end = 2015 * 12 + 1, 2026 * 12 + 12
    if monthly["CalendarMonth"].min() > needed_start or monthly["CalendarMonth"].max() < 2020 * 12 + 12:
        raise ValueError("PMMS history does not cover the performance period needed for this model.")
    return monthly


def draw_sample(cohort):
    pieces = []
    for year, group in cohort.groupby("OriginationVintage", sort=True):
        n = min(LOANS_PER_VINTAGE, len(group))
        pieces.append(group.sample(n=n, random_state=RANDOM_SEED + int(year)))
        print(f"{year}: selected {n:,} of {len(group):,} matched loans", flush=True)
    sample = pd.concat(pieces, ignore_index=True)
    sample["Loan Sequence Number"] = sample["Loan Sequence Number"].astype(str).str.strip()
    return sample


def build_month_panel(sample, market):
    loan_data = sample.copy()
    loan_data["_FirstPaymentIndex"] = pd.to_numeric(loan_data["_FirstPaymentIndex"], errors="coerce")
    loan_data["TerminationMonth"] = pd.to_numeric(loan_data["TerminationMonth"], errors="coerce")
    loan_data["EventType"] = pd.to_numeric(loan_data["EventType"], errors="coerce").fillna(0).astype(int)
    loan_data["_end"] = loan_data["TerminationMonth"].fillna(HORIZON - 1).clip(upper=HORIZON - 1)
    loan_data["Original LTV"] = pd.to_numeric(loan_data["Original LTV"], errors="coerce")
    loan_data["Credit Score"] = pd.to_numeric(loan_data["Credit Score"], errors="coerce").replace(9999, np.nan)
    loan_data["Original Interest Rate"] = pd.to_numeric(loan_data["Original Interest Rate"], errors="coerce")
    loan_data["Original Loan Term"] = pd.to_numeric(loan_data["Original Loan Term"], errors="coerce")
    for col in ["HARP Indicator", "Occupancy Status", "Loan Purpose"]:
        loan_data[col] = loan_data[col].astype(str).str.strip()

    kept = set(loan_data["Loan Sequence Number"])
    first_pay = loan_data.set_index("Loan Sequence Number")["_FirstPaymentIndex"]
    end_month = loan_data.set_index("Loan Sequence Number")["_end"]
    event_type = loan_data.set_index("Loan Sequence Number")["EventType"]
    perf_parts = []
    for year in YEARS:
        perf_path = DATA_ROOT / f"sample_{year}" / f"sample_perf_{year}.txt"
        reader = pd.read_csv(perf_path, sep="|", header=None, names=PERF_COLUMNS,
                              usecols=[0, 1, 8], dtype=str, keep_default_na=False,
                              chunksize=CHUNK_SIZE, low_memory=False)
        for chunk_no, chunk in enumerate(reader, start=1):
            chunk["Loan Sequence Number"] = chunk["Loan Sequence Number"].str.strip()
            chunk = chunk.loc[chunk["Loan Sequence Number"].isin(kept)].copy()
            if chunk.empty:
                continue
            chunk["Month"] = month_index(chunk["Monthly Reporting Period"]) - chunk["Loan Sequence Number"].map(first_pay)
            chunk["Month"] = pd.to_numeric(chunk["Month"], errors="coerce")
            chunk["Zero Balance Code"] = chunk["Zero Balance Code"].astype(str).str.strip()
            chunk = chunk.loc[chunk["Month"].between(0, HORIZON - 1)].copy()
            if chunk.empty:
                continue
            chunk["_end"] = chunk["Loan Sequence Number"].map(end_month)
            chunk = chunk.loc[chunk["Month"].le(chunk["_end"])].copy()
            chunk["Event"] = (
                chunk["Zero Balance Code"].eq("01")
                & chunk["Month"].eq(chunk["_end"])
                & chunk["Loan Sequence Number"].map(event_type).eq(1)
            ).astype(int)
            terminal_row = chunk["Month"].eq(chunk["_end"]) & chunk["Zero Balance Code"].ne("")
            chunk["CompetingEvent"] = (
                terminal_row & chunk["Loan Sequence Number"].map(event_type).eq(2)
            ).astype(int)
            chunk["CalendarMonth"] = month_index(chunk["Monthly Reporting Period"])
            perf_parts.append(chunk[["Loan Sequence Number", "Month", "Event", "CompetingEvent", "CalendarMonth"]])
            if chunk_no % 10 == 0:
                print(f"{year}: read performance chunk {chunk_no}", flush=True)
    if not perf_parts:
        raise ValueError("No sampled monthly performance records were found.")
    panel = pd.concat(perf_parts, ignore_index=True)
    panel = panel.sort_values(["Loan Sequence Number", "Month"])
    if panel.duplicated(["Loan Sequence Number", "Month"]).any():
        raise ValueError("Duplicate loan-month records found; stop to inspect source data.")

    panel = panel.merge(
        loan_data[["Loan Sequence Number", "OriginationVintage", "Original LTV", "Credit Score",
                   "Original Interest Rate", "Original Loan Term", "HARP Indicator",
                   "Occupancy Status", "Loan Purpose"]],
        on="Loan Sequence Number", how="left", validate="many_to_one",
    )
    panel = panel.merge(market, on="CalendarMonth", how="left", validate="many_to_one")
    if panel["MarketRate30YearPercent"].isna().any():
        missing = int(panel["MarketRate30YearPercent"].isna().sum())
        raise ValueError(f"{missing:,} loan-month records have no matching PMMS month.")
    panel["RefiIncentive"] = panel["Original Interest Rate"] - panel["MarketRate30YearPercent"]
    panel["LTV10"] = panel["Original LTV"] / 10
    panel["CreditScore50"] = panel["Credit Score"] / 50
    panel["Term60"] = panel["Original Loan Term"] / 60
    panel["start"] = panel["Month"].astype(float)
    panel["stop"] = panel["start"] + 1.0
    return panel


def fit_and_save(panel, market, result_path, sample_path, market_path):
    needed = ["Loan Sequence Number", "start", "stop", "Event", "OriginationVintage",
              "LTV10", "CreditScore50", "Original Interest Rate", "Term60",
              "HARP Indicator", "Occupancy Status", "Loan Purpose", "RefiIncentive"]
    panel = panel.dropna(subset=needed).copy()
    if panel.empty or panel["Event"].sum() == 0:
        raise ValueError("No usable loan-month rows or voluntary payoff events.")
    no_refi = CoxTimeVaryingFitter()
    with_refi = CoxTimeVaryingFitter()
    print(f"Fitting the time-varying Cox comparison: {len(panel):,} loan-month rows, "
          f"{panel['Loan Sequence Number'].nunique():,} loans, {int(panel['Event'].sum()):,} voluntary payoffs.", flush=True)
    no_refi.fit(panel[needed[:-1]], id_col="Loan Sequence Number", start_col="start",
                stop_col="stop", event_col="Event", strata=["OriginationVintage"],
                formula=BASE_FORMULA, show_progress=True)
    with_refi.fit(panel[needed], id_col="Loan Sequence Number", start_col="start",
                  stop_col="stop", event_col="Event", strata=["OriginationVintage"],
                  formula=BASE_FORMULA + " + RefiIncentive", show_progress=True)

    rows = []
    for name, model in [("Origination features only", no_refi),
                        ("Origination features plus time-varying refinance incentive", with_refi)]:
        summary = model.summary.reset_index().rename(columns={"covariate": "Predictor"})
        summary.insert(0, "Model", name)
        summary["Loans"] = panel["Loan Sequence Number"].nunique()
        summary["LoanMonthRows"] = len(panel)
        summary["VoluntaryPayoffs"] = int(panel["Event"].sum())
        summary["SamplePerVintageTarget"] = LOANS_PER_VINTAGE
        rows.append(summary)
    results = pd.concat(rows, ignore_index=True)
    ll0, ll1 = no_refi.log_likelihood_, with_refi.log_likelihood_
    results["LRStatistic_IncrementalRefi"] = np.nan
    results["LRPValue_IncrementalRefi"] = np.nan
    refi_row = results["Predictor"].eq("RefiIncentive")
    if refi_row.any():
        stat = max(0.0, 2 * (ll1 - ll0))
        results.loc[refi_row, "LRStatistic_IncrementalRefi"] = stat
        results.loc[refi_row, "LRPValue_IncrementalRefi"] = chi2.sf(stat, df=1)
    print("\nRefinance-incentive estimate:")
    print(results.loc[refi_row, ["coef", "exp(coef)", "exp(coef) lower 95%",
                                "exp(coef) upper 95%", "p",
                                "LRStatistic_IncrementalRefi", "LRPValue_IncrementalRefi"]].to_string(index=False))
    print("\nSaved new outputs:")
    for path in [result_path, sample_path, market_path]:
        print(path)
    results.to_csv(result_path, index=False)
    panel[["Loan Sequence Number", "OriginationVintage"]].drop_duplicates().to_csv(sample_path, index=False)
    market.to_csv(market_path, index=False)


def main():
    outputs = [
        OUTPUT / "2015_2020_time_varying_refinance_incentive_model.csv",
        OUTPUT / "2015_2020_time_varying_model_sample_ids.csv",
        OUTPUT / "PMMS_monthly_30yr_rates_all_history.csv",
    ]
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError("Will not overwrite existing outputs: " + ", ".join(map(str, existing)))
    for required in [COHORT, PMMS]:
        if not required.exists():
            raise FileNotFoundError(required)
    cohort = pd.read_csv(COHORT, low_memory=False)
    market = load_monthly_market_rate()
    sample = draw_sample(cohort)
    panel = build_month_panel(sample, market)
    print(f"Monthly panel: {len(panel):,} rows, {panel['Loan Sequence Number'].nunique():,} loans; "
          f"month range {panel['Month'].min():.0f}-{panel['Month'].max():.0f}.", flush=True)
    fit_and_save(panel, market, *outputs)


if __name__ == "__main__":
    main()
