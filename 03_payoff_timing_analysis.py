"""Describe voluntary mortgage payoff timing with delayed entry.

This is a new, separate analysis script. It reads the 2015 Freddie Mac
origination and performance files, then creates two new files under
Sample Data/analysis_outputs. It does not edit source data or earlier scripts.

Time is measured from the first scheduled payment month. A performance record
that begins after that month enters the risk set at its observed month
(delayed entry). The discrete-time estimator keeps events tied to their
reported month. Events before the first scheduled payment are assigned to
month 0; one record begins two months before the due month, which is flagged
for interpretation.

Zero Balance Code 01 is the event of interest. Other nonblank zero-balance
codes are competing termination events. Loans with no termination code are
right-censored at their last observed performance month.
"""

from pathlib import Path

import pandas as pd


# Change this only if your extracted 2015 files are stored elsewhere.
DATA_FOLDER = Path(
    r"D:\Users\nanah\Desktop\Senior Seminar Project\Sample Data\sample_2015"
)
CHUNK_SIZE = 100_000
TIME_OFFSET = 1

ORIGINATION_COLUMNS = [
    "Credit Score", "First Payment Date", "First Time Homebuyer Flag",
    "Maturity Date", "MSA", "Mortgage Insurance Percentage",
    "Number of Units", "Occupancy Status", "Original CLTV",
    "Original DTI Ratio", "Original UPB", "Original LTV",
    "Original Interest Rate", "Channel", "Prepayment Penalty Mortgage Flag",
    "Amortization Type", "Property State", "Property Type", "Postal Code",
    "Loan Sequence Number", "Loan Purpose", "Original Loan Term",
    "Number of Borrowers", "Seller Name", "Super Conforming Flag",
    "Pre-HARP Loan Sequence Number", "Special Eligibility Program",
    "HARP Indicator", "Property Valuation Method", "Interest Only Indicator",
    "VantageScore 4.0",
]

PERFORMANCE_COLUMNS = [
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
    "Current Month Modification Cost", "Interest Bearing UPB",
    "Unverified Field 33", "Unverified Field 34", "Unverified Field 35",
]


def month_index(values):
    """Convert Freddie Mac YYYYMM values to a month number for date arithmetic."""
    text = values.astype("string").str.strip()
    year = pd.to_numeric(text.str[:4], errors="coerce")
    month = pd.to_numeric(text.str[4:6], errors="coerce")
    valid_month = month.between(1, 12)
    return (year * 12 + month).where(valid_month)


def load_origination():
    path = DATA_FOLDER / "sample_orig_2015.txt"
    if not path.exists():
        raise FileNotFoundError(f"Could not find: {path}")
    loans = pd.read_csv(
        path, sep="|", header=None, names=ORIGINATION_COLUMNS,
        dtype=str, keep_default_na=False,
    )
    loans["Loan Sequence Number"] = loans["Loan Sequence Number"].str.strip()
    loans["_FirstPaymentMonthIndex"] = month_index(loans["First Payment Date"])
    if loans["Loan Sequence Number"].duplicated().any():
        raise ValueError("Origination data contains duplicate loan IDs.")
    return loans


def summarize_performance(loans):
    """Keep first/last observed months and the first termination month per loan."""
    path = DATA_FOLDER / "sample_perf_2015.txt"
    if not path.exists():
        raise FileNotFoundError(f"Could not find: {path}")

    payment_month = loans.set_index("Loan Sequence Number")["_FirstPaymentMonthIndex"]
    period_parts = []
    termination_parts = []

    reader = pd.read_csv(
        path, sep="|", header=None, names=PERFORMANCE_COLUMNS,
        dtype=str, keep_default_na=False, chunksize=CHUNK_SIZE,
        low_memory=False,
    )
    for chunk_number, chunk in enumerate(reader, start=1):
        chunk["Loan Sequence Number"] = chunk["Loan Sequence Number"].str.strip()
        chunk["_ReportMonthIndex"] = month_index(chunk["Monthly Reporting Period"])
        chunk["_MonthsFromFirstPayment"] = (
            chunk["_ReportMonthIndex"]
            - chunk["Loan Sequence Number"].map(payment_month)
        )
        chunk = chunk.loc[chunk["Loan Sequence Number"].isin(payment_month.index)]

        period_parts.append(
            chunk.groupby("Loan Sequence Number", as_index=False).agg(
                FirstPerformanceMonth=("_MonthsFromFirstPayment", "min"),
                LastPerformanceMonth=("_MonthsFromFirstPayment", "max"),
            )
        )

        codes = chunk["Zero Balance Code"].str.strip()
        terminal_rows = chunk.loc[
            codes.ne(""),
            ["Loan Sequence Number", "_MonthsFromFirstPayment", "Zero Balance Code"],
        ].copy()
        terminal_rows = terminal_rows.rename(
            columns={
                "_MonthsFromFirstPayment": "TerminationMonth",
                "Zero Balance Code": "TerminationCode",
            }
        )
        termination_parts.append(terminal_rows)
        print(f"Read performance chunk {chunk_number:,}")

    if not period_parts:
        raise ValueError("The performance file did not contain readable records.")

    periods = pd.concat(period_parts, ignore_index=True).groupby(
        "Loan Sequence Number", as_index=False
    ).agg(
        FirstPerformanceMonth=("FirstPerformanceMonth", "min"),
        LastPerformanceMonth=("LastPerformanceMonth", "max"),
    )

    if termination_parts:
        terminations = pd.concat(termination_parts, ignore_index=True)
        terminations = terminations.sort_values(
            ["Loan Sequence Number", "TerminationMonth"]
        ).drop_duplicates("Loan Sequence Number", keep="first")
    else:
        terminations = pd.DataFrame(
            columns=["Loan Sequence Number", "TerminationMonth", "TerminationCode"]
        )
    return periods.merge(terminations, on="Loan Sequence Number", how="left")


def build_survival_cohort(loans, performance):
    cohort = loans.merge(
        performance, on="Loan Sequence Number", how="inner", validate="one_to_one"
    )
    if cohort.empty:
        raise ValueError("No matching loan IDs were found between the two files.")

    # A blank termination code means the loan was still active at its last record.
    code = cohort["TerminationCode"].fillna("").astype(str).str.strip()
    cohort["EventType"] = 0  # right-censored
    cohort.loc[code.eq("01"), "EventType"] = 1  # voluntary payoff
    cohort.loc[code.ne("") & code.ne("01"), "EventType"] = 2  # competing termination

    cohort["ExitMonthFromFirstPayment"] = cohort["TerminationMonth"].where(
        cohort["EventType"].ne(0), cohort["LastPerformanceMonth"]
    )

    # Data before the first due month is placed at month 0. A late first record
    # enters later, so the model does not pretend that the loan was observed earlier.
    cohort["EntryMonth"] = pd.to_numeric(
        cohort["FirstPerformanceMonth"], errors="coerce"
    ).clip(lower=0)
    cohort["DurationMonth"] = pd.to_numeric(
        cohort["ExitMonthFromFirstPayment"], errors="coerce"
    ).clip(lower=0)

    # Positive one-based versions are retained for a future continuous-time
    # survival model; the discrete estimator below uses the zero-based columns.
    cohort["EntryTime"] = cohort["EntryMonth"] + TIME_OFFSET
    cohort["DurationTime"] = cohort["DurationMonth"] + TIME_OFFSET
    cohort["EntryExitSameMonth"] = cohort["EntryTime"].ge(cohort["DurationTime"])

    if cohort[["EntryTime", "DurationTime"]].isna().any().any():
        raise ValueError("Some loans have an invalid start, exit, or first-payment month.")
    if (cohort["DurationMonth"] < cohort["EntryMonth"]).any():
        bad = int((cohort["DurationMonth"] < cohort["EntryMonth"]).sum())
        raise ValueError(
            f"{bad} loans exit before their observed performance history begins; "
            "review these records before fitting the timing analysis."
        )

    return cohort


def cumulative_incidence_table(cohort):
    """Estimate discrete-time Aalen-Johansen cumulative incidence.

    Each monthly report is one time interval. Tied events stay together in
    their observed month instead of being randomly jittered. Delayed entry is
    handled by including only loans whose observed start month has arrived.
    """
    max_month = int(cohort["DurationMonth"].max())
    rows = []
    all_cause_survival = 1.0
    voluntary_cif = 0.0
    for month_index in range(0, max_month + 1):
        at_risk = (
            cohort["EntryMonth"].le(month_index)
            & cohort["DurationMonth"].ge(month_index)
        )
        risk_count = int(at_risk.sum())
        voluntary_events = int(
            (cohort["DurationMonth"].eq(month_index) & cohort["EventType"].eq(1)).sum()
        )
        competing_events = int(
            (cohort["DurationMonth"].eq(month_index) & cohort["EventType"].eq(2)).sum()
        )
        if risk_count:
            if voluntary_events + competing_events > risk_count:
                raise ValueError("Monthly event count exceeds the delayed-entry risk set.")
            voluntary_cif += all_cause_survival * (voluntary_events / risk_count)
            all_cause_survival *= 1 - (
                (voluntary_events + competing_events) / risk_count
            )
        rows.append({
            "MonthsAfterFirstScheduledPayment": month_index + 1,
            "EstimatedCumulativeIncidenceVoluntaryPayoff": voluntary_cif,
            "LoansAtRiskAtStartOfMonth": risk_count,
            "VoluntaryPayoffsThisMonth": voluntary_events,
            "OtherTerminationsThisMonth": competing_events,
        })
    return pd.DataFrame(rows)


def main():
    print("Data folder:", DATA_FOLDER)
    if not DATA_FOLDER.exists():
        raise FileNotFoundError(f"Data folder does not exist: {DATA_FOLDER}")

    output_folder = DATA_FOLDER.parent / "analysis_outputs"
    cohort_path = output_folder / "2015_survival_timing_cohort_schema_corrected.csv"
    incidence_path = output_folder / "2015_voluntary_payoff_cumulative_incidence_schema_corrected.csv"
    # Never overwrite an earlier run. Choose new names if either file exists.
    existing = [path for path in (cohort_path, incidence_path) if path.exists()]
    if existing:
        raise FileExistsError(
            "Output already exists; this script will not overwrite it: "
            + ", ".join(str(path) for path in existing)
        )

    loans = load_origination()
    performance = summarize_performance(loans)
    cohort = build_survival_cohort(loans, performance)
    incidence = cumulative_incidence_table(cohort)

    counts = cohort["EventType"].value_counts().reindex([1, 2, 0], fill_value=0)
    late_entries = int(cohort["EntryMonth"].gt(0).sum())
    max_entry = int(cohort["EntryMonth"].max())

    print("\nMatched 2015 loans:", f"{len(cohort):,}")
    print("Voluntary payoff events (code 01):", f"{int(counts.loc[1]):,}")
    print("Other termination events:", f"{int(counts.loc[2]):,}")
    print("Right-censored loans:", f"{int(counts.loc[0]):,}")
    print("Loans with delayed entry:", f"{late_entries:,}", f"({late_entries / len(cohort):.1%})")
    print("Latest delayed entry month:", max_entry)
    print("Loans with first observation and exit in the same month:",
          f"{int(cohort['EntryExitSameMonth'].sum()):,}")
    print("\nEstimated voluntary-payoff cumulative incidence:")
    for month in (12, 24, 36, 60, 84, 120):
        if month <= len(incidence):
            estimate = incidence.loc[
                incidence["MonthsAfterFirstScheduledPayment"].eq(month),
                "EstimatedCumulativeIncidenceVoluntaryPayoff",
            ].iloc[0]
            print(f"  By {month:>3} months: {estimate:.3%}")

    output_folder.mkdir(exist_ok=True)
    # Drop only the internal date-arithmetic field; retain original variables
    # and the timing/event fields for later review and predictor selection.
    cohort.drop(columns=["_FirstPaymentMonthIndex"]).to_csv(cohort_path, index=False)
    incidence.to_csv(incidence_path, index=False)
    print("\nSaved new cohort table:", cohort_path)
    print("Saved cumulative-incidence table:", incidence_path)
    print("Earlier scripts and source files were not changed.")


if __name__ == "__main__":
    main()
