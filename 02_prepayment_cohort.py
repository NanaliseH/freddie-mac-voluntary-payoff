"""Build a documented 2015 Freddie Mac voluntary-prepayment cohort.

This is a separate next-step script; it does not edit the existing exploration
script or any source data. Run from Spyder after checking DATA_FOLDER.

Outcome definition for this first pass:
  1 = Zero Balance Code 01 occurs within the first 36 scheduled-payment months.
  0 = Loan is observed through that window with no competing termination by then.
Loans that terminate for another reason during the window, or lack enough
follow-up, are excluded from this simple binary cohort.
"""

from pathlib import Path
import pandas as pd

# Point this to your existing extracted 2015 folder.
DATA_FOLDER = Path(
    r"D:\Users\nanah\Desktop\Senior Seminar Project\Sample Data\sample_2015"
)
HORIZON_MONTHS = 36
CHUNK_SIZE = 100_000

ORIGINATION_COLUMNS = [
    "Credit Score", "First Payment Date", "First Time Homebuyer Flag",
    "Maturity Date", "MSA", "Mortgage Insurance Percentage",
    "Number of Units", "Occupancy Status", "Original CLTV",
    "Original DTI Ratio", "Original UPB", "Original LTV",
    "Original Interest Rate", "Channel", "Prepayment Penalty Mortgage Flag",
    "Amortization Type", "Property State", "Property Type", "Postal Code",
    "Loan Sequence Number", "Loan Purpose", "Original Loan Term",
    "Number of Borrowers", "Seller Name", "Servicer Name",
    "Super Conforming Flag", "Pre-HARP Loan Sequence Number",
    "Program Indicator", "HARP Indicator", "Property Valuation Method",
    "Unverified Final Field",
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


def load_origination_data():
    """Read the small origination file, keeping IDs and codes as text."""
    path = DATA_FOLDER / "sample_orig_2015.txt"
    if not path.exists():
        raise FileNotFoundError(f"Could not find: {path}")

    loans = pd.read_csv(
        path, sep="|", header=None, names=ORIGINATION_COLUMNS,
        dtype=str, keep_default_na=False,
    )
    loans["Loan Sequence Number"] = loans["Loan Sequence Number"].str.strip()
    return loans


def month_index(values):
    """Convert Freddie Mac YYYYMM dates to an integer month for date arithmetic."""
    text = values.astype("string").str.strip()
    year = pd.to_numeric(text.str[:4], errors="coerce")
    month = pd.to_numeric(text.str[4:6], errors="coerce")
    valid_month = month.between(1, 12)
    return (year * 12 + month).where(valid_month)


def summarize_performance_by_loan(loans):
    """Scan the large monthly file in chunks and keep a few loan-level facts."""
    path = DATA_FOLDER / "sample_perf_2015.txt"
    if not path.exists():
        raise FileNotFoundError(f"Could not find: {path}")

    partial_summaries = []
    first_payment_by_loan = loans.set_index("Loan Sequence Number")["First Payment Date"]
    first_payment_month_by_loan = month_index(first_payment_by_loan)
    reader = pd.read_csv(
        path, sep="|", header=None, names=PERFORMANCE_COLUMNS,
        dtype=str, keep_default_na=False, chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    for chunk_number, chunk in enumerate(reader, start=1):
        chunk["Loan Sequence Number"] = chunk["Loan Sequence Number"].str.strip()
        chunk["MonthsFromFirstPayment"] = (
            month_index(chunk["Monthly Reporting Period"])
            - chunk["Loan Sequence Number"].map(first_payment_month_by_loan)
        )
        codes = chunk["Zero Balance Code"].str.strip()

        # Blank codes mean no termination code was reported for that month.
        chunk["_payoff_month"] = chunk["MonthsFromFirstPayment"].where(codes.eq("01"))
        chunk["_other_termination_month"] = chunk["MonthsFromFirstPayment"].where(
            codes.ne("") & codes.ne("01")
        )

        partial = chunk.groupby("Loan Sequence Number", as_index=False).agg(
            LastObservedMonth=("MonthsFromFirstPayment", "max"),
            FirstPayoffMonth=("_payoff_month", "min"),
            FirstOtherTerminationMonth=("_other_termination_month", "min"),
        )
        partial_summaries.append(partial)
        print(f"Read performance chunk {chunk_number:,}")

    # A loan may appear in more than one chunk, so combine chunk summaries.
    all_parts = pd.concat(partial_summaries, ignore_index=True)
    return all_parts.groupby("Loan Sequence Number", as_index=False).agg(
        LastObservedMonth=("LastObservedMonth", "max"),
        FirstPayoffMonth=("FirstPayoffMonth", "min"),
        FirstOtherTerminationMonth=("FirstOtherTerminationMonth", "min"),
    )


def build_analysis_table():
    loans = load_origination_data()
    performance = summarize_performance_by_loan(loans)
    merged = loans.merge(
        performance, on="Loan Sequence Number", how="inner", validate="one_to_one"
    )

    if merged.empty:
        raise ValueError("No matching loan IDs were found between the two files.")

    # Treat other termination events as competing outcomes for this first model.
    # The first due month is month 0; 36 scheduled payments span months 0–35.
    # The Freddie Mac performance file may also contain the prior month (-1).
    last_month_in_window = HORIZON_MONTHS - 1
    payoff_by_horizon = (
        merged["FirstPayoffMonth"].between(-1, last_month_in_window)
    ).fillna(False)
    observed_through_horizon = (
        merged["LastObservedMonth"].ge(last_month_in_window).fillna(False)
    )
    other_termination_by_horizon = (
        merged["FirstOtherTerminationMonth"].between(-1, last_month_in_window)
    ).fillna(False)
    eligible = payoff_by_horizon | (
        observed_through_horizon & ~other_termination_by_horizon
    )

    analysis = merged.loc[eligible].copy()
    analysis["PaidOffWithin36Months"] = payoff_by_horizon.loc[eligible].astype(int)

    # Convert selected numeric features for analysis; blank or malformed values
    # become missing values instead of causing the entire import to fail.
    numeric_features = [
        "Credit Score", "Original DTI Ratio", "Original UPB", "Original LTV",
        "Original CLTV", "Original Interest Rate", "Original Loan Term",
    ]
    for column in numeric_features:
        analysis[column] = pd.to_numeric(analysis[column], errors="coerce")

    # Freddie Mac uses sentinel values for unavailable characteristics. Treat
    # those as missing so they do not distort averages or a later model.
    sentinels = {
        "Credit Score": [9999],
        "Original DTI Ratio": [999],
        "Original LTV": [999],
        "Original CLTV": [999],
    }
    for column, values in sentinels.items():
        analysis[column] = analysis[column].replace(values, pd.NA)

    return analysis, merged


def main():
    print("Data folder:", DATA_FOLDER)
    print("Folder exists:", DATA_FOLDER.exists())
    analysis, merged = build_analysis_table()

    # Basic project checks and descriptive results for an advisor update.
    print("\n2015 origination loans with matching performance:", len(merged))
    print("Loans eligible for the 36-month analysis:", len(analysis))
    print("Voluntary payoffs within 36 months:", int(analysis["PaidOffWithin36Months"].sum()))
    print("Payoff share in eligible cohort:", round(analysis["PaidOffWithin36Months"].mean(), 4))
    print("\nSelected feature summary:")
    print(analysis[[
        "Credit Score", "Original DTI Ratio", "Original UPB",
        "Original Interest Rate", "Original Loan Term",
        "PaidOffWithin36Months",
    ]].describe().round(2))

    output_folder = DATA_FOLDER.parent / "analysis_outputs"
    output_folder.mkdir(exist_ok=True)
    output_path = output_folder / "2015_prepayment_36m_cohort.csv"
    if output_path.exists():
        raise FileExistsError(
            f"Output already exists; move it or choose a new filename before rerunning: {output_path}"
        )
    analysis.to_csv(output_path, index=False)
    print("\nSaved the new analysis table to:", output_path)
    print("Source files and the existing exploration script were not changed.")


if __name__ == "__main__":
    main()
