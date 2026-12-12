"""Rolling-origin ranking check for the time-varying refinance incentive.

For test vintages 2018, 2019, and 2020, train cause-specific Cox models on the
earlier sampled vintages and compare their within-month risk ranking, with and
without the monthly refinance incentive. AUC is computed separately within
each loan-age month, then weighted by the number of case-control pairs. It
measures discrimination, not probability calibration.

Uses the deterministic sample and monthly-panel builder from script 13.
Creates two new CSV files and refuses to overwrite existing outputs.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd
from lifelines import CoxTimeVaryingFitter
from sklearn.metrics import roc_auc_score


PROJECT = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project")
OUTPUT = PROJECT / "Sample Data" / "analysis_outputs"
SCRIPT_13 = PROJECT / "13_time_varying_refinance_incentive.py"
COHORT = OUTPUT / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
RESULT = OUTPUT / "2015_2020_time_varying_refi_rolling_validation.csv"
MONTHLY = OUTPUT / "2015_2020_time_varying_refi_rolling_monthly_auc.csv"
BASE_FORMULA = (
    "LTV10 + CreditScore50 + Q('Original Interest Rate') + Term60 + "
    "C(Q('HARP Indicator')) + C(Q('Occupancy Status')) + C(Q('Loan Purpose'))"
)
REFI_FORMULA = BASE_FORMULA + " + RefiIncentive"
REQUIRED = [
    "Loan Sequence Number", "Month", "start", "stop", "Event", "OriginationVintage", "LTV10",
    "CreditScore50", "Original Interest Rate", "Term60", "HARP Indicator",
    "Occupancy Status", "Loan Purpose", "RefiIncentive",
]


def load_builder():
    spec = spec_from_file_location("refi_model_script_13", SCRIPT_13)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load monthly-panel builder: {SCRIPT_13}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weighted_month_auc(data, score_column, test_year):
    rows = []
    for month, part in data.groupby("Month", sort=True):
        y = part["Event"].astype(int)
        cases = int(y.sum())
        controls = len(part) - cases
        if cases == 0 or controls == 0:
            continue
        auc = roc_auc_score(y, part[score_column])
        rows.append({
            "TestVintage": str(test_year),
            "MonthsAfterFirstScheduledPayment": int(month) + 1,
            "AtRiskLoanMonths": len(part),
            "VoluntaryPayoffs": cases,
            "ControlLoanMonths": controls,
            "ComparablePairs": cases * controls,
            "RiskSetMonthAUC": auc,
        })
    if not rows:
        raise ValueError(f"No test months with both voluntary events and controls for {test_year}.")
    by_month = pd.DataFrame(rows)
    score = (by_month["RiskSetMonthAUC"] * by_month["ComparablePairs"]).sum() / by_month["ComparablePairs"].sum()
    return score, by_month


def main():
    for path in [RESULT, MONTHLY]:
        if path.exists():
            raise FileExistsError(f"Will not overwrite existing output: {path}")
    if not COHORT.exists():
        raise FileNotFoundError(COHORT)

    builder = load_builder()
    cohort = pd.read_csv(COHORT, low_memory=False)
    sample = builder.draw_sample(cohort)
    market = builder.load_monthly_market_rate()
    panel = builder.build_month_panel(sample, market)
    panel["OriginationVintage"] = panel["OriginationVintage"].astype(str)
    panel = panel.dropna(subset=REQUIRED).copy()

    result_rows = []
    month_rows = []
    for test_year in [2018, 2019, 2020]:
        test_label = str(test_year)
        train = panel.loc[panel["OriginationVintage"].lt(test_label)].copy()
        test = panel.loc[panel["OriginationVintage"].eq(test_label)].copy()
        train_loans = train["Loan Sequence Number"].nunique()
        test_loans = test["Loan Sequence Number"].nunique()
        train_events = int(train["Event"].sum())
        test_events = int(test["Event"].sum())
        if train.empty or test.empty or train_events == 0 or test_events == 0:
            raise ValueError(f"Insufficient training or test records for vintage {test_year}.")
        print(f"Test {test_year}: train loans={train_loans:,}, test loans={test_loans:,}, "
              f"training events={train_events:,}, test events={test_events:,}", flush=True)

        base_model = CoxTimeVaryingFitter()
        refi_model = CoxTimeVaryingFitter()
        base_model.fit(train[REQUIRED[:-1]], id_col="Loan Sequence Number", start_col="start",
                       stop_col="stop", event_col="Event", formula=BASE_FORMULA)
        refi_model.fit(train[REQUIRED], id_col="Loan Sequence Number", start_col="start",
                       stop_col="stop", event_col="Event", formula=REFI_FORMULA)
        test = test.copy()
        test["BaseScore"] = base_model.predict_partial_hazard(test).to_numpy()
        test["RefiScore"] = refi_model.predict_partial_hazard(test).to_numpy()
        base_auc, base_month = weighted_month_auc(test, "BaseScore", test_year)
        refi_auc, refi_month = weighted_month_auc(test, "RefiScore", test_year)
        month_comparison = base_month[["TestVintage", "MonthsAfterFirstScheduledPayment",
                                       "AtRiskLoanMonths", "VoluntaryPayoffs", "ControlLoanMonths",
                                       "ComparablePairs", "RiskSetMonthAUC"]].rename(
            columns={"RiskSetMonthAUC": "BaseModelAUC"}
        ).merge(
            refi_month[["TestVintage", "MonthsAfterFirstScheduledPayment", "RiskSetMonthAUC"]].rename(
                columns={"RiskSetMonthAUC": "RefiModelAUC"}
            ), on=["TestVintage", "MonthsAfterFirstScheduledPayment"], validate="one_to_one",
        )
        month_comparison["AUCChange"] = month_comparison["RefiModelAUC"] - month_comparison["BaseModelAUC"]
        month_rows.append(month_comparison)
        result_rows.append({
            "TestVintage": test_label,
            "TrainingVintages": ", ".join(str(y) for y in range(2015, test_year)),
            "TrainingLoans": train_loans,
            "TrainingVoluntaryPayoffs": train_events,
            "TestLoans": test_loans,
            "TestVoluntaryPayoffs": test_events,
            "RiskSetMonthPairs": int(base_month["ComparablePairs"].sum()),
            "BaseRiskSetMonthAUC": base_auc,
            "RefiRiskSetMonthAUC": refi_auc,
            "AUCChange": refi_auc - base_auc,
            "Interpretation": "Higher AUC means better within-month ranking; this does not assess calibration.",
        })
        print(f"{test_year}: AUC base={base_auc:.4f}, with incentive={refi_auc:.4f}, "
              f"change={refi_auc-base_auc:+.4f}", flush=True)

    result = pd.DataFrame(result_rows)
    all_months = pd.concat(month_rows, ignore_index=True)
    result.to_csv(RESULT, index=False)
    all_months.to_csv(MONTHLY, index=False)
    print("\nSaved rolling validation:")
    print(result.to_string(index=False))
    print(RESULT)
    print(MONTHLY)


if __name__ == "__main__":
    main()
