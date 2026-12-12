"""Check monthly hazard calibration in rolling held-out vintages.

Fits multinomial discrete-time hazard models for no termination, voluntary
payoff, and competing termination. Each test month's prediction uses that
month's observed market rate, so this checks dynamic monthly risk estimates;
it is not a fixed origination-time forecast of five-year probability.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project")
OUTPUT = PROJECT / "Sample Data" / "analysis_outputs"
SCRIPT_13 = PROJECT / "13_time_varying_refinance_incentive.py"
COHORT = OUTPUT / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
SUMMARY = OUTPUT / "2015_2020_refi_monthly_hazard_calibration.csv"
MONTHLY = OUTPUT / "2015_2020_refi_monthly_hazard_by_month.csv"
DECILES = OUTPUT / "2015_2020_refi_monthly_hazard_calibration_bins.csv"
NUMERIC_BASE = ["LTV10", "CreditScore50", "Original Interest Rate", "Term60", "VintageTrend"]
CATEGORICAL = ["Month", "HARP Indicator", "Occupancy Status", "Loan Purpose"]
BASE_FORMULA_COLUMNS = NUMERIC_BASE + CATEGORICAL


def load_builder():
    spec = spec_from_file_location("refi_model_script_13", SCRIPT_13)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load monthly-panel builder: {SCRIPT_13}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_model(numeric_columns):
    transformer = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric_columns),
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ],
        sparse_threshold=0.3,
    )
    return Pipeline(
        [
            ("features", transformer),
            ("model", LogisticRegression(solver="lbfgs", max_iter=250, C=1.0)),
        ]
    )


def positive_probability(model, data):
    classes = list(model.named_steps["model"].classes_)
    if 1 not in classes:
        raise ValueError("Training data has no voluntary-payoff class.")
    return model.predict_proba(data)[:, classes.index(1)]


def score_months(data, probability_column, test_year, model_name):
    rows = []
    for month, part in data.groupby("Month", sort=True):
        y = part["Event"].astype(int)
        cases = int(y.sum())
        controls = len(part) - cases
        auc = roc_auc_score(y, part[probability_column]) if cases and controls else np.nan
        rows.append({
            "TestVintage": str(test_year),
            "Model": model_name,
            "MonthsAfterFirstScheduledPayment": int(month) + 1,
            "RiskSetLoanMonths": len(part),
            "VoluntaryPayoffs": cases,
            "OtherOutcomes": controls,
            "PredictedVoluntaryHazard": part[probability_column].mean(),
            "ObservedVoluntaryHazard": y.mean(),
            "BrierScore": np.mean((part[probability_column] - y) ** 2),
            "AUC": auc,
            "ComparablePairs": cases * controls,
        })
    return pd.DataFrame(rows)


def calibration_bins(data, probability_column, test_year, model_name):
    part = data[[probability_column, "Event"]].dropna().copy()
    bins = pd.qcut(part[probability_column], q=10, duplicates="drop")
    output = part.groupby(bins, observed=True).agg(
        LoanMonths=("Event", "size"),
        MeanPredictedHazard=(probability_column, "mean"),
        ObservedVoluntaryHazard=("Event", "mean"),
        VoluntaryPayoffs=("Event", "sum"),
    ).reset_index(drop=True)
    output.insert(0, "Model", model_name)
    output.insert(0, "TestVintage", str(test_year))
    return output


def aggregate_metrics(month_rows, probability_column):
    event = month_rows["VoluntaryPayoffs"].sum()
    pairs = month_rows["ComparablePairs"].sum()
    valid_auc = month_rows["AUC"].notna()
    weighted_auc = (
        (month_rows.loc[valid_auc, "AUC"] * month_rows.loc[valid_auc, "ComparablePairs"]).sum()
        / month_rows.loc[valid_auc, "ComparablePairs"].sum()
        if valid_auc.any() and month_rows.loc[valid_auc, "ComparablePairs"].sum() > 0
        else np.nan
    )
    total_rows = month_rows["RiskSetLoanMonths"].sum()
    mean_pred = (
        month_rows["PredictedVoluntaryHazard"] * month_rows["RiskSetLoanMonths"]
    ).sum() / total_rows
    observed = event / total_rows
    brier = (
        month_rows["BrierScore"] * month_rows["RiskSetLoanMonths"]
    ).sum() / total_rows
    return {
        "LoanMonthRows": int(total_rows),
        "VoluntaryPayoffs": int(event),
        "RiskSetMonthPairs": int(pairs),
        "MeanPredictedMonthlyHazard": mean_pred,
        "ObservedMonthlyHazard": observed,
        "BrierScore": brier,
        "WithinMonthAUC": weighted_auc,
    }


def main():
    for path in [SUMMARY, MONTHLY, DECILES]:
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
    panel["VintageTrend"] = pd.to_numeric(panel["OriginationVintage"], errors="coerce") - 2015
    required = BASE_FORMULA_COLUMNS + ["RefiIncentive", "CompetingEvent", "Event"]
    panel = panel.dropna(subset=required).copy()
    panel["Target"] = 0
    panel.loc[panel["Event"].eq(1), "Target"] = 1
    panel.loc[panel["CompetingEvent"].eq(1), "Target"] = 2
    if (panel["Event"].eq(1) & panel["CompetingEvent"].eq(1)).any():
        raise ValueError("A loan-month cannot be both voluntary and competing termination.")

    summaries = []
    monthly_rows = []
    bin_rows = []
    for test_year in [2018, 2019, 2020]:
        year = str(test_year)
        train = panel.loc[panel["OriginationVintage"].lt(year)].copy()
        test = panel.loc[panel["OriginationVintage"].eq(year)].copy()
        if train.empty or test.empty:
            raise ValueError(f"Missing train/test panel for {year}.")
        base_features = BASE_FORMULA_COLUMNS
        refi_features = NUMERIC_BASE + ["RefiIncentive"] + CATEGORICAL
        base_model = make_model(NUMERIC_BASE)
        refi_model = make_model(NUMERIC_BASE + ["RefiIncentive"])
        print(f"Fitting monthly competing-risk models for {year}: "
              f"train={train['Loan Sequence Number'].nunique():,} loans, "
              f"test={test['Loan Sequence Number'].nunique():,} loans.", flush=True)
        base_model.fit(train[base_features], train["Target"])
        refi_model.fit(train[refi_features], train["Target"])
        test = test.copy()
        test["PredictedHazardBase"] = positive_probability(base_model, test[base_features])
        test["PredictedHazardRefi"] = positive_probability(refi_model, test[refi_features])

        for model_name, prob_col in [
            ("Origination features only", "PredictedHazardBase"),
            ("With monthly refinance incentive", "PredictedHazardRefi"),
        ]:
            fitted_model = base_model if prob_col == "PredictedHazardBase" else refi_model
            monthly = score_months(test, prob_col, year, model_name)
            metrics = aggregate_metrics(monthly, prob_col)
            summaries.append({
                "TestVintage": year,
                "TrainingVintages": ", ".join(str(y) for y in range(2015, test_year)),
                "Model": model_name,
                "TrainingLoans": train["Loan Sequence Number"].nunique(),
                "TestLoans": test["Loan Sequence Number"].nunique(),
                **metrics,
                "ModelIterationsMaximum": int(max(fitted_model.named_steps["model"].n_iter_)),
            })
            monthly_rows.append(monthly)
            bin_rows.append(calibration_bins(test, prob_col, year, model_name))
        print(f"{year}: model fit and month-specific calibration complete.", flush=True)

    summary = pd.DataFrame(summaries)
    base = summary.loc[summary["Model"].eq("Origination features only")].set_index("TestVintage")
    added = summary.loc[summary["Model"].eq("With monthly refinance incentive")].set_index("TestVintage")
    print("\nHeld-out monthly hazard metrics:")
    print(summary[["TestVintage", "Model", "MeanPredictedMonthlyHazard",
                   "ObservedMonthlyHazard", "BrierScore", "WithinMonthAUC"]].to_string(index=False))
    print("\nFeature changes (with incentive minus base):")
    for year in base.index:
        print(f"{year}: Brier {added.loc[year, 'BrierScore']-base.loc[year, 'BrierScore']:+.6f}, "
              f"mean hazard gap {added.loc[year, 'MeanPredictedMonthlyHazard']-added.loc[year, 'ObservedMonthlyHazard']:+.6f}")
    summary.to_csv(SUMMARY, index=False)
    pd.concat(monthly_rows, ignore_index=True).to_csv(MONTHLY, index=False)
    pd.concat(bin_rows, ignore_index=True).to_csv(DECILES, index=False)
    print("\nSaved:")
    for path in [SUMMARY, MONTHLY, DECILES]:
        print(path)


if __name__ == "__main__":
    main()
