"""Held-out check of a flexible refinance-incentive term.

Uses the same deterministic 3,000-loan-per-vintage sample as script 13. For
each test vintage (2018, 2019, 2020), it trains on earlier vintages and
compares monthly competing-risk predictions from: (1) origination predictors,
(2) those predictors plus a linear monthly incentive, and (3) those
predictors plus a natural cubic spline of the monthly incentive.

The PMMS rate for each test month is observed in that month. These scores
evaluate monthly-updated risk ranking and probability error, not a five-year
forecast made at origination. Existing files are never overwritten.
"""

from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


PROJECT = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project")
SCRIPT_13 = PROJECT / "13_time_varying_refinance_incentive.py"
COHORT = PROJECT / "Sample Data" / "analysis_outputs" / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
DEFAULT_OUTPUT = PROJECT / "Sample Data" / "analysis_outputs"
NUMERIC_BASE = ["LTV10", "CreditScore50", "Original Interest Rate", "Term60", "VintageTrend"]
CATEGORICAL = ["Month", "HARP Indicator", "Occupancy Status", "Loan Purpose"]


def load_builder():
    spec = spec_from_file_location("refi_model_script_13", SCRIPT_13)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load monthly-panel builder: {SCRIPT_13}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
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
    return Pipeline([
        ("features", transformer),
        ("model", LogisticRegression(solver="lbfgs", max_iter=250, C=1.0)),
    ])


def payoff_probability(model, data):
    classes = list(model.named_steps["model"].classes_)
    if 1 not in classes:
        raise ValueError("Training data has no voluntary-payoff class.")
    return model.predict_proba(data)[:, classes.index(1)]


def score_test(test, probability, vintage, model_name):
    work = test[["Month", "Event"]].copy()
    work["Probability"] = probability
    work["Model"] = model_name
    work["TestVintage"] = str(vintage)
    rows = []
    for month, group in work.groupby("Month", sort=True):
        y = group["Event"].astype(int)
        cases = int(y.sum())
        controls = len(y) - cases
        rows.append({
            "TestVintage": str(vintage),
            "Model": model_name,
            "MonthsAfterFirstScheduledPayment": int(month) + 1,
            "RiskSetLoanMonths": len(group),
            "VoluntaryPayoffs": cases,
            "OtherOutcomes": controls,
            "MeanPredictedMonthlyHazard": group["Probability"].mean(),
            "ObservedMonthlyHazard": float(y.mean()),
            "BrierScore": float(np.mean((group["Probability"] - y) ** 2)),
            "WithinMonthAUC": roc_auc_score(y, group["Probability"]) if cases and controls else np.nan,
            "ComparablePairs": cases * controls,
        })
    return rows


def summarize(monthly):
    out = []
    for (vintage, model), group in monthly.groupby(["TestVintage", "Model"], sort=True):
        valid_auc = group["WithinMonthAUC"].notna() & group["ComparablePairs"].gt(0)
        row_count = group["RiskSetLoanMonths"].sum()
        pairs = group.loc[valid_auc, "ComparablePairs"].sum()
        out.append({
            "TestVintage": vintage,
            "Model": model,
            "LoanMonthRows": int(row_count),
            "VoluntaryPayoffs": int(group["VoluntaryPayoffs"].sum()),
            "MeanPredictedMonthlyHazard": float(np.average(group["MeanPredictedMonthlyHazard"], weights=group["RiskSetLoanMonths"])),
            "ObservedMonthlyHazard": float(group["VoluntaryPayoffs"].sum() / row_count),
            "BrierScore": float(np.average(group["BrierScore"], weights=group["RiskSetLoanMonths"])),
            "WithinMonthAUC": float(np.average(group.loc[valid_auc, "WithinMonthAUC"], weights=group.loc[valid_auc, "ComparablePairs"])) if pairs else np.nan,
        })
    return pd.DataFrame(out)


def main():
    parser = ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "2015_2020_time_varying_refi_spline_rolling_validation.csv"
    monthly_path = args.output_dir / "2015_2020_time_varying_refi_spline_rolling_monthly.csv"
    for path in (summary_path, monthly_path):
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
    needed = NUMERIC_BASE + CATEGORICAL + ["RefiIncentive", "Event", "CompetingEvent", "Loan Sequence Number"]
    panel = panel.dropna(subset=needed).copy()
    panel["Target"] = 0
    panel.loc[panel["Event"].eq(1), "Target"] = 1
    panel.loc[panel["CompetingEvent"].eq(1), "Target"] = 2
    if (panel["Event"].eq(1) & panel["CompetingEvent"].eq(1)).any():
        raise ValueError("A loan-month cannot be both voluntary and competing termination.")

    monthly_rows = []
    for test_year in (2018, 2019, 2020):
        year = str(test_year)
        train = panel.loc[panel["OriginationVintage"].lt(year)].copy()
        test = panel.loc[panel["OriginationVintage"].eq(year)].copy()
        if train.empty or test.empty:
            raise ValueError(f"Missing train/test loan-month rows for {year}.")

        # Fit natural spline knots and centering on training records only.
        spline_transformer = SplineTransformer(
            n_knots=3, degree=3, knots="quantile", extrapolation="linear",
            include_bias=False,
        )
        spline_names = [f"RefiSpline{i + 1}" for i in range(4)]
        train_basis = pd.DataFrame(
            spline_transformer.fit_transform(train[["RefiIncentive"]]),
            columns=spline_names,
            index=train.index,
        )
        test_basis = pd.DataFrame(
            spline_transformer.transform(test[["RefiIncentive"]]),
            columns=spline_names,
            index=test.index,
        )
        train = pd.concat([train, train_basis], axis=1)
        test = pd.concat([test, test_basis], axis=1)

        model_specs = [
            ("Origination features only", NUMERIC_BASE),
            ("Linear monthly incentive", NUMERIC_BASE + ["RefiIncentive"]),
            ("Natural spline incentive (4 df)", NUMERIC_BASE + spline_names),
        ]
        print(
            f"{year}: train={train['Loan Sequence Number'].nunique():,} loans, "
            f"test={test['Loan Sequence Number'].nunique():,} loans, "
            f"train rows={len(train):,}, test rows={len(test):,}",
            flush=True,
        )
        for name, numeric in model_specs:
            model = make_model(numeric)
            features = numeric + CATEGORICAL
            model.fit(train[features], train["Target"])
            probabilities = payoff_probability(model, test[features])
            monthly_rows.extend(score_test(test, probabilities, year, name))
            print(f"  scored {name}", flush=True)

    monthly = pd.DataFrame(monthly_rows)
    summary = summarize(monthly)
    print("\nHeld-out monthly model comparison:")
    print(summary.to_string(index=False))
    summary.to_csv(summary_path, index=False)
    monthly.to_csv(monthly_path, index=False)
    print("\nSaved new files:")
    print(summary_path)
    print(monthly_path)


if __name__ == "__main__":
    main()
