"""Evaluate five-year payoff prediction on a held-out 2020 vintage.

Training uses 2015-2019, with all feature values available at origination.
The test set contains 2020 loans observed from the first scheduled payment.
Loans censored before 60 monthly intervals are excluded because their final
five-year payoff status is unknown. Competing terminations before month 60
count as no voluntary payoff by five years.
"""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, log_loss)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project\Sample Data\analysis_outputs")
INPUT = BASE / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
METRICS_OUT = BASE / "2015_2020_heldout_2020_logistic_metrics.csv"
PREDICTIONS_OUT = BASE / "2015_2020_heldout_2020_predictions.csv"
CALIBRATION_OUT = BASE / "2015_2020_heldout_2020_calibration_bins.csv"
HORIZON = 60
NUMERIC = ["Original LTV", "Credit Score", "Original Interest Rate", "Original Loan Term"]
CATEGORICAL = ["HARP Indicator", "Occupancy Status", "Loan Purpose"]


def prepare(d):
    d = d.copy()
    for col in NUMERIC + ["EntryTime", "DurationTime", "EventType"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d.loc[d["Original LTV"].eq(999), "Original LTV"] = pd.NA
    d.loc[d["Credit Score"].eq(9999), "Credit Score"] = pd.NA
    for col in CATEGORICAL:
        d[col] = d[col].astype("string").str.strip()
    d["HARP Indicator"] = d["HARP Indicator"].replace({"": "N", "9": "N"})
    # EntryTime=1 means the loan is observed from month index 0, the first
    # scheduled-payment month. This makes the test consistent with prediction
    # at the start of follow-up rather than conditional on surviving unobserved.
    d = d.loc[d["EntryTime"].le(1)].copy()
    event_or_competing_exit_by_60 = d["EventType"].ne(0) & d["DurationTime"].le(HORIZON)
    observed_through_60 = d["DurationTime"].ge(HORIZON)
    d["KnownFiveYearOutcome"] = event_or_competing_exit_by_60 | observed_through_60
    d["PaidOffWithinFiveYears"] = (
        d["EventType"].eq(1) & d["DurationTime"].le(HORIZON)
    ).astype(int)
    return d


def main():
    for p in [METRICS_OUT, PREDICTIONS_OUT, CALIBRATION_OUT]:
        if p.exists():
            raise FileExistsError(f"Will not overwrite existing output: {p}")
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)
    data = prepare(pd.read_csv(INPUT, low_memory=False))
    known = data.loc[data["KnownFiveYearOutcome"]].copy()
    train = known.loc[known["OriginationVintage"].astype(str).isin(["2015", "2016", "2017", "2018", "2019"])].copy()
    test = known.loc[known["OriginationVintage"].astype(str).eq("2020")].copy()
    if train.empty or test.empty:
        raise ValueError("Training or held-out 2020 cohort is empty")

    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", drop="first")),
        ]), CATEGORICAL),
    ])
    model = Pipeline([
        ("prepare", preprocess),
        ("logistic", LogisticRegression(max_iter=2000, solver="lbfgs")),
    ])
    X_train, y_train = train[NUMERIC + CATEGORICAL], train["PaidOffWithinFiveYears"]
    X_test, y_test = test[NUMERIC + CATEGORICAL], test["PaidOffWithinFiveYears"]
    model.fit(X_train, y_train)
    predicted = model.predict_proba(X_test)[:, 1]
    baseline = float(y_train.mean())

    metrics = pd.DataFrame([{
        "TrainingYears": "2015-2019",
        "TestYear": "2020",
        "TrainingN": len(train),
        "TrainingPayoffRate": baseline,
        "TestN": len(test),
        "TestPayoffsWithin60Months": int(y_test.sum()),
        "TestObservedPayoffRate": float(y_test.mean()),
        "TestUnknownCensoredBefore60MonthsExcluded": int((data["OriginationVintage"].astype(str).eq("2020") & ~data["KnownFiveYearOutcome"]).sum()),
        "HeldOutROC_AUC": float(roc_auc_score(y_test, predicted)),
        "HeldOutAveragePrecision": float(average_precision_score(y_test, predicted)),
        "HeldOutBrierScore": float(brier_score_loss(y_test, predicted)),
        "BaselineBrierScore_TrainRateOnly": float(brier_score_loss(y_test, [baseline] * len(y_test))),
        "HeldOutLogLoss": float(log_loss(y_test, predicted)),
        "MeanPredictedPayoffProbability": float(predicted.mean()),
        "PredictionThreshold": 0.5,
    }])
    metrics.to_csv(METRICS_OUT, index=False)
    predictions = pd.DataFrame({
        "Loan Sequence Number": test["Loan Sequence Number"].astype(str).values,
        "OriginationVintage": test["OriginationVintage"].astype(str).values,
        "PaidOffWithinFiveYears": y_test.values,
        "PredictedPayoffProbability": predicted,
    })
    predictions.to_csv(PREDICTIONS_OUT, index=False)
    test_cal = test[["PaidOffWithinFiveYears"]].copy()
    test_cal["PredictedPayoffProbability"] = predicted
    test_cal["PredictionDecile"] = pd.qcut(
        test_cal["PredictedPayoffProbability"], q=10, labels=False, duplicates="drop"
    ) + 1
    calibration = test_cal.groupby("PredictionDecile", as_index=False).agg(
        Loans=("PaidOffWithinFiveYears", "size"),
        MeanPredictedProbability=("PredictedPayoffProbability", "mean"),
        ObservedPayoffShare=("PaidOffWithinFiveYears", "mean"),
    )
    calibration.to_csv(CALIBRATION_OUT, index=False)
    print("Held-out five-year prediction check")
    print(metrics.to_string(index=False))
    print("\nCalibration by prediction decile")
    print(calibration.to_string(index=False))
    print("\nSaved:")
    for p in [METRICS_OUT, PREDICTIONS_OUT, CALIBRATION_OUT]:
        print(p)


if __name__ == "__main__":
    main()
