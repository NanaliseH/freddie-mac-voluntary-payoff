"""Walk-forward validation for the five-year payoff classifier.

For each test vintage (2018, 2019, 2020), train only on earlier vintages.
Use core origination predictors and exclude first-month-ineligible or
right-censored-before-60-month outcomes from that split.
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
METRICS_OUT = BASE / "2015_2020_rolling_origin_prediction_metrics.csv"
PREDICTIONS_OUT = BASE / "2015_2020_rolling_origin_predictions.csv"
CALIBRATION_OUT = BASE / "2015_2020_rolling_origin_calibration.csv"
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
    d = d.loc[d["EntryTime"].le(1)].copy()
    known_exit_by_60 = d["EventType"].ne(0) & d["DurationTime"].le(HORIZON)
    observed_through_60 = d["DurationTime"].ge(HORIZON)
    d["KnownFiveYearOutcome"] = known_exit_by_60 | observed_through_60
    d["PaidOffWithinFiveYears"] = (
        d["EventType"].eq(1) & d["DurationTime"].le(HORIZON)
    ).astype(int)
    d["OriginationVintage"] = d["OriginationVintage"].astype(str)
    return d


def make_model():
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), NUMERIC),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                   ("encode", OneHotEncoder(handle_unknown="ignore", drop="first"))]), CATEGORICAL),
    ])
    return Pipeline([("prepare", prep),
                     ("logistic", LogisticRegression(max_iter=2000, solver="lbfgs"))])


def main():
    for p in [METRICS_OUT, PREDICTIONS_OUT, CALIBRATION_OUT]:
        if p.exists():
            raise FileExistsError(f"Will not overwrite existing output: {p}")
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)
    d = prepare(pd.read_csv(INPUT, low_memory=False))
    results, predictions_all, calibration_all = [], [], []
    for test_year in ["2018", "2019", "2020"]:
        known = d.loc[d["KnownFiveYearOutcome"]]
        train = known.loc[known["OriginationVintage"].lt(test_year)].copy()
        test = known.loc[known["OriginationVintage"].eq(test_year)].copy()
        if train.empty or test.empty:
            raise ValueError(f"Empty train or test split for {test_year}")
        model = make_model()
        model.fit(train[NUMERIC + CATEGORICAL], train["PaidOffWithinFiveYears"])
        probability = model.predict_proba(test[NUMERIC + CATEGORICAL])[:, 1]
        y = test["PaidOffWithinFiveYears"].astype(int)
        train_rate = float(train["PaidOffWithinFiveYears"].mean())
        results.append({
            "TrainingYears": f"2015-{int(test_year)-1}",
            "TestYear": test_year,
            "TrainingN": len(train),
            "TrainingPayoffRate": train_rate,
            "TestN": len(test),
            "TestPayoffsWithin60Months": int(y.sum()),
            "TestObservedPayoffRate": float(y.mean()),
            "TestUnknownCensoredBefore60MonthsExcluded": int(
                (d["OriginationVintage"].eq(test_year) & ~d["KnownFiveYearOutcome"]).sum()
            ),
            "HeldOutROC_AUC": float(roc_auc_score(y, probability)),
            "HeldOutAveragePrecision": float(average_precision_score(y, probability)),
            "HeldOutBrierScore": float(brier_score_loss(y, probability)),
            "BaselineBrierScore_TrainRateOnly": float(brier_score_loss(y, [train_rate] * len(y))),
            "HeldOutLogLoss": float(log_loss(y, probability)),
            "MeanPredictedPayoffProbability": float(probability.mean()),
        })
        part = pd.DataFrame({
            "TestYear": test_year,
            "Loan Sequence Number": test["Loan Sequence Number"].astype(str).values,
            "PaidOffWithinFiveYears": y.values,
            "PredictedPayoffProbability": probability,
        })
        predictions_all.append(part)
        part["PredictionDecile"] = pd.qcut(part["PredictedPayoffProbability"], q=10,
                                            labels=False, duplicates="drop") + 1
        calibration_all.append(part.groupby(["TestYear", "PredictionDecile"], as_index=False).agg(
            Loans=("PaidOffWithinFiveYears", "size"),
            MeanPredictedProbability=("PredictedPayoffProbability", "mean"),
            ObservedPayoffShare=("PaidOffWithinFiveYears", "mean"),
        ))
        print(f"Test {test_year}: train n={len(train):,}, test n={len(test):,}, "
              f"AUC={roc_auc_score(y, probability):.3f}, Brier={brier_score_loss(y, probability):.3f}", flush=True)
    pd.DataFrame(results).to_csv(METRICS_OUT, index=False)
    pd.concat(predictions_all, ignore_index=True).to_csv(PREDICTIONS_OUT, index=False)
    pd.concat(calibration_all, ignore_index=True).to_csv(CALIBRATION_OUT, index=False)
    print("\nWalk-forward metrics")
    print(pd.DataFrame(results).to_string(index=False))
    print("\nSaved:")
    for p in [METRICS_OUT, PREDICTIONS_OUT, CALIBRATION_OUT]:
        print(p)


if __name__ == "__main__":
    main()
