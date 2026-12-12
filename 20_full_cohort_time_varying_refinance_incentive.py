"""Full-cohort, memory-conscious time-varying Cox model.

This script reproduces the Efron-tied, vintage-stratified CoxTimeVaryingFitter
partial likelihood used in script 13, while processing Freddie Mac performance
records in chunks and keeping the resulting design matrix in a temporary
memory-mapped file. The risk sets are grouped by vintage and loan age month.

It validates the grouped calculation against lifelines on the saved-size
sample before fitting all eligible loans. All outputs are new files and the
script refuses to overwrite them.
"""

from __future__ import annotations

import importlib.util
import math
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm


PROJECT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT / "Sample Data"
OUTPUT = DATA_ROOT / "analysis_outputs"
COHORT_PATH = OUTPUT / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
PMMS_PATH = OUTPUT / "PMMS_history.csv"
SAMPLE_RESULT_PATH = OUTPUT / "2015_2020_time_varying_refinance_incentive_model.csv"
YEARS = tuple(range(2015, 2021))
HORIZON = 60
CHUNK_SIZE = 150_000
CAPACITY_PER_VINTAGE_MONTH = 50_000

RESULT_PATH = OUTPUT / "2015_2020_time_varying_refinance_incentive_model_full_cohort.csv"
IDS_PATH = OUTPUT / "2015_2020_time_varying_model_full_cohort_ids.csv"
VALIDATION_PATH = OUTPUT / "2015_2020_time_varying_model_sample_validation.csv"
MARKET_PATH = OUTPUT / "PMMS_monthly_30yr_rates_full_cohort.csv"

COHORT_USECOLS = [
    "Loan Sequence Number", "OriginationVintage", "_FirstPaymentIndex",
    "TerminationMonth", "EventType", "Original LTV", "Credit Score",
    "Original Interest Rate", "Original Loan Term", "HARP Indicator",
    "Occupancy Status", "Loan Purpose",
]
PERF_NAMES = ["Loan Sequence Number", "Monthly Reporting Period", "Zero Balance Code"]
BASE_NAMES = [
    "LTV10", "CreditScore50", "Q('Original Interest Rate')", "Term60",
    "C(Q('HARP Indicator'))[T.Y]", "C(Q('Occupancy Status'))[T.P]",
    "C(Q('Occupancy Status'))[T.S]", "C(Q('Loan Purpose'))[T.N]",
    "C(Q('Loan Purpose'))[T.P]",
]
FULL_NAMES = BASE_NAMES + ["RefiIncentive"]


def month_index(values: pd.Series) -> pd.Series:
    value = values.astype("string").str.strip()
    year = pd.to_numeric(value.str[:4], errors="coerce")
    month = pd.to_numeric(value.str[4:6], errors="coerce")
    return year * 12 + month


def load_market():
    rates = pd.read_csv(PMMS_PATH)
    rates["date"] = pd.to_datetime(rates["date"], errors="coerce")
    rates["pmms30"] = pd.to_numeric(rates["pmms30"], errors="coerce")
    rates = rates.dropna(subset=["date", "pmms30"]).copy()
    rates["CalendarMonth"] = rates["date"].dt.year * 12 + rates["date"].dt.month
    monthly = rates.groupby("CalendarMonth", as_index=False).agg(
        MarketRate30YearPercent=("pmms30", "mean"),
        WeeklyObservations=("pmms30", "size"),
    )
    if monthly.empty or monthly["CalendarMonth"].min() > 2015 * 12 + 1:
        raise ValueError("PMMS data does not cover the start of the analysis period.")
    return monthly


def numeric_cohort():
    data = pd.read_csv(COHORT_PATH, usecols=COHORT_USECOLS, low_memory=False)
    data["Loan Sequence Number"] = data["Loan Sequence Number"].astype(str).str.strip()
    for col in [
        "OriginationVintage", "_FirstPaymentIndex", "TerminationMonth", "EventType",
        "Original LTV", "Credit Score", "Original Interest Rate", "Original Loan Term",
    ]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["Credit Score"] = data["Credit Score"].replace(9999, np.nan)
    data["_end"] = data["TerminationMonth"].fillna(HORIZON - 1).clip(upper=HORIZON - 1)
    data["EventType"] = data["EventType"].fillna(0).astype(int)
    for col in ["HARP Indicator", "Occupancy Status", "Loan Purpose"]:
        data[col] = data[col].astype("string").str.strip()
    required = [
        "OriginationVintage", "_FirstPaymentIndex", "Original LTV", "Credit Score",
        "Original Interest Rate", "Original Loan Term", "HARP Indicator",
        "Occupancy Status", "Loan Purpose",
    ]
    before = len(data)
    data = data.dropna(subset=required).copy()
    if data["Loan Sequence Number"].duplicated().any():
        raise ValueError("The pooled cohort contains duplicate loan sequence numbers.")
    data["OriginationVintage"] = data["OriginationVintage"].astype(int)
    for col in ["HARP Indicator", "Occupancy Status", "Loan Purpose"]:
        data[col] = data[col].astype(str)
    print(f"Cohort loans with complete model predictors: {len(data):,} of {before:,}.", flush=True)
    return data, before - len(data)


def feature_matrix(data: pd.DataFrame, refi=None) -> np.ndarray:
    x = np.column_stack([
        data["Original LTV"].to_numpy(dtype=np.float64) / 10.0,
        data["Credit Score"].to_numpy(dtype=np.float64) / 50.0,
        data["Original Interest Rate"].to_numpy(dtype=np.float64),
        data["Original Loan Term"].to_numpy(dtype=np.float64) / 60.0,
        (data["HARP Indicator"].to_numpy() == "Y").astype(np.float64),
        (data["Occupancy Status"].to_numpy() == "P").astype(np.float64),
        (data["Occupancy Status"].to_numpy() == "S").astype(np.float64),
        (data["Loan Purpose"].to_numpy() == "N").astype(np.float64),
        (data["Loan Purpose"].to_numpy() == "P").astype(np.float64),
    ])
    if refi is not None:
        x = np.column_stack([x, np.asarray(refi, dtype=np.float64)])
    return x


def group_bounds(vintage, month):
    return [(int(v), int(m)) for v in np.unique(vintage) for m in np.unique(month[vintage == v])]


def grouped_score_hessian(groups, beta):
    p = len(beta)
    score = np.zeros(p, dtype=np.float64)
    hessian = np.zeros((p, p), dtype=np.float64)
    log_likelihood = 0.0
    event_total = 0
    for x, event in groups:
        d = int(np.sum(event))
        if d == 0:
            continue
        event_total += d
        eta = x @ beta
        shift = float(np.max(eta))
        phi = np.exp(eta - shift)
        risk0 = float(phi.sum())
        risk1 = x.T @ phi
        risk2 = x.T @ (phi[:, None] * x)
        xe = x[event]
        tie_phi = phi[event]
        tie0 = float(tie_phi.sum())
        tie1 = xe.T @ tie_phi
        tie2 = xe.T @ (tie_phi[:, None] * xe)
        event_x_sum = xe.sum(axis=0)

        if d > 1:
            fraction = np.arange(d, dtype=np.float64) / d
            denom = risk0 - fraction * tie0
            numer = risk1[None, :] - fraction[:, None] * tie1[None, :]
            means = numer / denom[:, None]
            second = (
                risk2[None, :, :] - fraction[:, None, None] * tie2[None, :, :]
            ) / denom[:, None, None]
            hessian += means.T @ means - second.sum(axis=0)
            score += event_x_sum - means.sum(axis=0)
            log_likelihood += float(event_x_sum @ beta - np.log(denom).sum() - d * shift)
        else:
            denom = risk0
            mean = risk1 / denom
            hessian += np.outer(mean, mean) - risk2 / denom
            score += event_x_sum - mean
            log_likelihood += float(event_x_sum @ beta - math.log(denom) - shift)
    return hessian, score, log_likelihood, event_total


def optimize_cox(group_factory, labels, means, scales, model_name):
    p = len(labels)
    beta_std = np.zeros(p, dtype=np.float64)
    step = 1.0
    converged = False
    for iteration in range(1, 51):
        hessian, score, ll, event_total = grouped_score_hessian(group_factory(means, scales), beta_std)
        try:
            direction = np.linalg.solve(-hessian, score)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f"{model_name}: Cox information matrix is singular.") from exc
        norm_delta = float(np.linalg.norm(direction))
        candidate_step = step
        while candidate_step > 1e-5:
            candidate = beta_std + candidate_step * direction
            _, _, candidate_ll, _ = grouped_score_hessian(group_factory(means, scales), candidate)
            if candidate_ll >= ll - 1e-9:
                break
            candidate_step *= 0.5
        if candidate_step <= 1e-5:
            raise RuntimeError(f"{model_name}: line search did not find an improving step.")
        beta_std = candidate
        print(f"{model_name}: iteration {iteration}, log partial likelihood {candidate_ll:.3f}, step norm {norm_delta:.3g}.", flush=True)
        step = min(1.0, candidate_step * 1.5)
        if norm_delta * candidate_step < 1e-7:
            converged = True
            break
    if not converged:
        raise RuntimeError(f"{model_name}: did not converge within 50 Newton iterations.")

    hessian, score, ll, event_total = grouped_score_hessian(group_factory(means, scales), beta_std)
    information = -hessian
    covariance_std = np.linalg.inv(information)
    beta = beta_std / scales
    covariance = covariance_std / np.outer(scales, scales)
    se = np.sqrt(np.diag(covariance))
    z = beta / se
    pvalues = 2 * norm.sf(np.abs(z))
    return {
        "labels": labels, "coef": beta, "se": se, "z": z, "p": pvalues,
        "ll": ll, "events": event_total, "iterations": iteration,
    }


def sample_groups(panel: pd.DataFrame, with_refi: bool):
    x = feature_matrix(panel, panel["RefiIncentive"] if with_refi else None)
    vintage = panel["OriginationVintage"].to_numpy(dtype=int)
    month = panel["Month"].to_numpy(dtype=int)
    event = panel["Event"].to_numpy(dtype=bool)
    means = x.mean(axis=0)
    scales = x.std(axis=0)
    scales[scales == 0] = 1.0

    def factory(center, scale):
        for v in np.unique(vintage):
            for m in np.unique(month[vintage == v]):
                ix = (vintage == v) & (month == m)
                yield ((x[ix] - center) / scale, event[ix])

    return factory, means, scales, x.shape[0]


def sample_validation():
    from lifelines import CoxTimeVaryingFitter

    module_path = PROJECT / "13_time_varying_refinance_incentive.py"
    spec = importlib.util.spec_from_file_location("sample_time_varying_model", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    cohort = pd.read_csv(COHORT_PATH, low_memory=False)
    sampled = module.draw_sample(cohort)
    market = load_market()
    panel = module.build_month_panel(sampled, market)
    need = ["Loan Sequence Number", "start", "stop", "Event", "OriginationVintage",
            "LTV10", "CreditScore50", "Original Interest Rate", "Term60",
            "HARP Indicator", "Occupancy Status", "Loan Purpose", "RefiIncentive"]
    panel = panel.dropna(subset=need).copy()
    custom = []
    for include_refi in [False, True]:
        labels = FULL_NAMES if include_refi else BASE_NAMES
        factory, means, scales, _ = sample_groups(panel, include_refi)
        fit = optimize_cox(factory, labels, means, scales, "Sample custom Cox with refi" if include_refi else "Sample custom Cox base")
        custom.append(fit)

    baseline_formula = module.BASE_FORMULA
    lifelines_fits = []
    for include_refi in [False, True]:
        fitter = CoxTimeVaryingFitter()
        formula = baseline_formula + (" + RefiIncentive" if include_refi else "")
        cols = need if include_refi else need[:-1]
        fitter.fit(panel[cols], id_col="Loan Sequence Number", start_col="start",
                   stop_col="stop", event_col="Event", strata=["OriginationVintage"],
                   formula=formula, show_progress=False)
        lifelines_fits.append(fitter)

    rows = []
    for model_i, model_name in enumerate(["Origination features only", "Origination features plus refinance incentive"]):
        custom_fit, reference_fit = custom[model_i], lifelines_fits[model_i]
        summary = reference_fit.summary
        for label, coef, se in zip(custom_fit["labels"], custom_fit["coef"], custom_fit["se"]):
            reference = float(summary.loc[label, "coef"])
            reference_se = float(summary.loc[label, "se(coef)"])
            rows.append({"Model": model_name, "Predictor": label,
                         "MemoryEfficientCoef": coef, "LifelinesCoef": reference,
                         "AbsoluteCoefDifference": abs(coef - reference),
                         "MemoryEfficientSE": se, "LifelinesSE": reference_se,
                         "AbsoluteSEDifference": abs(se - reference_se),
                         "MemoryEfficientLogLikelihood": custom_fit["ll"],
                         "LifelinesLogLikelihood": reference_fit.log_likelihood_})
    validation = pd.DataFrame(rows)
    coef_max = validation["AbsoluteCoefDifference"].max()
    se_max = validation["AbsoluteSEDifference"].max()
    ll_max = (validation["MemoryEfficientLogLikelihood"] - validation["LifelinesLogLikelihood"]).abs().max()
    print(f"Sample validation max |coef difference|={coef_max:.3g}; max |SE difference|={se_max:.3g}; max |log-likelihood difference|={ll_max:.3g}.", flush=True)
    if coef_max > 2e-4 or se_max > 2e-4 or ll_max > 1e-3:
        raise RuntimeError("Memory-efficient Cox validation did not match lifelines closely enough.")
    result0, result1 = custom
    lr = max(0.0, 2 * (result1["ll"] - result0["ll"]))
    print(f"Sample RefiIncentive HR={math.exp(result1['coef'][-1]):.6f}; previous saved HR=1.818316; incremental LR={lr:.3f}.", flush=True)
    return validation, market


def prepare_full_design(data, market, temp_dir):
    vintages = tuple(sorted(set(YEARS)))
    vintage_index = {year: i for i, year in enumerate(vintages)}
    id_to_row = {seq: i for i, seq in enumerate(data["Loan Sequence Number"].tolist())}
    seqs = data["Loan Sequence Number"].to_numpy()
    orig_vintage = data["OriginationVintage"].to_numpy(dtype=np.int16)
    first_pay = data["_FirstPaymentIndex"].to_numpy(dtype=np.float64)
    end_month = data["_end"].to_numpy(dtype=np.float64)
    event_type = data["EventType"].to_numpy(dtype=np.int8)
    static_x = feature_matrix(data).astype(np.float32)
    rate_by_month = dict(zip(market["CalendarMonth"].astype(int), market["MarketRate30YearPercent"].astype(float)))

    x_path = Path(temp_dir) / "design.dat"
    e_path = Path(temp_dir) / "events.dat"
    x_map = np.memmap(x_path, mode="w+", dtype=np.float32,
                      shape=(len(vintages), HORIZON, CAPACITY_PER_VINTAGE_MONTH, len(FULL_NAMES)))
    e_map = np.memmap(e_path, mode="w+", dtype=np.uint8,
                      shape=(len(vintages), HORIZON, CAPACITY_PER_VINTAGE_MONTH))
    counts = np.zeros((len(vintages), HORIZON), dtype=np.int32)

    for year in YEARS:
        perf_path = DATA_ROOT / f"sample_{year}" / f"sample_perf_{year}.txt"
        if not perf_path.exists():
            raise FileNotFoundError(perf_path)
        print(f"Streaming performance records for {year}.", flush=True)
        reader = pd.read_csv(perf_path, sep="|", header=None, names=PERF_NAMES,
                             usecols=[0, 1, 8], dtype=str, keep_default_na=False,
                             chunksize=CHUNK_SIZE, low_memory=False)
        for chunk_number, chunk in enumerate(reader, start=1):
            chunk["Loan Sequence Number"] = chunk["Loan Sequence Number"].str.strip()
            row_codes = chunk["Loan Sequence Number"].map(id_to_row)
            keep = row_codes.notna().to_numpy()
            if not keep.any():
                if chunk_number % 10 == 0:
                    print(f"{year}: scanned {chunk_number} chunks; no cohort matches in recent chunks.", flush=True)
                continue
            chunk = chunk.loc[keep].copy()
            codes = row_codes.loc[keep].to_numpy(dtype=np.int32)
            cal_month = pd.to_numeric(month_index(chunk["Monthly Reporting Period"]), errors="coerce").to_numpy()
            months = cal_month - first_pay[codes]
            valid = np.isfinite(months) & (months >= 0) & (months < HORIZON) & (months <= end_month[codes])
            if not valid.any():
                continue
            chunk = chunk.loc[valid].copy()
            codes = codes[valid]
            months = months[valid].astype(np.int16)
            cal_month = cal_month[valid].astype(np.int32)
            zero_code = chunk["Zero Balance Code"].astype(str).str.strip().to_numpy()
            evt = ((zero_code == "01") & (months == end_month[codes]) & (event_type[codes] == 1)).astype(np.uint8)
            market_rate = np.array([rate_by_month.get(int(m), np.nan) for m in cal_month], dtype=np.float32)
            if np.isnan(market_rate).any():
                raise ValueError("A loan-month record has no matching monthly PMMS rate.")
            x_chunk = np.empty((len(codes), len(FULL_NAMES)), dtype=np.float32)
            x_chunk[:, :len(BASE_NAMES)] = static_x[codes]
            x_chunk[:, -1] = static_x[codes, 2] - market_rate
            vint = orig_vintage[codes]
            for v in np.unique(vint):
                vi = vintage_index[int(v)]
                vmask = vint == v
                for month in np.unique(months[vmask]):
                    take = np.flatnonzero(vmask & (months == month))
                    start = int(counts[vi, month])
                    stop = start + len(take)
                    if stop > CAPACITY_PER_VINTAGE_MONTH:
                        raise ValueError(f"More than {CAPACITY_PER_VINTAGE_MONTH:,} records in vintage {v}, month {month}.")
                    x_map[vi, month, start:stop] = x_chunk[take]
                    e_map[vi, month, start:stop] = evt[take]
                    counts[vi, month] = stop
            if chunk_number % 10 == 0:
                print(f"{year}: scanned {chunk_number} chunks; stored {int(counts.sum()):,} loan-month rows so far.", flush=True)
        print(f"{year}: finished; stored {int(counts.sum()):,} loan-month rows cumulative.", flush=True)
    x_map.flush()
    e_map.flush()
    return x_map, e_map, counts, vintages, x_path, e_path


def full_group_factory(x_map, e_map, counts, vintages, columns):
    def factory(center, scale):
        for vi, year in enumerate(vintages):
            for month in range(HORIZON):
                n = int(counts[vi, month])
                if n == 0:
                    continue
                x = np.asarray(x_map[vi, month, :n, :columns], dtype=np.float64)
                event = np.asarray(e_map[vi, month, :n], dtype=bool)
                yield ((x - center) / scale, event)
    return factory


def memmap_mean_std(x_map, counts, vintages, columns):
    total = 0
    sums = np.zeros(columns, dtype=np.float64)
    sums2 = np.zeros(columns, dtype=np.float64)
    for vi, _ in enumerate(vintages):
        for month in range(HORIZON):
            n = int(counts[vi, month])
            if n == 0:
                continue
            x = np.asarray(x_map[vi, month, :n, :columns], dtype=np.float64)
            sums += x.sum(axis=0)
            sums2 += np.square(x).sum(axis=0)
            total += n
    mean = sums / total
    variance = np.maximum(sums2 / total - mean**2, 0)
    scale = np.sqrt(variance)
    scale[scale == 0] = 1.0
    return mean, scale, total


def model_rows(fit, model_name, loan_count, row_count):
    rows = []
    for name, coef, se, z, p in zip(fit["labels"], fit["coef"], fit["se"], fit["z"], fit["p"]):
        rows.append({
            "Model": model_name, "Predictor": name, "coef": coef,
            "exp(coef)": math.exp(coef), "se(coef)": se,
            "coef lower 95%": coef - 1.96 * se, "coef upper 95%": coef + 1.96 * se,
            "exp(coef) lower 95%": math.exp(coef - 1.96 * se),
            "exp(coef) upper 95%": math.exp(coef + 1.96 * se),
            "z": z, "p": p, "Loans": loan_count, "LoanMonthRows": row_count,
            "VoluntaryPayoffs": fit["events"], "NewtonIterations": fit["iterations"],
            "MinusLog10P": -(math.log(2.0) + float(norm.logsf(abs(z)))) / math.log(10.0),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true",
                        help="reproduce the sample model and compare it with lifelines, without processing the full cohort")
    args = parser.parse_args()
    if args.validate_only:
        validation, _ = sample_validation()
        print(f"Sample-only validation passed for {len(validation):,} coefficient/SE comparisons.", flush=True)
        return
    outputs = [RESULT_PATH, IDS_PATH, VALIDATION_PATH, MARKET_PATH]
    existing = [p for p in outputs if p.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing outputs: " + ", ".join(map(str, existing)))
    for required in [COHORT_PATH, PMMS_PATH, SAMPLE_RESULT_PATH]:
        if not required.exists():
            raise FileNotFoundError(required)

    validation, market = sample_validation()
    data, excluded = numeric_cohort()
    with tempfile.TemporaryDirectory(prefix="_full_cohort_cox_", dir=OUTPUT) as temp_dir:
        x_map, e_map, counts, vintages, x_path, e_path = prepare_full_design(data, market, temp_dir)
        row_count = int(counts.sum())
        if row_count <= 0:
            raise ValueError("No loan-month records were collected for the full cohort.")
        means0, scales0, counted = memmap_mean_std(x_map, counts, vintages, len(BASE_NAMES))
        means1, scales1, counted1 = memmap_mean_std(x_map, counts, vintages, len(FULL_NAMES))
        if counted != row_count or counted1 != row_count:
            raise ValueError("Internal loan-month row count mismatch.")
        factory0 = full_group_factory(x_map, e_map, counts, vintages, len(BASE_NAMES))
        factory1 = full_group_factory(x_map, e_map, counts, vintages, len(FULL_NAMES))
        fit0 = optimize_cox(factory0, BASE_NAMES, means0, scales0, "Full cohort base model")
        fit1 = optimize_cox(factory1, FULL_NAMES, means1, scales1, "Full cohort plus refinance incentive")
        loans = len(data)
        rows = model_rows(fit0, "Origination features only", loans, row_count)
        rows += model_rows(fit1, "Origination features plus time-varying refinance incentive", loans, row_count)
        results = pd.DataFrame(rows)
        lr = max(0.0, 2 * (fit1["ll"] - fit0["ll"]))
        lr_p = float(chi2.sf(lr, df=1))
        results["IncrementalRefi_LRStatistic"] = np.nan
        results["IncrementalRefi_LRPValue"] = np.nan
        mask = results["Predictor"].eq("RefiIncentive")
        results.loc[mask, "IncrementalRefi_LRStatistic"] = lr
        results.loc[mask, "IncrementalRefi_LRPValue"] = lr_p
        results.loc[mask, "IncrementalRefi_MinusLog10P"] = -float(chi2.logsf(lr, df=1)) / math.log(10.0)
        results["IncrementalRefi_MinusLog10P"] = results["IncrementalRefi_MinusLog10P"].fillna(np.nan)
        results["BaseModelLogLikelihood"] = fit0["ll"]
        results["RefiModelLogLikelihood"] = fit1["ll"]
        results["CohortLoansExcludedForMissingPredictors"] = excluded
        results.to_csv(RESULT_PATH, index=False)
        data[["Loan Sequence Number", "OriginationVintage"]].to_csv(IDS_PATH, index=False)
        validation.to_csv(VALIDATION_PATH, index=False)
        market.to_csv(MARKET_PATH, index=False)
        print("\nFull-cohort model summary:")
        print(results.loc[results["Predictor"].eq("RefiIncentive"), [
            "coef", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%",
            "p", "IncrementalRefi_LRStatistic", "IncrementalRefi_LRPValue",
            "Loans", "LoanMonthRows", "VoluntaryPayoffs",
        ]].to_string(index=False))
        print("\nCreated new outputs:")
        for path in outputs:
            print(path)
        # Explicitly close Windows memory maps before TemporaryDirectory cleanup.
        del factory0, factory1
        x_map.flush()
        e_map.flush()
        x_map._mmap.close()
        e_map._mmap.close()


if __name__ == "__main__":
    main()
