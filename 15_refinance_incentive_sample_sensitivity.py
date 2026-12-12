"""Check the refinance-incentive Cox estimate in three fresh samples.

Draws three non-overlapping 3,000-loan samples per vintage, excluding all
loans used in the first refinance-incentive model. Fits the same stratified
five-year time-varying Cox comparison in each sample. Creates new files only.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter
from scipy.stats import chi2


PROJECT = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project")
OUTPUT = PROJECT / "Sample Data" / "analysis_outputs"
SCRIPT_13 = PROJECT / "13_time_varying_refinance_incentive.py"
COHORT = OUTPUT / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
ORIGINAL_SAMPLE = OUTPUT / "2015_2020_time_varying_model_sample_ids.csv"
RESULT = OUTPUT / "2015_2020_time_varying_refi_sample_sensitivity.csv"
SAMPLE_IDS = OUTPUT / "2015_2020_time_varying_refi_sensitivity_sample_ids.csv"
SAMPLE_PER_VINTAGE = 3000
REPLICATES = 3
SEED = 20261221
BASE_FORMULA = (
    "LTV10 + CreditScore50 + Q('Original Interest Rate') + Term60 + "
    "C(Q('HARP Indicator')) + C(Q('Occupancy Status')) + C(Q('Loan Purpose'))"
)
WITH_REFI_FORMULA = BASE_FORMULA + " + RefiIncentive"
REQUIRED = [
    "Loan Sequence Number", "start", "stop", "Event", "OriginationVintage",
    "LTV10", "CreditScore50", "Original Interest Rate", "Term60",
    "HARP Indicator", "Occupancy Status", "Loan Purpose", "RefiIncentive",
]


def load_builder():
    spec = spec_from_file_location("refi_model_script_13", SCRIPT_13)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load monthly-panel builder: {SCRIPT_13}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def draw_fresh_samples(cohort, prior_ids):
    all_replicates = []
    for year, group in cohort.groupby("OriginationVintage", sort=True):
        available = group.loc[~group["Loan Sequence Number"].astype(str).isin(prior_ids)].copy()
        need = SAMPLE_PER_VINTAGE * REPLICATES
        if len(available) < need:
            raise ValueError(f"Only {len(available):,} unused loans remain in vintage {year}.")
        selected = available.sample(n=need, random_state=SEED + int(year))
        for replicate, chunk in enumerate(np.array_split(selected, REPLICATES), start=1):
            part = chunk.copy()
            part["SensitivityReplicate"] = replicate
            all_replicates.append(part)
        print(f"{year}: selected {need:,} unused loans for three sensitivity samples", flush=True)
    return pd.concat(all_replicates, ignore_index=True)


def fit_replicate(panel, replicate):
    part = panel.loc[panel["SensitivityReplicate"].eq(replicate)].dropna(subset=REQUIRED).copy()
    n_loans = part["Loan Sequence Number"].nunique()
    events = int(part["Event"].sum())
    if not n_loans or not events:
        raise ValueError(f"Replicate {replicate} has no usable loans or payoff events.")
    base = CoxTimeVaryingFitter()
    added = CoxTimeVaryingFitter()
    without_refi = part[REQUIRED[:-1]].copy()
    base.fit(without_refi, id_col="Loan Sequence Number", start_col="start", stop_col="stop",
             event_col="Event", strata=["OriginationVintage"], formula=BASE_FORMULA)
    added.fit(part[REQUIRED], id_col="Loan Sequence Number", start_col="start", stop_col="stop",
              event_col="Event", strata=["OriginationVintage"], formula=WITH_REFI_FORMULA)
    coef = added.summary.loc["RefiIncentive"]
    lr_stat = max(0.0, 2 * (added.log_likelihood_ - base.log_likelihood_))
    return {
        "SensitivitySample": replicate,
        "Loans": n_loans,
        "LoanMonthRows": len(part),
        "VoluntaryPayoffs": events,
        "RefiIncentiveCoef": coef["coef"],
        "HazardRatioPer1PercentagePoint": coef["exp(coef)"],
        "CI95Lower": coef["exp(coef) lower 95%"],
        "CI95Upper": coef["exp(coef) upper 95%"],
        "PValue": coef["p"],
        "LRStatistic": lr_stat,
        "LRPValue": chi2.sf(lr_stat, df=1),
        "PartialLogLikelihoodWithoutRefi": base.log_likelihood_,
        "PartialLogLikelihoodWithRefi": added.log_likelihood_,
    }


def main():
    for path in [RESULT, SAMPLE_IDS]:
        if path.exists():
            raise FileExistsError(f"Will not overwrite existing output: {path}")
    for path in [COHORT, ORIGINAL_SAMPLE]:
        if not path.exists():
            raise FileNotFoundError(path)

    builder = load_builder()
    cohort = pd.read_csv(COHORT, low_memory=False)
    original = pd.read_csv(ORIGINAL_SAMPLE, usecols=["Loan Sequence Number"])
    prior_ids = set(original["Loan Sequence Number"].astype(str))
    sample = draw_fresh_samples(cohort, prior_ids)
    market = builder.load_monthly_market_rate()
    panel = builder.build_month_panel(sample, market)
    replicate_map = sample.set_index("Loan Sequence Number")["SensitivityReplicate"]
    panel["SensitivityReplicate"] = panel["Loan Sequence Number"].map(replicate_map)

    results = []
    for replicate in range(1, REPLICATES + 1):
        result = fit_replicate(panel, replicate)
        results.append(result)
        print(
            f"Sample {replicate}: n={result['Loans']:,}, events={result['VoluntaryPayoffs']:,}, "
            f"HR={result['HazardRatioPer1PercentagePoint']:.3f} "
            f"[{result['CI95Lower']:.3f}, {result['CI95Upper']:.3f}]",
            flush=True,
        )

    sample_id_frame = sample[["Loan Sequence Number", "OriginationVintage", "SensitivityReplicate"]]
    pd.DataFrame(results).to_csv(RESULT, index=False)
    sample_id_frame.to_csv(SAMPLE_IDS, index=False)
    print("\nSensitivity estimates:")
    print(pd.DataFrame(results).to_string(index=False))
    print(RESULT)
    print(SAMPLE_IDS)


if __name__ == "__main__":
    main()
