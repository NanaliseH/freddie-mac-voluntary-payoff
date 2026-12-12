"""Compare a linear and flexible refinance-incentive term in the sampled Cox model.

This is a sensitivity check on the same reproducible 3,000-loan-per-vintage
sample used in script 13. It does not replace the primary model. The spline
model tests whether a constant per-point association is too restrictive.

By default, output files are written to the project's analysis_outputs folder.
Pass --output-dir to use another folder. Existing output files are never
overwritten.
"""

from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter
from patsy import dmatrix
from scipy.stats import chi2


PROJECT = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project")
SCRIPT_13 = PROJECT / "13_time_varying_refinance_incentive.py"
COHORT = PROJECT / "Sample Data" / "analysis_outputs" / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
DEFAULT_OUTPUT = PROJECT / "Sample Data" / "analysis_outputs"

BASE_FORMULA = (
    "LTV10 + CreditScore50 + Q('Original Interest Rate') + Term60 + "
    "C(Q('HARP Indicator')) + C(Q('Occupancy Status')) + C(Q('Loan Purpose'))"
)


def load_builder():
    spec = spec_from_file_location("refi_model_script_13", SCRIPT_13)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load monthly-panel builder: {SCRIPT_13}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "2015_2020_time_varying_refi_shape_sensitivity.csv"
    coefficient_path = out_dir / "2015_2020_time_varying_refi_shape_spline_coefficients.csv"
    for path in (result_path, coefficient_path):
        if path.exists():
            raise FileExistsError(f"Will not overwrite existing output: {path}")
    if not COHORT.exists():
        raise FileNotFoundError(COHORT)

    builder = load_builder()
    cohort = pd.read_csv(COHORT, low_memory=False)
    sample = builder.draw_sample(cohort)
    market = builder.load_monthly_market_rate()
    panel = builder.build_month_panel(sample, market)

    needed = [
        "Loan Sequence Number", "start", "stop", "Event", "OriginationVintage",
        "LTV10", "CreditScore50", "Original Interest Rate", "Term60",
        "HARP Indicator", "Occupancy Status", "Loan Purpose", "RefiIncentive",
    ]
    panel = panel.dropna(subset=needed).copy()
    panel["OriginationVintage"] = panel["OriginationVintage"].astype(str)
    panel["Event"] = panel["Event"].astype(int)
    # Natural cubic spline with four degrees of freedom. The linear effect is
    # in this spline space, so the likelihood-ratio test compares shape while
    # keeping the same records and adjustment variables.
    spline_design = dmatrix(
        "cr(x, df=4, constraints='center') - 1",
        {"x": panel["RefiIncentive"]},
        return_type="dataframe",
    )
    spline = spline_design.copy()
    spline.columns = [f"RefiSpline{i + 1}" for i in range(spline.shape[1])]
    panel = pd.concat([panel.reset_index(drop=True), spline.reset_index(drop=True)], axis=1)
    spline_terms = list(spline.columns)
    spline_formula = BASE_FORMULA + " + " + " + ".join(spline_terms)

    print(
        f"Fitting models on {panel['Loan Sequence Number'].nunique():,} sampled loans, "
        f"{len(panel):,} loan-month intervals, and {panel['Event'].sum():,} voluntary payoffs.",
        flush=True,
    )
    models = []
    for label, formula in [
        ("Base: origination predictors", BASE_FORMULA),
        ("Linear monthly incentive", BASE_FORMULA + " + RefiIncentive"),
        ("Flexible natural spline incentive (4 df)", spline_formula),
    ]:
        fitter = CoxTimeVaryingFitter()
        fitter.fit(
            panel[needed + spline_terms],
            id_col="Loan Sequence Number",
            start_col="start",
            stop_col="stop",
            event_col="Event",
            strata=["OriginationVintage"],
            formula=formula,
            show_progress=True,
        )
        models.append((label, fitter))
        print(f"{label}: partial log likelihood={fitter.log_likelihood_:.4f}", flush=True)

    base, linear, flexible = [model for _, model in models]
    n_spline_terms = len(spline_terms)
    comparisons = [
        ("Linear incentive vs base", base, linear, 1),
        ("Flexible spline vs linear incentive (shape check)", linear, flexible, n_spline_terms - 1),
        ("Flexible spline vs base", base, flexible, n_spline_terms),
    ]
    rows = []
    for comparison, reduced, expanded, df in comparisons:
        statistic = max(0.0, 2 * (expanded.log_likelihood_ - reduced.log_likelihood_))
        rows.append({
            "Comparison": comparison,
            "Loans": panel["Loan Sequence Number"].nunique(),
            "LoanMonthRows": len(panel),
            "VoluntaryPayoffs": int(panel["Event"].sum()),
            "ReducedPartialLogLikelihood": reduced.log_likelihood_,
            "ExpandedPartialLogLikelihood": expanded.log_likelihood_,
            "DegreesOfFreedom": df,
            "LikelihoodRatioStatistic": statistic,
            "LikelihoodRatioPValue": chi2.sf(statistic, df),
        })

    results = pd.DataFrame(rows)
    print("\nNested model comparisons:")
    print(results[["Comparison", "DegreesOfFreedom", "LikelihoodRatioStatistic", "LikelihoodRatioPValue"]].to_string(index=False))
    coefficients = flexible.summary.reset_index().rename(columns={"covariate": "SplineTerm"})
    results.to_csv(result_path, index=False)
    coefficients.to_csv(coefficient_path, index=False)
    print("\nSaved new files:")
    print(result_path)
    print(coefficient_path)


if __name__ == "__main__":
    main()
