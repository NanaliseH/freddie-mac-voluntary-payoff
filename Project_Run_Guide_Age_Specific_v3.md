# Project Run Guide v3 - Age-Specific Full-Cohort Update

This guide points to the current advisor-review files in `F:\Senior Seminar Project`. Earlier scripts, reports, and results are preserved. The six Freddie Mac files are samples of the loan universe, not all Freddie Mac mortgages.

## Current files

- Project folder: `F:\Senior Seminar Project`
- Input data: `Sample Data\sample_2015` through `Sample Data\sample_2020`
- Saved model results: `Sample Data\analysis_outputs`
- Figures: `Figures`
- Current report: `Freddie_Mac_Voluntary_Payoff_Research_Report_Age_Specific_Full_Cohort_v4.pdf` and `.md`
- Current presentation: `Freddie_Mac_Final_Seminar_Presentation_Age_Specific_Full_Cohort_v4.pptx`

## What the latest result means

The full matched analysis uses 299,950 loans with complete model predictors from the 300,000 matched loans in the six supplied samples. There are 12.42 million monthly loan records and 172,955 voluntary-payoff events. Fifty matched loans were excluded because one or more predictors were missing.

The main rate-gap result changes over loan age. For each one-percentage-point larger monthly gap between the original note rate and the PMMS market-rate average, the estimated hazard ratios are 2.39 in months 1-12, 1.80 in months 13-24, 1.66 in months 25-36, and 1.69 in months 37-60. A likelihood-ratio comparison favors these four period-specific estimates over one common estimate (944.21 on 3 degrees of freedom, p < 0.001). The single common-effect HR of 1.745 remains in the output as a benchmark.

A hazard ratio describes the instantaneous payoff rate among loans still active and at risk. It is not a probability change. These results are associations, not causes. PMMS is a national rate proxy, and the Freddie Mac voluntary-payoff code does not confirm that a loan was refinanced. The held-out prediction and calibration checks are from smaller samples and should not be described as full-cohort predictive validation.

## Analysis scripts

| Script | Purpose | Beginner summary |
|---|---|---|
| `01_data_exploration_and_preparation.py.py` through `12_bootstrap_cumulative_incidence.py` | Early data preparation, payoff timing, LTV, competing-risk, and prediction work | Shows how the research question developed and how the five-year payoff estimates were built |
| `13_time_varying_refinance_incentive.py` through `19_refinance_incentive_spline_rolling_validation.py` | Sampled rate-gap models, held-out checks, calibration, and spline sensitivity | Checks whether a monthly market-rate comparison adds information and whether its effects are stable |
| `20_full_cohort_time_varying_refinance_incentive.py` | Fits the full matched-cohort model with one common rate-gap effect | Extends the sampled model to all matched supplied loans and validates the calculation against `lifelines` |
| `21_refinance_incentive_by_followup_period.py` | Fits four rate-gap coefficients for months 1-12, 13-24, 25-36, and 37-60 | Checks whether the rate-gap association changes as a loan ages |
| `22_validate_refinance_incentive_age_band_model.py` | Compares the four-period calculation with `lifelines` on a reproducible sample | Checks that the expanded calculation agrees with the established Python model |

The newest scripts use the folder they are saved in to find the project data. In Spyder, open the scripts from `F:\Senior Seminar Project` so they use the matching F: input files.

## Saved files to review

Open these files in `Sample Data\analysis_outputs` to review results without rerunning the model:

- `2015_2020_time_varying_refinance_incentive_model_full_cohort.csv` - overall common-effect model and predictor estimates.
- `2015_2020_time_varying_refinance_incentive_age_band_sensitivity.csv` - four age-specific rate-gap estimates and the likelihood-ratio test.
- `2015_2020_time_varying_refinance_incentive_age_band_sample_validation_reproducible_sample.csv` - coefficient, standard-error, and likelihood comparison with `lifelines`.
- `2015_2020_time_varying_model_sample_validation.csv` - validation of the common-effect full-cohort fitting method.
- `2015_2020_time_varying_model_full_cohort_ids.csv` - loan IDs included in the full matched model.
- `PMMS_monthly_30yr_rates_full_cohort.csv` - the monthly market-rate series matched to the loan-month observations.
- `2015_2020_pooled_cumulative_incidence_boundary_corrected.csv` - five-year payoff incidence by vintage.
- `2015_2020_five_year_models_boundary_corrected.csv` and `2015_2020_period_models_boundary_corrected.csv` - adjusted five-year and period-specific origination predictor results.
- `2015_2020_ph_diagnostic_boundary_corrected.csv` - proportional-hazards diagnostics for the origination predictor models.

The matching rate-gap figure is `Figures\Figure_3_Refinance_Incentive_Hazard_Ratios_By_Period.png`.

## Review in Spyder

1. Open Spyder and use **File > Open** to open `20_full_cohort_time_varying_refinance_incentive.py`, `21_refinance_incentive_by_followup_period.py`, or `22_validate_refinance_incentive_age_band_model.py`.
2. To read current results without running code, open the CSV files listed above in a spreadsheet program.
3. The analysis scripts protect prior outputs and stop if their output file already exists. Do not delete an output just to make a script run again. Make a separate project copy or save a new script with a new output filename if another run is needed.
4. Scripts 20 and 21 stream large performance files and may take several minutes. Their results are already saved; rerunning is not needed for review.

## Questions to discuss with the advisor

- Is five years a suitable primary follow-up window, with the longer 2015 follow-up shown as context?
- Are four age periods a clear way to report how the rate-gap association changes over time, or would a smoother time interaction be preferable?
- Is PMMS an acceptable national proxy for changing refinance opportunities?
- Is the selected predictor set reasonable, with DTI handled separately among non-HARP loans?
- How should the paper describe voluntary payoff when the dataset does not confirm whether each payoff was a refinance?
