# Mortgage Voluntary Payoff Timing in Freddie Mac Single-Family Loans

## Full-Cohort Age-Specific Rate-Gap Model Update

**Student:** Senior Seminar, B.S. Mathematics, Data Science concentration, Austin Peay State University  
**Data:** Freddie Mac Single-Family Loan-Level Dataset, sampled origination vintages 2015-2020  
**Status:** Working draft for advisor review. Estimates describe the supplied matched sample files and should not be read as causal conclusions.

## Abstract

This project studies when Freddie Mac single-family mortgages experience voluntary payoff and whether loan characteristics and changing mortgage rates are associated with that timing. The primary analysis follows the supplied matched 2015-2020 sample files for 60 monthly intervals after the first scheduled payment. It estimates cumulative incidence while accounting for other observed loan terminations as competing events, fits adjusted cause-specific survival models, and evaluates prediction checks on later origination years.

The estimated five-year cumulative incidence varies substantially across vintages, from 37.0% for 2020 loans to 75.3% for 2018 loans. The adjusted LTV association changes over follow-up time. In the full matched-cohort Cox model, 299,950 loans contributed 12.42 million loan-month intervals and 172,955 voluntary payoffs. The monthly gap between each loan's original rate and Freddie Mac's national market-rate average had a stronger association with payoff in months 1-12 (HR 2.39, 95% CI 2.33-2.45) than later (HRs 1.66-1.80). A likelihood-ratio comparison favored four period-specific gap effects over one common effect (LR=944.21, 3 df, p<0.001). A separate sample check matched the extended grouped fit to lifelines. Held-out monthly prediction gains remained modest and calibration uneven; spline results were mixed. The gap is a national proxy, and the voluntary-payoff category does not confirm refinancing, so findings are associations rather than causal conclusions. These are Freddie Mac sample files, not the full loan universe.

## 1. Introduction

Borrowers can pay off fixed-rate mortgages before their scheduled maturity. A payoff may occur when a borrower refinances, sells a home, or repays the loan for another reason. These events change how long the original mortgage remains outstanding and affect the timing of principal and interest payments. Understanding payoff timing is therefore relevant to lenders, servicers, and investors.

Freddie Mac’s Single-Family Loan-Level Dataset links loan origination information with monthly performance histories. Its user guide identifies “Prepaid or Matured (Voluntary Payoff)” as a termination event and distinguishes it from other events, including third-party sale and short sale or charge-off. The dataset supports analysis of event timing, but the public payoff category does not establish each borrower’s reason for paying off. [Freddie Mac, *Single-Family Loan-Level Dataset General User Guide*](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)

### Prior research and model rationale

Early empirical work connects market-rate differences with mortgage prepayment. Navratil (1985) modeled pool-level prepayment rates using the gap between the prevailing mortgage rate and the original contract rate. He found that the relationship varied across the size of the rate gap, with the response especially elastic when market rates were one to three percentage points below the pool’s contract rate. This motivates the monthly rate-gap measure here, while also cautioning that a single straight-line effect may not describe every rate environment. Navratil’s aggregate pool analysis is different from this project’s loan-level monthly analysis. [Navratil (1985)](https://doi.org/10.1111/j.1475-6803.1985.tb00392.x)

Mortgage payoff also reflects choices beyond refinancing. Quigley (1987) studied how favorable existing mortgage terms related to household mobility, using proportional and nonproportional hazard models. Downing, Stanton, and Wallace (2003) modeled mortgage prepayment and default while including transaction costs, background terminations, loan-to-value effects, and house prices. Together these papers motivate treating payoff as a time-to-event outcome and being careful not to interpret every voluntary termination as a rate-driven refinance. Their populations and analysis levels differ from the sampled 2015-2020 Freddie Mac loan data used here. [Quigley (1987)](https://doi.org/10.2307/1935958); [Downing, Stanton, and Wallace (2003)](https://www.federalreserve.gov/econres/feds/an-empirical-test-of-a-two-factor-mortgage-valuation-model-how-much-do-house-prices-matter.htm)

More recent work directly challenges a universal linear specification. Sadhwani, Giesecke, and Sirignano (2021) analyzed more than 120 million mortgages and reported strong nonlinear effects in mortgage performance, particularly for prepayment. Their data and deep-learning methods are much broader than this seminar project, so their findings motivate a shape check rather than a model that this smaller study can reproduce. This project therefore compares a linear rate-gap term with a spline sensitivity and evaluates both on later origination vintages. The spline fits the analyzed sample better, but its held-out prediction gains are mixed; the linear term remains the simpler primary specification. [Sadhwani, Giesecke, and Sirignano (2021)](https://doi.org/10.1093/jjfinec/nbaa025)

The project’s contribution is a transparent analysis of sampled Freddie Mac loan-level histories from 2015-2020: it estimates competing-risk payoff timing, adjusted associations, time-varying rate-gap relationships, and held-out prediction checks. It does not claim a new mortgage theory or causal effects. Freddie Mac’s voluntary-payoff code identifies a termination category, not the borrower’s reason for paying off.

This project asks how voluntary payoff timing differs across 2015-2020 origination vintages, how payoff timing is associated with recorded loan characteristics, and whether a changing rate comparison adds useful information. The main analysis uses a common five-year period. Longer follow-up for the 2015 vintage is reported separately as context.

## 2. Research Questions

1. How does the estimated cumulative incidence of voluntary payoff change over the first five years, and how does it differ by origination vintage?
2. After adjustment for other recorded characteristics and origination vintage, how is original LTV associated with the voluntary-payoff rate?
3. Do associations change across periods within the first five years?
4. How well do origination characteristics rank or predict five-year payoff outcomes in later vintages?
5. Is a monthly refinance-incentive proxy associated with payoff timing, and does it improve held-out monthly prediction measures?

The goal is to describe timing and associations, not to claim that a recorded loan characteristic causes a borrower to pay off early.

## 3. Data and Study Sample

The data are Freddie Mac single-family loan origination and monthly performance records for 2015 through 2020. The working dataset contains 50,000 origination records per vintage, or 300,000 records before eligibility checks. These are the supplied Freddie Mac sample files, not the full Freddie Mac loan universe. Origination and performance records are linked by loan sequence number. The full matched-cohort time-varying model includes 299,950 loans with complete values for its model predictors; 50 loans are excluded for missing predictor information. The sampled rate-model and held-out prediction checks use smaller reproducible subsets.

The unit of analysis for time-to-event work is a loan. Follow-up is represented in monthly intervals beginning with the first scheduled-payment month. The primary time window is months 1 through 60. The 2015 cohort has longer available history and is followed beyond five years only as context; estimates late in that follow-up use a smaller risk set.

### Outcome and competing events

The main outcome is time to the Freddie Mac voluntary-payoff termination category. Other termination types prevent a later voluntary payoff from being observed and are handled as competing events in cumulative-incidence estimates. In cause-specific Cox models, loans leave the risk set at a competing termination. This estimates the voluntary-payoff rate among loans still active and not yet terminated; it is distinct from estimating the probability of voluntary payoff while explicitly displaying the competing-event cumulative incidence.

### Predictors

The core adjusted models use original LTV, credit score, original interest rate, original loan term, HARP status, occupancy, and loan purpose, while stratifying the pooled analysis by origination vintage. LTV means the original loan balance relative to the property value at origination. Debt-to-income ratio (DTI) is assessed in a separate sensitivity model restricted to non-HARP loans because DTI is not available for all HARP loans.

The refinance-incentive proxy is calculated monthly as:

> Refinance incentive = original note rate - monthly average 30-year market mortgage rate.

A positive value means the monthly market average is below the loan’s original note rate. The market series is Freddie Mac’s weekly Primary Mortgage Market Survey (PMMS), averaged by calendar month. It is a national market proxy, not an individual borrower’s offered rate.

In the primary time-varying Cox model, refinance incentive enters as one linear term on the log-hazard scale. This estimates a constant multiplicative change per percentage point. A flexible spline check tests whether the association bends across incentive levels; the spline fit improves in-sample fit, but its held-out results are mixed.

## 4. Statistical Methods

### 4.1 Payoff timing

Cumulative incidence estimates the share of loans that have experienced voluntary payoff by each month while accounting for competing loan terminations. It is used to describe the event probability over time. The five-year endpoint is exactly month 60.

### 4.2 Adjusted associations

Cause-specific Cox regression compares the instantaneous voluntary-payoff rate among loans that remain active and at risk. The pooled model is stratified by origination vintage so each year can have a different baseline payoff pattern. Hazard ratios are conditional associations given the measured variables in the model; they are not causal effects.

The proportional-hazards diagnostic indicates that some associations are not constant over time. Period-specific models are therefore fit for months 1-12, 13-24, 25-36, and 37-60. DTI is included only in the non-HARP sensitivity analysis.

### 4.3 Time-varying Cox model

The full matched-cohort model uses a loan-month record for each observed month in the first 60 months after the first scheduled payment. The monthly refinance-incentive value is the original note rate minus the calendar-month average Freddie Mac PMMS 30-year rate. The core origination predictors are included, and the baseline hazard is stratified by origination vintage. Other loan terminations remove a loan from the risk set.

Three nested specifications are compared: core predictors only; core predictors plus one common refinance-incentive coefficient; and core predictors plus four refinance-incentive coefficients for months 1-12, 13-24, 25-36, and 37-60. This tests whether the association changes over loan age while keeping a straight-line effect within each period. The four-period model is compared with the common-effect model using a 3-degree-of-freedom likelihood-ratio test. Because the full cohort is large, the grouped risk-set calculations are held in a temporary disk-backed design. The coefficient, standard-error, and likelihood calculations were checked against `lifelines` on a reproducible sample before the full-cohort model was fit.

The main period-specific model uses 299,950 loans with complete predictors, 12,422,151 loan-month intervals, and 172,955 voluntary-payoff events. Fifty matched loans are excluded for missing one or more required predictors. A second sample-based comparison checks the four-period calculation against `lifelines` directly.
### 4.4 Prediction checks

Rolling-origin validation trains on earlier vintages and evaluates on a later vintage. For the origination-only binary model, the outcome is five-year payoff status among loans with a known five-year outcome. The model is not allowed to label a loan that is censored early as a non-payoff.

The rate-incentive prediction checks use held-out later vintages from smaller reproducible subsets. Their reported within-month AUC compares payoff and non-payoff records at the same loan-age month; it assesses ranking and is not directly comparable to the five-year binary AUC. A separate discrete-time model estimates monthly probabilities of no termination, voluntary payoff, or another termination. The Brier score summarizes squared probability error, with lower values indicating better average accuracy. A spline sensitivity allows the incentive association to bend; its knots are fit on the training vintages before scoring the held-out vintage. Since the rate feature uses the market rate observed in each month, these are monthly-updated estimates, not one five-year forecast made at origination. The full-cohort Cox model estimates adjusted associations; it does not replace the separate out-of-sample prediction checks.

## 5. Preliminary Results

### 5.1 Payoff incidence differs by vintage

Estimated cumulative incidence of voluntary payoff by month 60 was:

| Origination vintage | Estimated cumulative incidence by 60 months |
|---|---:|
| 2015 | 45.4% |
| 2016 | 54.8% |
| 2017 | 66.7% |
| 2018 | 75.3% |
| 2019 | 67.9% |
| 2020 | 37.0% |

![Estimated cumulative incidence of voluntary payoff by origination vintage through month 60](Figures/Figure_1_Voluntary_Payoff_Incidence_60_Months.png)

*Figure 1. Vintage-specific cumulative incidence with pointwise 95% bootstrap intervals (500 resamples per vintage).*

The equal-weight average across these six vintage estimates is 57.8%. This summarizes the six sampled vintages and is not a common probability for every borrower. The large differences across years motivate accounting for vintage and checking whether models carry forward to later years.

For the 2015 vintage, estimated cumulative incidence is 45.4% by month 60, 69.0% by month 84, and 75.5% by month 120. There are 12,179 loans still at risk at month 120, so the ten-year figure uses a smaller remaining group and represents only one vintage.

### 5.2 Original LTV association changes over time

In the corrected pooled five-year core model, each 10-percentage-point increase in original LTV is associated with about a 2.6% higher instantaneous voluntary-payoff rate (hazard ratio 1.026; 95% CI 1.023-1.030), conditional on the model variables and vintage stratum.

| Follow-up period | LTV hazard ratio per +10 percentage points | 95% confidence interval |
|---|---:|---:|
| Months 1-12 | 0.975 | 0.968-0.982 |
| Months 13-24 | 1.022 | 1.016-1.028 |
| Months 25-36 | 1.043 | 1.036-1.050 |
| Months 37-60 | 1.051 | 1.045-1.057 |

![Adjusted LTV hazard ratios by follow-up period](Figures/Figure_2_LTV_Hazard_Ratios_By_Period.png)

*Figure 2. Cause-specific hazard ratio per 10-percentage-point increase in original LTV; bars show 95% confidence intervals.*

The estimated LTV association is slightly below 1 in the first year and above 1 later. This difference supports reporting period-specific results rather than treating the pooled average as constant through all five years. The estimates are associations in this sample and do not mean that changing a borrower’s LTV would necessarily change that borrower’s payoff behavior.

In the non-HARP sensitivity model, the DTI hazard ratio is 1.008 per 10-percentage-point increase (95% CI 1.002-1.013). The estimate is small even though it is statistically distinguishable from 1 in this large sample. Statistical significance alone does not establish practical importance.

### 5.3 Origination-only prediction is modest

In rolling-origin validation, the origination-only model ranked five-year outcomes better than chance but only modestly. Its test-year AUC values ranged from 0.557 to 0.630. The Brier score was lower than the simple training-rate baseline in each test year, but the average predicted payoff share did not match the observed share consistently.

| Training vintages to test vintage | Test AUC | Model Brier | Baseline Brier | Mean predicted vs. observed payoff share |
|---|---:|---:|---:|---:|
| 2015-2017 to 2018 | 0.557 | 0.191 | 0.224 | 0.674 vs. 0.752 |
| 2015-2018 to 2019 | 0.578 | 0.218 | 0.223 | 0.630 vs. 0.680 |
| 2015-2019 to 2020 | 0.630 | 0.232 | 0.296 | 0.469 vs. 0.371 |

Predictions were too low on average in 2018 and 2019 and too high in 2020. The results suggest that origination-only characteristics do not capture all changes between vintages. This is a preliminary prediction check, not a production-ready borrower scoring tool.

### 5.4 Constant-effect benchmark for the full-cohort rate gap

The main time-varying Cox model uses 299,950 loans with complete model predictors, 12,422,151 loan-month intervals, and 172,955 voluntary-payoff events. Fifty of the 300,000 matched loans are excluded because one or more required predictors are missing. The model is stratified by origination vintage and compares the core origination predictors with the same model plus the monthly refinance-incentive proxy.

| Model | Partial log likelihood | Loans | Loan-month intervals | Voluntary payoffs |
|---|---:|---:|---:|---:|
| Core origination predictors | -1,795,490.855 | 299,950 | 12,422,151 | 172,955 |
| Core predictors plus monthly incentive | -1,792,242.964 | 299,950 | 12,422,151 | 172,955 |

Adding one common incentive term improved partial log likelihood (likelihood-ratio statistic 6,495.78, 1 degree of freedom, p < 0.001). Its common-effect hazard ratio was 1.745 per one-percentage-point increase in the rate gap (95% CI 1.721-1.770; p < 0.001). This is a benchmark that assumes the same rate-gap association throughout follow-up; the next model tests that assumption.

| Predictor and comparison | Hazard ratio | 95% confidence interval |
|---|---:|---:|
| Refinance incentive, per +1 percentage point | 1.745 | 1.721-1.770 |
| Original LTV, per +10 percentage points | 1.026 | 1.023-1.030 |
| Credit score, per +50 points | 1.102 | 1.096-1.108 |
| Original note rate, per +1 percentage point | 0.809 | 0.793-0.825 |
| Original loan term, per +60 months | 1.035 | 1.029-1.040 |
| HARP = Y vs. N | 0.573 | 0.553-0.594 |
| Primary occupancy vs. investment | 1.465 | 1.436-1.495 |
| Second-home occupancy vs. investment | 1.324 | 1.283-1.365 |
| No-cash-out refinance vs. cash-out refinance | 1.042 | 1.026-1.057 |
| Purchase vs. cash-out refinance | 0.924 | 0.911-0.937 |

In plain language, the rate gap and voluntary payoff move together: when the national monthly market rate is further below a loan’s original rate, that loan-month has a higher estimated voluntary-payoff hazard, conditional on the listed characteristics and vintage. A 1.745 hazard ratio corresponds to a 74.5% higher instantaneous rate for each one-percentage-point increase under the model’s linear assumption. It is not a 74.5-percentage-point increase in the probability that a borrower will pay off. It also does not show that the payoff was a refinance or that the rate gap caused it. PMMS is a national average rather than the borrower’s actual refinance offer.

The original note rate and rate-gap term share a component by construction, so their individual coefficients are conditional on one another. The main test of the added rate feature is the model comparison, not a causal interpretation of either coefficient.

As a computational check, the memory-efficient grouped fit was compared with lifelines on the existing 17,985-loan reproducible sample. The maximum coefficient difference was 4.5 x 10^-13, the maximum standard-error difference was 3.4 x 10^-8, and the sample refinance-incentive hazard ratio reproduced the saved estimate of 1.818. This check confirms that the full-cohort calculation matches the established sample implementation; it is not an out-of-sample prediction test.

The rate feature was also positive in three further non-overlapping samples. Their estimates were 1.647 (95% CI 1.558-1.741), 1.794 (1.691-1.903), and 1.822 (1.718-1.933) per one-percentage-point increase. All three likelihood-ratio comparisons favored adding the feature (p < 0.001). These are robustness checks on sampled subsets, while the full matched cohort result above is the primary adjusted association.

<!-- pagebreak -->

### 5.5 Rate-gap association varies by loan age

The four-period model estimates a separate rate-gap coefficient for each follow-up window while keeping the same core controls and vintage strata. The hazard ratios below describe the association per one-percentage-point increase in the monthly rate gap within each period.

| Follow-up period | Hazard ratio | 95% confidence interval |
|---|---:|---:|
| Months 1-12 | 2.389 | 2.331-2.449 |
| Months 13-24 | 1.800 | 1.768-1.833 |
| Months 25-36 | 1.660 | 1.629-1.691 |
| Months 37-60 | 1.685 | 1.655-1.716 |

A likelihood-ratio test comparing these four coefficients with one common coefficient gave LR=944.21 on 3 degrees of freedom (p < 0.001). This strongly supports allowing the association to differ across follow-up periods. The rate-gap association is strongest during the first year and remains positive later. An HR of 2.389 represents a 138.9% higher instantaneous voluntary-payoff rate per one-percentage-point larger gap in months 1-12; it is not a 138.9-percentage-point increase in payoff probability. The model is linear in the rate gap within each period and remains observational, so this does not show that the rate gap caused payoff.

![Period-specific hazard ratios for the monthly rate gap](Figures/Figure_3_Refinance_Incentive_Hazard_Ratios_By_Period.png)

*Figure 3. Hazard ratios per one-percentage-point increase in the monthly rate gap; bars show 95% confidence intervals. Each period uses the same core controls and origination-vintage strata.*

The expanded grouped fit was separately checked against `lifelines` on a reproducible sample of 17,989 loans, 746,246 loan-month intervals, and 10,350 payoff events. The largest coefficient difference was 4.19 x 10^-13, the largest standard-error difference was 3.37 x 10^-8, and the log-likelihood difference was 8.73 x 10^-11. This verifies the calculation against the sample implementation; it is not external validation of the research findings.

<!-- pagebreak -->

### 5.6 Held-out rate-model ranking and calibration

Adding the rate feature increased within-month AUC in each held-out vintage:

| Test vintage | Origination-only AUC | With rate incentive | Change |
|---|---:|---:|---:|
| 2018 | 0.5578 | 0.5908 | +0.0330 |
| 2019 | 0.5347 | 0.5405 | +0.0058 |
| 2020 | 0.5991 | 0.6158 | +0.0167 |

A separate monthly-probability check also showed lower Brier scores and higher within-month AUC in all three test years, but the changes were modest and average calibration remained uneven:

| Test vintage | Brier: base to rate | AUC: base to rate | Mean predicted monthly payoff rate with feature | Observed rate |
|---|---:|---:|---:|---:|
| 2018 | 0.02284 to 0.02245 | 0.557 to 0.592 | 2.01% | 2.32% |
| 2019 | 0.02179 to 0.02128 | 0.548 to 0.550 | 2.04% | 2.20% |
| 2020 | 0.00812 to 0.00781 | 0.583 to 0.611 | 1.25% | 0.79% |

The feature model underpredicted the average monthly payoff rate in 2018 and 2019 and overpredicted it in 2020. Thus, better ranking and Brier scores do not mean that the probabilities are calibrated equally well for each year. These results describe monthly-updated estimates using the contemporaneous market rate; they are not a five-year probability forecast made at loan origination.

### 5.7 Flexible incentive shape improves sample fit but not held-out results consistently

On the same 17,985-loan sample, a four-degree-of-freedom natural cubic spline for refinance incentive improved the Cox partial log likelihood over the linear term (likelihood-ratio statistic 195.84, 3 degrees of freedom, p < 0.001). This indicates that a curved relationship fits these sampled loan-months better in-sample.

A separate rolling-origin discrete-time validation fit a cubic-spline basis on earlier vintages and evaluated it on each later vintage. Held-out results were:

| Test vintage | Origination-only AUC | Linear incentive AUC | Spline incentive AUC | Linear Brier | Spline Brier |
|---|---:|---:|---:|---:|---:|
| 2018 | 0.557 | 0.592 | 0.601 | 0.02245 | 0.02243 |
| 2019 | 0.548 | 0.550 | 0.556 | 0.02128 | 0.02187 |
| 2020 | 0.583 | 0.611 | 0.598 | 0.00781 | 0.00783 |

The spline improves AUC over the linear term in 2018 and 2019, but not in 2020. Its Brier score is slightly better in 2018 and worse in 2019 and 2020. Because the held-out benefit is mixed, the linear incentive remains the simpler primary specification; the spline is reported as a sensitivity check rather than evidence of a better forecasting model.

## 6. Discussion

The analysis shows that voluntary-payoff timing differs substantially by origination vintage. Original LTV has a small pooled association with the voluntary-payoff rate, but the period-specific estimates change direction and size over the five-year period. This supports treating payoff as a time-to-event outcome rather than reducing all loans to one unqualified payoff percentage.

In the full matched cohort, the rate-gap association is strongest in the first year and remains positive, though smaller, later. A likelihood-ratio comparison strongly favors period-specific effects over one common effect. The period-specific model therefore gives the more useful main interpretation; the common-effect HR of 1.745 is retained as a benchmark. Sample-based held-out checks show improved ranking and Brier scores in each tested vintage, but prediction gains are modest in some years and probabilities remain imperfectly calibrated. PMMS cannot capture each borrower’s offered rate, costs, equity, or eligibility, and a voluntary payoff may occur for other reasons. These results do not show that refinancing caused a payoff.

## 7. Limitations

1. The 2015-2020 files supplied for this project are Freddie Mac sample files, not the full Freddie Mac loan universe. The full matched-cohort time-varying model uses 299,950 loans from those files; the held-out prediction checks and some sensitivity analyses use smaller reproducible subsets.
2. PMMS is a national average and not a borrower-specific rate offer. It omits refinancing costs and eligibility.
3. The voluntary-payoff termination category does not identify the borrower’s specific motivation, so voluntary payoff should not be treated as synonymous with refinance.
4. Some origination fields have missing values. DTI is analyzed separately among non-HARP loans because it is unavailable for all HARP loans.
5. Some predictors do not satisfy the proportional-hazards assumption. Period-specific estimates are important to the interpretation.
6. Prediction performance and calibration differ across test vintages. The full-cohort Cox analysis estimates adjusted associations; the held-out prediction checks remain sample-based and do not establish a validated operational scoring system.
7. Longer follow-up is available for the 2015 vintage only, and later-month estimates are based on fewer loans still at risk.
8. The original rate and the refinance-incentive measure share a component by construction. Their individual coefficients should be interpreted conditionally; the overall model comparison is the main evidence for the added feature.
9. The period-specific model assumes the rate-gap effect is linear and constant within each of four follow-up windows. A spline checks curvature in the size of the gap, but its held-out prediction results are mixed across vintages. The period cutpoints are coarse and should be reviewed with the advisor.

## 8. Next Steps

1. Review the research question, event definition, and use of PMMS as a market-rate proxy with the advisor.
2. Review the full matched-cohort time-varying result with the advisor and confirm whether the market-rate proxy and voluntary-payoff event definition are appropriate for the final paper.
3. Confirm the model specification and how to present the competing-risk results.
4. Review the revised literature synthesis with the advisor and confirm whether the sources cover the intended scope.
5. Review the seminar presentation draft, especially the payoff-incidence figure, adjusted LTV results, rate-feature validation, and calibration caveat.
6. Recheck all tables, figures, citations, and descriptions against the final analysis outputs before submission.
7. Discuss with the advisor whether four age periods are an appropriate way to represent changes in the rate-gap association, or whether a smoother time interaction is needed.
8. Discuss whether to present the single common-effect HR as a benchmark and the period-specific effects as the main interpretation.

## Questions for Advisor Discussion

- Is a five-year primary window, with the longer 2015 follow-up shown as context, appropriate?
- Is the selected core predictor set reasonable, with DTI handled separately among non-HARP loans?
- Is Freddie Mac PMMS monthly average an acceptable national proxy for changing refinance opportunities?
- Is a one-percentage-point rate gap the clearest unit for interpreting the refinance-incentive hazard ratio?
- Are four follow-up periods a clear and defensible way to report how the rate-gap association changes over time?
- Given the mixed held-out spline results, is a linear rate-gap effect within each period appropriate as the primary specification?
- How should the project describe voluntary payoff given that the dataset does not confirm whether each payoff was a refinance?

## References

- Sadhwani, A., Giesecke, K., and Sirignano, J. (2021). “Deep Learning for Mortgage Risk.” *Journal of Financial Econometrics*, 19(2), 313-368. [Article](https://doi.org/10.1093/jjfinec/nbaa025)
- Downing, C., Stanton, R., and Wallace, N. (2003). “An Empirical Test of a Two-Factor Mortgage Valuation Model: How Much Do House Prices Matter?” *Finance and Economics Discussion Series*, 2003-42. [Federal Reserve Board](https://www.federalreserve.gov/econres/feds/an-empirical-test-of-a-two-factor-mortgage-valuation-model-how-much-do-house-prices-matter.htm)
- Freddie Mac. *Single-Family Loan-Level Dataset General User Guide*. [User guide PDF](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)
- Freddie Mac. *Primary Mortgage Market Survey Historical Data*. [PMMS archives](https://www.freddiemac.com/pmms/pmms_archives)
- Navratil, F. J. (1985). “The Estimation of Mortgage Prepayment Rates.” *Journal of Financial Research*, 8, 107-117. [DOI](https://doi.org/10.1111/j.1475-6803.1985.tb00392.x)
- Quigley, J. M. (1987). “Interest Rate Variations, Mortgage Prepayments and Household Mobility.” *The Review of Economics and Statistics*, 69(4), 636-643. [Article DOI](https://doi.org/10.2307/1935958)

## Reproducibility Notes

The analysis scripts are numbered 06-22 in the project folder. Script 17 creates the report figures; scripts 18-19 check linear versus spline fit and held-out spline prediction; script 20 fits the common-effect full-cohort Cox model; script 21 fits the four-period rate-gap sensitivity model; and script 22 validates that expanded model against `lifelines` on a reproducible sample. The main corrected five-year tables use `boundary_corrected` filenames. The full-cohort Cox result, common-effect sample validation, full-cohort loan IDs, monthly PMMS rates, age-period estimates, and age-period validation are saved as `2015_2020_time_varying_refinance_incentive_model_full_cohort.csv`, `2015_2020_time_varying_model_sample_validation.csv`, `2015_2020_time_varying_model_full_cohort_ids.csv`, `PMMS_monthly_30yr_rates_full_cohort.csv`, `2015_2020_time_varying_refinance_incentive_age_band_sensitivity.csv`, and `2015_2020_time_varying_refinance_incentive_age_band_sample_validation_reproducible_sample.csv`. Script 20 checks its grouped calculations against `lifelines` before processing the full cohort; script 22 checks the four-period extension. New scripts refuse to overwrite outputs. Earlier intermediate files are preserved and should not be substituted for the corrected outputs.


