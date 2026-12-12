# Freddie Mac mortgage voluntary payoff analysis

Senior seminar research on voluntary mortgage payoff timing in sampled 2015–2020 origination vintages from the Freddie Mac Single-Family Loan-Level Dataset.

The estimated five-year cumulative incidence ranges from 37.0% for 2020 loans to 75.3% for 2018 loans. The age-specific rate-gap model includes 299,950 loans, 12.42 million loan-month intervals, and 172,955 voluntary payoffs. See the [research report](Freddie_Mac_Voluntary_Payoff_Research_Report_Age_Specific_Full_Cohort_v4.md) for methods, estimates, and limitations.

Scripts `02_` through `22_` document analysis, validation, and sensitivity checks. Some intermediate numbered scripts are absent from this project copy. The [run guide](Project_Run_Guide_Age_Specific_v3.md) describes the original workstation layout.

## Data and reproducibility

Freddie Mac loan-level data and generated intermediate outputs are not included. Obtain the Freddie Mac Single-Family Loan-Level Dataset separately and arrange the supplied six sample vintages in the `Sample Data` layout described in the guide. Some scripts depend on earlier generated files, so a fresh clone alone will not reproduce the full analysis. The guide's `F:\Senior Seminar Project` path refers to the original workstation.

Python packages used across the analysis include pandas, numpy, scipy, matplotlib, seaborn, scikit-learn, lifelines, statsmodels, and pyarrow. Install the dependencies for the specific script you run.

Voluntary payoff does not necessarily indicate a refinance. Reported associations are not causal effects.
