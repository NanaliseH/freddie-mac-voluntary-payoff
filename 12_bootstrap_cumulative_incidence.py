"""Bootstrap pointwise confidence intervals for vintage-specific payoff curves.

Reads the boundary-corrected cohort, resamples loans within each origination
vintage, and estimates discrete-time cumulative incidence with delayed entry
and competing terminations. Creates one new CSV and never overwrites it.
"""
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(r"D:\Users\nanah\Desktop\Senior Seminar Project")
OUTPUTS = PROJECT / "Sample Data" / "analysis_outputs"
INPUT = OUTPUTS / "2015_2020_pooled_survival_cohort_boundary_corrected.csv"
REFERENCE_CURVES = OUTPUTS / "2015_2020_vintage_specific_payoff_curves_final.csv"
OUTPUT = OUTPUTS / "2015_2020_vintage_cif_bootstrap_ci.csv"
HORIZON = 60
BOOTSTRAPS = 500
RANDOM_SEED = 4152020


def estimate_cif(entry_month, exit_month, event_type, horizon=HORIZON):
    """Discrete Aalen-Johansen CIF with monthly ties and delayed entry."""
    entry_counts = np.bincount(entry_month[entry_month < horizon], minlength=horizon)[:horizon]
    exit_counts = np.bincount(exit_month[exit_month < horizon], minlength=horizon)[:horizon]
    risk = np.cumsum(entry_counts) - np.r_[0, np.cumsum(exit_counts)[:-1]]

    voluntary = np.zeros(horizon, dtype=np.int64)
    competing = np.zeros(horizon, dtype=np.int64)
    valid_exit = exit_month < horizon
    voluntary_mask = valid_exit & (event_type == 1)
    competing_mask = valid_exit & (event_type == 2)
    voluntary[:] = np.bincount(exit_month[voluntary_mask], minlength=horizon)[:horizon]
    competing[:] = np.bincount(exit_month[competing_mask], minlength=horizon)[:horizon]

    survival = 1.0
    cif = 0.0
    curve = np.empty(horizon, dtype=float)
    for month in range(horizon):
        n_risk = int(risk[month])
        if n_risk > 0:
            cif += survival * voluntary[month] / n_risk
            survival *= 1.0 - (voluntary[month] + competing[month]) / n_risk
        curve[month] = cif
    return curve, risk


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Will not overwrite existing output: {OUTPUT}")
    if not INPUT.exists():
        raise FileNotFoundError(f"Corrected cohort not found: {INPUT}")

    data = pd.read_csv(
        INPUT,
        usecols=["OriginationVintage", "EntryMonth", "ExitMonth", "EventType"],
        low_memory=False,
    )
    data["OriginationVintage"] = data["OriginationVintage"].astype(str)
    for column in ["EntryMonth", "ExitMonth", "EventType"]:
        data[column] = pd.to_numeric(data[column], errors="raise").astype(int)

    reference = pd.read_csv(REFERENCE_CURVES, low_memory=False)
    rng = np.random.default_rng(RANDOM_SEED)
    output_rows = []

    for vintage, group in data.groupby("OriginationVintage", sort=True):
        entry = group["EntryMonth"].to_numpy(dtype=np.int64)
        exit_month = group["ExitMonth"].to_numpy(dtype=np.int64)
        event_type = group["EventType"].to_numpy(dtype=np.int64)
        point_estimate, at_risk = estimate_cif(entry, exit_month, event_type)

        saved_curve = reference.loc[
            reference["OriginationVintage"].astype(str).eq(vintage)
            & reference["MonthsAfterFirstScheduledPayment"].le(HORIZON),
            "VintageCIF",
        ].to_numpy(dtype=float)
        if len(saved_curve) != HORIZON or not np.allclose(
            point_estimate, saved_curve, rtol=0, atol=1e-10
        ):
            raise ValueError(
                f"Recomputed point curve does not match saved curve for {vintage}."
            )

        bootstrap_curves = np.empty((BOOTSTRAPS, HORIZON), dtype=float)
        n = len(group)
        for b in range(BOOTSTRAPS):
            sampled = rng.integers(0, n, size=n)
            bootstrap_curves[b], _ = estimate_cif(
                entry[sampled], exit_month[sampled], event_type[sampled]
            )
        lower, upper = np.percentile(bootstrap_curves, [2.5, 97.5], axis=0)

        for month in range(HORIZON):
            output_rows.append({
                "OriginationVintage": vintage,
                "MonthsAfterFirstScheduledPayment": month + 1,
                "CumulativeIncidence": point_estimate[month],
                "PointwiseCI95Lower": lower[month],
                "PointwiseCI95Upper": upper[month],
                "AtRiskAtStartOfMonth": int(at_risk[month]),
                "BootstrapReplicates": BOOTSTRAPS,
                "RandomSeed": RANDOM_SEED,
            })
        print(f"Completed {vintage}: {n:,} loans, {BOOTSTRAPS} resamples", flush=True)

    result = pd.DataFrame(output_rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print(f"Saved pointwise bootstrap intervals: {OUTPUT}", flush=True)
    print("Month-60 estimates and 95% intervals:")
    print(
        result.loc[result["MonthsAfterFirstScheduledPayment"].eq(HORIZON),
                   ["OriginationVintage", "CumulativeIncidence", "PointwiseCI95Lower",
                    "PointwiseCI95Upper", "AtRiskAtStartOfMonth"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()