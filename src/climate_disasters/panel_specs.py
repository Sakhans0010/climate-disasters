"""The step 09 model specifications and the table of their temperature effects.

The main specification was fixed before any result was seen: distinct events per
country-year on temperature in °C and log population, with country and year fixed
effects and errors clustered by country. Every other row changes one thing about it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from climate_disasters import panel_data, panel_models

MAIN_REGRESSORS = ["tas", "log_population"]
GROUPS = ["climate_related", "geophysical"]


@dataclass(frozen=True)
class Spec:
    """One model: what changes from the main specification."""

    key: str
    label: str
    outcomes: tuple[str, ...] = tuple(f"n_{g}" for g in GROUPS)
    regressors: tuple[str, ...] = tuple(MAIN_REGRESSORS)
    trend: bool = False
    covariance: str = "cluster"
    drop_top: bool = False
    exploratory: bool = False


SPECS = [
    Spec("main", "Main model"),
    Spec("driscoll_kraay", "Driscoll-Kraay errors", covariance="dk"),
    Spec("precipitation", "With log precipitation", regressors=(*MAIN_REGRESSORS, "log_pr")),
    Spec("lagged", "With last year's temperature", regressors=(*MAIN_REGRESSORS, "tas_lag1")),
    Spec("country_trends", "With country linear trends", trend=True),
    Spec("no_population", "Without log population", regressors=("tas",)),
    Spec("without_top", "Without the five units with most events", drop_top=True),
    Spec("floods", "Floods only (exploratory)", outcomes=("n_flood",), exploratory=True),
    Spec("storms", "Storms only (exploratory)", outcomes=("n_storm",), exploratory=True),
]

# The coefficient each row reports. With last year's temperature the lag is reported too.
REPORTED_TERMS = ["tas", "tas_lag1"]

# Geophysical is the reference group, so the interaction is the climate-related
# coefficient minus the geophysical one. A ratio above 1 means hotter years go with more
# climate-related events relative to geophysical ones, as in step 07's negative control.
STACKED_TERM = "tas_x_climate_related"
STACKED_ORDER = ["geophysical", "climate_related"]


def _row(spec_key, label, outcome, term, covariance, panel_fit, sd, exploratory) -> dict:
    per_degree = panel_models.effect(panel_fit, term, covariance)
    per_sd = panel_models.effect(panel_fit, term, covariance, scale=sd)
    return {
        "spec": spec_key,
        "label": label,
        "outcome": outcome,
        "term": term,
        "covariance": covariance,
        "exploratory": exploratory,
        "n_obs": panel_fit.n_obs,
        "n_units": panel_fit.n_units,
        "n_dropped": len(panel_fit.dropped),
        "dropped": " ".join(sorted(panel_fit.dropped)),
        **per_degree,
        "irr_per_sd": per_sd["irr"],
        "ci_low_per_sd": per_sd["ci_low"],
        "ci_high_per_sd": per_sd["ci_high"],
        "converged": panel_fit.converged,
    }


def estimate(panel: pd.DataFrame, sd: float) -> tuple[pd.DataFrame, dict]:
    """Fit every specification and the stacked negative control, and return their effects.

    Takes the panel from panel_data.build and the within-country standard deviation of
    temperature used for the per-SD rate ratios. Returns one row per specification,
    outcome and reported term, and a dict of the fits keyed by (spec, outcome) and
    ("stacked", "main"), which the report uses for the dropped units. Specifications that
    differ only in their errors share one fit.
    """
    top = panel_data.top_units(panel)
    fits = {}
    rows = []
    for spec in SPECS:
        data = panel[~panel["iso"].isin(top)] if spec.drop_top else panel
        for outcome in spec.outcomes:
            key = (spec.key, outcome)
            same_fit = ("main", outcome) if spec.key == "driscoll_kraay" else None
            if same_fit:
                fits[key] = fits[same_fit]
            else:
                fits[key] = panel_models.fit(data, outcome, list(spec.regressors), trend=spec.trend)
            for term in REPORTED_TERMS:
                if term in spec.regressors:
                    rows.append(
                        _row(
                            spec.key,
                            spec.label,
                            outcome,
                            term,
                            spec.covariance,
                            fits[key],
                            sd,
                            spec.exploratory,
                        )
                    )

    stacked = panel_models.stack(panel, {g: f"n_{g}" for g in STACKED_ORDER}, MAIN_REGRESSORS)
    regressors = [*MAIN_REGRESSORS, *(f"{r}_x_climate_related" for r in MAIN_REGRESSORS)]
    fits[("stacked", "main")] = stacked_fit = panel_models.fit(
        stacked, "count", regressors, unit="unit", time="time", cluster="iso"
    )
    for covariance, label in [
        ("cluster", "Negative control (ratio of IRRs)"),
        ("dk", "Negative control, Driscoll-Kraay errors"),
    ]:
        rows.append(
            _row(
                "stacked",
                label,
                "climate_vs_geophysical",
                STACKED_TERM,
                covariance,
                stacked_fit,
                sd,
                False,
            )
        )
    return pd.DataFrame(rows), {"fits": fits, "top": top}
