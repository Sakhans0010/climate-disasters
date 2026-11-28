"""Negative binomial models of yearly counts for step 07, and the stacked negative control.

The main model is an NB2 with a year trend plus the NOAA anomaly. The trend is chosen
among the candidates by AIC without seeing the anomaly. The stacked model fits both
groups at once, so its interaction compares the anomaly effect on climate-related
events with that on geophysical events.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    HessianInversionWarning,
)
from statsmodels.tsa.stattools import acf

from climate_disasters import diagnostics
from climate_disasters.global_trends import (
    EXTENDED_SPLINES,
    EXTENDED_WINDOW,
    GROUPS,
    PREDICTOR,
    PRESPECIFIED_TREND,
    TREND_CANDIDATES,
    WINDOWS,
    design,
    outcome_column,
    trend_basis,
    window_data,
)

LJUNG_BOX_LAGS = [5, 10]


ACF_LAGS = 10


ALPHA = 0.05


def _quiet_fit(fit):
    """Run a statsmodels fit, keeping its convergence warnings as notes.

    Optimiser warnings are expected near the edge of the parameter space, such as a
    negative binomial whose dispersion is close to zero, and SARIMAX warns about its
    starting values for some orders in the grid. They are recorded with the estimate
    rather than printed. Any other warning is raised again so it stays visible.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit()
    notes = set()
    for w in caught:
        if issubclass(
            w.category,
            (ConvergenceWarning, EstimationWarning, HessianInversionWarning, RuntimeWarning),
        ):
            notes.add(w.category.__name__)
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    result.fit_notes = ", ".join(sorted(notes))
    return result


def fit_nb(y: pd.Series, exog: pd.DataFrame, hac_lags: int | None = None):
    """Fit an NB2 negative binomial of y on exog and return the statsmodels result.

    With hac_lags the covariance is Newey-West (HAC, Bartlett kernel) with that many
    lags. Without it the covariance is the usual one, which is enough for comparing
    AIC because the likelihood does not depend on the covariance.
    """
    model = sm.NegativeBinomial(y.astype(float), exog, loglike_method="nb2")
    if hac_lags is None:
        return _quiet_fit(lambda: model.fit(disp=0, maxiter=500))
    return _quiet_fit(
        lambda: model.fit(disp=0, maxiter=500, cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    )


def pearson_residuals(result, y: pd.Series) -> np.ndarray:
    """Return the Pearson residuals of an NB2 fit: (y - mu) / sqrt(mu + alpha mu²)."""
    mu = np.asarray(result.predict(), dtype=float)
    alpha = float(result.params["alpha"])
    return (y.to_numpy(dtype=float) - mu) / np.sqrt(mu + alpha * mu**2)


def residual_checks(residuals: np.ndarray) -> dict[str, float]:
    """Return the lag-1 autocorrelation and Ljung-Box p-values of a residual series."""
    autocorrelation = acf(residuals, nlags=1, result_object=True).acf
    ljung = acorr_ljungbox(residuals, lags=LJUNG_BOX_LAGS, return_df=True)
    return {
        "acf_lag1": float(autocorrelation[1]),
        **{f"ljung_box_p_lag{lag}": float(ljung.loc[lag, "lb_pvalue"]) for lag in LJUNG_BOX_LAGS},
    }


def _effect(result, name: str, scale: str) -> dict:
    """The estimate of one coefficient on the reporting scale.

    "events per °C" reports the coefficient itself, a percent scale reports
    100 (exp(coefficient) - 1), and any other scale is a ratio, exp(coefficient).
    """
    coefficient = float(result.params[name])
    se = float(result.bse[name])
    low, high = (float(v) for v in result.conf_int().loc[name])
    if scale == "events per °C":
        transform = float
    elif scale.startswith("percent"):
        transform = lambda v: 100 * (float(np.exp(v)) - 1)  # noqa: E731
    else:
        transform = lambda v: float(np.exp(v))  # noqa: E731
    return {
        "scale": scale,
        "coefficient": coefficient,
        "se": se,
        "p_value": float(result.pvalues[name]),
        "effect": transform(coefficient),
        "ci_low": transform(low),
        "ci_high": transform(high),
    }


def select_trend(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Choose the year trend for one outcome and window by AIC, without the anomaly.

    Fits a trend-only NB2 for every candidate in TREND_CANDIDATES and returns one row
    per candidate with its AIC and whether it has the lowest. The anomaly never enters
    these fits, so the choice of trend cannot be steered by the anomaly's effect.
    """
    rows = []
    for trend in TREND_CANDIDATES:
        result = fit_nb(data[column], design(data, trend, with_anomaly=False))
        rows.append(
            {
                "trend": trend,
                "aic_trend_only": float(result.aic),
                "trend_only_converged": bool(result.mle_retvals["converged"]),
            }
        )
    table = pd.DataFrame(rows)
    table["selected"] = table["aic_trend_only"] == table["aic_trend_only"].min()
    return table


def nb_models(global_analysis: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Fit the trend-plus-anomaly NB2 under every candidate trend, for each group and window.

    Returns one row per group, window and trend with the incidence rate ratio per °C,
    its 95% Newey-West interval, the AIC with and without the anomaly, and checks on the
    Pearson residuals. Three model labels share these fits: nb_prespecified (the linear
    trend), nb_main (the trend select_trend chooses) and nb_trend_sensitivity (all).
    """
    rows = []
    for group, window in itertools.product(GROUPS, WINDOWS):
        data = window_data(global_analysis, window)
        column = outcome_column(outcome, group)
        lags = diagnostics.newey_west_lags(len(data))
        selection = select_trend(data, column).set_index("trend")
        chosen = selection.index[selection["selected"]][0]
        for trend in TREND_CANDIDATES:
            result = fit_nb(data[column], design(data, trend, with_anomaly=True), lags)
            row = {
                "outcome": outcome,
                "group": group,
                "window": window,
                "trend": trend,
                "selected_trend": chosen,
                **_effect(result, PREDICTOR, "IRR per °C"),
                "n": int(result.nobs),
                "aic": float(result.aic),
                "aic_trend_only": float(selection.loc[trend, "aic_trend_only"]),
                "trend_only_converged": bool(selection.loc[trend, "trend_only_converged"]),
                "alpha": float(result.params["alpha"]),
                "hac_lags": lags,
                **residual_checks(pearson_residuals(result, data[column])),
                "converged": bool(result.mle_retvals["converged"]),
                "notes": result.fit_notes,
            }
            labels = ["nb_trend_sensitivity"]
            if trend == PRESPECIFIED_TREND:
                labels.append("nb_prespecified")
            if trend == chosen:
                labels.append("nb_main")
            rows += [{"model": label, **row} for label in labels]
    return pd.DataFrame(rows)


def stack_groups(data: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Return climate-related and geophysical counts stacked, sorted by year then group.

    climate is 1 for climate-related rows and 0 for geophysical ones, so the geophysical
    group is the reference.
    """
    parts = [
        pd.DataFrame(
            {
                "year": data["year"],
                PREDICTOR: data[PREDICTOR].astype(float),
                "count": data[outcome_column(outcome, group)].astype(float),
                "climate": float(group == "climate_related"),
            }
        )
        for group in GROUPS
    ]
    stacked = pd.concat(parts, ignore_index=True)
    return stacked.sort_values(["year", "climate"], ignore_index=True)


def stacked_design(stacked: pd.DataFrame, trend: str, with_anomaly: bool) -> pd.DataFrame:
    """Return group, trend and group-by-trend columns and, if asked, the anomaly terms."""
    basis = trend_basis(stacked["year"], trend)
    parts = [
        stacked[["climate"]],
        basis,
        basis.mul(stacked["climate"], axis=0).add_prefix("climate_x_"),
    ]
    if with_anomaly:
        parts.append(stacked[[PREDICTOR]])
        parts.append(
            (stacked[PREDICTOR] * stacked["climate"]).rename("climate_x_anomaly").to_frame()
        )
    return sm.add_constant(pd.concat(parts, axis=1), has_constant="add")


def fit_stacked(stacked: pd.DataFrame, trend: str, lags: int):
    """Fit the stacked NB2 with the anomaly terms and Driscoll-Kraay errors.

    Takes the table from stack_groups, a trend and the Newey-West lag length. The errors
    are HAC on the sums over each year, which allows for both groups being correlated
    within a year.
    """
    exog = stacked_design(stacked, trend, True)
    model = sm.NegativeBinomial(stacked["count"], exog, loglike_method="nb2")
    time = (stacked["year"] - stacked["year"].min()).to_numpy()
    return _quiet_fit(
        lambda: model.fit(
            disp=0,
            maxiter=500,
            cov_type="hac-groupsum",
            cov_kwds={"time": time, "maxlags": lags},
        )
    )


def _stacked_row(result, outcome, window, trend, chosen, trend_only, lags) -> dict:
    return {
        "outcome": outcome,
        "group": "climate_vs_geophysical",
        "window": window,
        "trend": trend,
        "selected_trend": chosen,
        **_effect(result, "climate_x_anomaly", "ratio of IRRs"),
        "n": int(result.nobs),
        "aic": float(result.aic),
        "aic_trend_only": float(trend_only.aic),
        "trend_only_converged": bool(trend_only.mle_retvals["converged"]),
        "alpha": float(result.params["alpha"]),
        "hac_lags": lags,
        "converged": bool(result.mle_retvals["converged"]),
        "notes": result.fit_notes,
    }


def negative_control(global_analysis: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Fit the stacked NB2 negative-control test under every candidate trend.

    The model has group, trend, group x trend, anomaly and group x anomaly. The
    exponentiated group x anomaly coefficient is the ratio of the climate-related to the
    geophysical rate ratio per °C: above 1 if temperature relates to climate-related
    counts more than to geophysical ones. The trend is chosen by AIC among trend-only
    stacked fits, as in select_trend. Errors are Driscoll-Kraay (HAC on sums over each
    year), which allows for both groups being correlated within a year. Both groups share
    one dispersion parameter. Returns one row per window and trend. stacked_main marks
    the chosen trend and stacked_sensitivity covers all of them.
    """
    rows = []
    for window in WINDOWS:
        data = window_data(global_analysis, window)
        stacked = stack_groups(data, outcome)
        lags = diagnostics.newey_west_lags(len(data))
        trend_only = {
            trend: fit_nb(stacked["count"], stacked_design(stacked, trend, False))
            for trend in TREND_CANDIDATES
        }
        aic_trend_only = {trend: float(result.aic) for trend, result in trend_only.items()}
        chosen = min(TREND_CANDIDATES, key=lambda t: (aic_trend_only[t], TREND_CANDIDATES.index(t)))
        for trend in TREND_CANDIDATES:
            result = fit_stacked(stacked, trend, lags)
            row = _stacked_row(result, outcome, window, trend, chosen, trend_only[trend], lags)
            labels = ["stacked_sensitivity"] + (["stacked_main"] if trend == chosen else [])
            rows += [{"model": label, **row} for label in labels]
    return pd.DataFrame(rows)


def extended_spline_models(global_analysis: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Fit the NB2 and the stacked test with EXTENDED_SPLINES over EXTENDED_WINDOW.

    A sensitivity check added after the anomaly-blind rule chose its most flexible
    candidate. It shows whether the estimates move once the trend is more flexible
    still. These fits take no part in choosing the main specification. Returns rows
    labelled nb_extended_splines (one per group and trend) and stacked_extended_splines
    (one per trend), with the trend-only AIC for comparison with the candidates'.
    """
    data = window_data(global_analysis, EXTENDED_WINDOW)
    lags = diagnostics.newey_west_lags(len(data))
    rows = []
    for group in GROUPS:
        column = outcome_column(outcome, group)
        for trend in EXTENDED_SPLINES:
            trend_only = fit_nb(data[column], design(data, trend, with_anomaly=False))
            result = fit_nb(data[column], design(data, trend, with_anomaly=True), lags)
            rows.append(
                {
                    "model": "nb_extended_splines",
                    "outcome": outcome,
                    "group": group,
                    "window": EXTENDED_WINDOW,
                    "trend": trend,
                    **_effect(result, PREDICTOR, "IRR per °C"),
                    "n": int(result.nobs),
                    "aic": float(result.aic),
                    "aic_trend_only": float(trend_only.aic),
                    "trend_only_converged": bool(trend_only.mle_retvals["converged"]),
                    "alpha": float(result.params["alpha"]),
                    "hac_lags": lags,
                    **residual_checks(pearson_residuals(result, data[column])),
                    "converged": bool(result.mle_retvals["converged"]),
                    "notes": result.fit_notes,
                }
            )
    stacked = stack_groups(data, outcome)
    for trend in EXTENDED_SPLINES:
        trend_only = fit_nb(stacked["count"], stacked_design(stacked, trend, False))
        result = fit_stacked(stacked, trend, lags)
        row = _stacked_row(result, outcome, EXTENDED_WINDOW, trend, None, trend_only, lags)
        rows.append({"model": "stacked_extended_splines", **row})
    return pd.DataFrame(rows)
