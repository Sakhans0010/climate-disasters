"""Corrected global models of yearly disaster counts against the NOAA anomaly (RQ1, RQ2).

Step 06 found that the 2025 regression of counts on temperature fails because both
series trend, its errors are autocorrelated, and a straight line is fitted to a count.
This module fits the models that answer those problems, for climate-related and
geophysical events separately and for 1901-2021 and 2000-2021 side by side:

- a negative binomial (NB2) with a year trend plus the anomaly, the main model;
- first differences, OLS of the change in count on the change in anomaly;
- regression with ARIMA errors;
- a stacked negative binomial in which geophysical events are the negative control.

Every model function returns tidy rows, so the estimates table, the report and the
tests all read the same numbers. Distinct events (n_events_*) are the primary outcome;
country-event rows (n_rows_*) are a sensitivity check.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    HessianInversionWarning,
)
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf

from climate_disasters import diagnostics, report

GROUPS = ["climate_related", "geophysical"]
OUTCOME_SETS = {"events": "n_events_{group}", "rows": "n_rows_{group}"}
PRIMARY_OUTCOME = "events"
PREDICTOR = "noaa_anomaly"
WINDOWS = diagnostics.WINDOWS

# The trend is measured in decades from 2000. A fixed reference, rather than one taken
# from the data, means the out-of-sample fit on 1901-2000 cannot learn anything from
# the years it is asked to predict.
TREND_REFERENCE_YEAR = 2000

# Candidate year trends for the negative binomial, by the number of trend parameters
# beyond the intercept: linear 1, quadratic 2, natural cubic splines 3 to 6.
TREND_CANDIDATES = ["linear", "quadratic", "spline_3", "spline_4", "spline_5", "spline_6"]

# The trend specified before any model was fitted. It is reported as such, and the main
# specification uses the anomaly-blind rule in select_trend instead, because the probes
# showed the linear trend cannot follow the rise and plateau of recorded events.
PRESPECIFIED_TREND = "linear"

# Added after the anomaly-blind rule picked spline_6, its largest candidate, for both
# groups over 1901-2021. These splines are a sensitivity check only and are not
# candidates, so they cannot change the main specification.
EXTENDED_SPLINES = ["spline_7", "spline_8", "spline_9", "spline_10"]
EXTENDED_WINDOW = "1901-2021"

# Step 06 found a unit root in every series in levels, so the ARIMA errors are
# differenced once. The same d is used for 2000-2021, where stationarity was not tested.
ARIMA_D = 1
ARIMA_MAX_ORDER = 2

LJUNG_BOX_LAGS = [5, 10]
ACF_LAGS = 10
ALPHA = 0.05

# Out-of-sample evaluation fits on years up to TRAIN_LAST_YEAR and predicts the rest,
# using the observed anomaly, so it tests the models rather than forecasting.
TRAIN_LAST_YEAR = 2000

ESTIMATE_COLUMNS = [
    "model",
    "outcome",
    "group",
    "window",
    "trend",
    "selected_trend",
    "scale",
    "effect",
    "ci_low",
    "ci_high",
    "coefficient",
    "se",
    "p_value",
    "n",
    "aic",
    "aic_trend_only",
    "trend_only_converged",
    "alpha",
    "hac_lags",
    "arima_order",
    "acf_lag1",
    "ljung_box_p_lag5",
    "ljung_box_p_lag10",
    "converged",
    "n_dropped",
    "dropped_differences",
    "notes",
]


def outcome_column(outcome: str, group: str) -> str:
    """Return the global_analysis column for an outcome set ("events" or "rows") and group."""
    return OUTCOME_SETS[outcome].format(group=group)


def trend_basis(years: pd.Series, trend: str) -> pd.DataFrame:
    """Return the trend columns for one of TREND_CANDIDATES, indexed like years.

    Linear and quadratic trends are in decades from TREND_REFERENCE_YEAR. Splines are
    natural cubic regression splines (patsy's cr) with knots at quantiles of the years
    passed in, centred so they do not duplicate the model's intercept; spline_k has k
    columns. The basis depends only on the years, never on the anomaly or the outcome.
    """
    decades = (years - TREND_REFERENCE_YEAR) / 10
    if trend == "linear":
        return pd.DataFrame({"trend": decades}, index=years.index)
    if trend == "quadratic":
        return pd.DataFrame({"trend": decades, "trend_sq": decades**2}, index=years.index)
    df = int(trend.removeprefix("spline_"))
    basis = dmatrix(
        f"cr(year, df={df}, constraints='center') - 1",
        {"year": years.to_numpy(dtype=float)},
        return_type="dataframe",
    )
    basis.columns = [f"spline_{i + 1}" for i in range(df)]
    basis.index = years.index
    return basis


def design(data: pd.DataFrame, trend: str, with_anomaly: bool) -> pd.DataFrame:
    """Return the regressors: a constant, the trend columns and, if asked, the anomaly."""
    parts = [trend_basis(data["year"], trend)]
    if with_anomaly:
        parts.append(data[[PREDICTOR]].astype(float))
    return sm.add_constant(pd.concat(parts, axis=1), has_constant="add")


def _quiet_fit(fit):
    """Run a statsmodels fit, keeping its convergence warnings as notes.

    Optimiser warnings are expected near the edge of the parameter space, such as a
    negative binomial whose dispersion is close to zero, and SARIMAX warns about its
    starting values for some orders in the grid; they are recorded with the estimate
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
    lags; without it the covariance is the usual one, which is enough for comparing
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


def window_data(global_analysis: pd.DataFrame, window: str) -> pd.DataFrame:
    """Return the rows of global_analysis in one of WINDOWS, re-indexed from 0."""
    return diagnostics.window(global_analysis, window)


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


def first_differences(global_analysis: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Fit OLS of the yearly change in count on the change in anomaly, with Newey-West errors.

    The constant absorbs the average yearly drift in recording, so the slope is
    identified from year-to-year changes alone. Returns one row per group and window,
    with the slope in events per °C and checks on the residuals.
    """
    rows = []
    for group, window in itertools.product(GROUPS, WINDOWS):
        data = window_data(global_analysis, window)
        column = outcome_column(outcome, group)
        change = pd.DataFrame(
            {
                "d_count": data[column].astype(float).diff(),
                PREDICTOR: data[PREDICTOR].astype(float).diff(),
            }
        ).dropna()
        lags = diagnostics.newey_west_lags(len(change))
        result = sm.OLS(change["d_count"], sm.add_constant(change[[PREDICTOR]])).fit(
            cov_type="HAC", cov_kwds={"maxlags": lags}
        )
        rows.append(
            {
                "model": "first_differences",
                "outcome": outcome,
                "group": group,
                "window": window,
                **_effect(result, PREDICTOR, "events per °C"),
                "n": int(result.nobs),
                "hac_lags": lags,
                **residual_checks(result.resid.to_numpy()),
                "converged": True,
                "notes": "",
            }
        )
    return pd.DataFrame(rows)


LOG_METHODS = {"drop_zero": "log_first_differences", "log1p": "log1p_first_differences"}


def log_changes(data: pd.DataFrame, column: str, method: str) -> pd.DataFrame:
    """Return the yearly change in log count and in anomaly, one row per year after the first.

    With method "drop_zero" a year with no recorded event has no log count, so the two
    differences that touch it are dropped and listed in the column dropped; nothing is
    imputed. With "log1p" the log of count + 1 is used instead, which keeps every year
    but makes the slope only approximately a percent change where counts are small.
    """
    counts = data[column].astype(float)
    if method == "drop_zero":
        logs = np.log(counts.where(counts > 0))
    elif method == "log1p":
        logs = np.log1p(counts)
    else:
        raise ValueError(f"unknown method {method!r}")
    changes = pd.DataFrame(
        {
            "year": data["year"],
            "d_log": logs.diff(),
            PREDICTOR: data[PREDICTOR].astype(float).diff(),
        }
    ).iloc[1:]
    changes["dropped"] = changes["d_log"].isna()
    return changes


def _dropped_text(changes: pd.DataFrame) -> str:
    return ", ".join(f"{int(y) - 1}-{int(y)}" for y in changes.loc[changes["dropped"], "year"])


def log_first_differences(
    global_analysis: pd.DataFrame, outcome: str, method: str = "drop_zero"
) -> pd.DataFrame:
    """Fit OLS of the yearly change in log count on the change in anomaly, Newey-West errors.

    On the log scale the slope is a relative change, reported as percent change per °C,
    so the two groups can be compared even though climate-related counts are about ten
    times larger. The constant absorbs the average yearly growth in recording. Dropped
    differences (method "drop_zero") leave short gaps in the early years, which the
    Newey-West errors treat as if the remaining years were consecutive. Returns one row
    per group and window.
    """
    rows = []
    for group, window in itertools.product(GROUPS, WINDOWS):
        data = window_data(global_analysis, window)
        changes = log_changes(data, outcome_column(outcome, group), method)
        kept = changes[~changes["dropped"]]
        lags = diagnostics.newey_west_lags(len(kept))
        result = sm.OLS(kept["d_log"], sm.add_constant(kept[[PREDICTOR]])).fit(
            cov_type="HAC", cov_kwds={"maxlags": lags}
        )
        rows.append(
            {
                "model": LOG_METHODS[method],
                "outcome": outcome,
                "group": group,
                "window": window,
                **_effect(result, PREDICTOR, "percent per °C"),
                "n": int(result.nobs),
                "hac_lags": lags,
                **residual_checks(result.resid.to_numpy()),
                "converged": True,
                "n_dropped": int(changes["dropped"].sum()),
                "dropped_differences": _dropped_text(changes),
                "notes": "",
            }
        )
    return pd.DataFrame(rows)


def stacked_log_first_differences(
    global_analysis: pd.DataFrame, outcome: str, method: str = "drop_zero"
) -> pd.DataFrame:
    """Fit the year-to-year negative-control test on log changes, with Driscoll-Kraay errors.

    Stacks both groups' changes in log count and regresses them on group, change in
    anomaly and group x change in anomaly. The interaction, reported as
    100 (exp(coefficient) - 1), is the percent by which the climate-related response per
    °C exceeds the geophysical one: 0 if temperature relates to both alike. Errors are
    HAC on the sums over each year, as in fit_stacked. Returns one row per window.
    """
    rows = []
    for window in WINDOWS:
        data = window_data(global_analysis, window)
        parts = []
        for group in GROUPS:
            changes = log_changes(data, outcome_column(outcome, group), method)
            parts.append(changes.assign(climate=float(group == "climate_related")))
        stacked = pd.concat(parts, ignore_index=True)
        kept = stacked[~stacked["dropped"]].sort_values(["year", "climate"], ignore_index=True)
        exog = sm.add_constant(
            kept[["climate", PREDICTOR]].assign(climate_x_anomaly=kept["climate"] * kept[PREDICTOR])
        )
        lags = diagnostics.newey_west_lags(kept["year"].nunique())
        time = (kept["year"] - kept["year"].min()).to_numpy()
        result = sm.OLS(kept["d_log"], exog).fit(
            cov_type="hac-groupsum", cov_kwds={"time": time, "maxlags": lags}
        )
        rows.append(
            {
                "model": f"stacked_{LOG_METHODS[method]}",
                "outcome": outcome,
                "group": "climate_vs_geophysical",
                "window": window,
                **_effect(result, "climate_x_anomaly", "percent difference per °C"),
                "n": int(result.nobs),
                "hac_lags": lags,
                "converged": True,
                "n_dropped": int(stacked["dropped"].sum()),
                "dropped_differences": "; ".join(
                    f"{GROUP_LABELS[g]}: {_dropped_text(c)}"
                    for g, c in zip(GROUPS, parts, strict=True)
                    if c["dropped"].any()
                ),
                "notes": "",
            }
        )
    return pd.DataFrame(rows)


def fit_arima_errors(y: pd.Series, x: pd.Series, order: tuple[int, int, int]):
    """Fit a regression of y on x with ARIMA(order) errors and a drift, by SARIMAX.

    With d = 1, trend="c" is the constant of the differenced equation, the same drift
    as in first_differences.
    """
    model = SARIMAX(y.astype(float), exog=x.astype(float), order=order, trend="c")
    return _quiet_fit(lambda: model.fit(disp=False, maxiter=500))


ARIMA_ORDERS = [
    (p, ARIMA_D, q) for p in range(ARIMA_MAX_ORDER + 1) for q in range(ARIMA_MAX_ORDER + 1)
]


def select_arima_order(y: pd.Series, x: pd.Series) -> tuple[tuple[int, int, int], object]:
    """Fit every order in ARIMA_ORDERS and return the one with the lowest AIC, with its fit.

    Ties go to the smaller order, so the choice does not depend on the order of the grid.
    """
    fits = {order: fit_arima_errors(y, x, order) for order in ARIMA_ORDERS}
    order = min(fits, key=lambda o: (fits[o].aic, o))
    return order, fits[order]


def arima_errors(global_analysis: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Fit regression with ARIMA(p, ARIMA_D, q) errors, choosing p and q by AIC.

    p and q range over 0 to ARIMA_MAX_ORDER. Returns one row per group and window with
    the chosen order, the anomaly effect in events per °C and Ljung-Box tests on the
    standardised residuals. The model treats the count as continuous.
    """
    rows = []
    for group, window in itertools.product(GROUPS, WINDOWS):
        data = window_data(global_analysis, window)
        column = outcome_column(outcome, group)
        order, result = select_arima_order(data[column], data[PREDICTOR])
        ljung = result.test_serial_correlation("ljungbox", lags=max(LJUNG_BOX_LAGS))[0]
        residuals = result.standardized_forecasts_error[0][result.loglikelihood_burn :]
        rows.append(
            {
                "model": "arima_errors",
                "outcome": outcome,
                "group": group,
                "window": window,
                **_effect(result, PREDICTOR, "events per °C"),
                "n": int(result.nobs),
                "aic": float(result.aic),
                "arima_order": f"({order[0]},{order[1]},{order[2]})",
                "acf_lag1": float(acf(residuals, nlags=1, result_object=True).acf[1]),
                **{f"ljung_box_p_lag{lag}": float(ljung[1, lag - 1]) for lag in LJUNG_BOX_LAGS},
                "converged": bool(result.mle_retvals["converged"]),
                "notes": result.fit_notes,
            }
        )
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
    one dispersion parameter. Returns one row per window and trend; stacked_main marks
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
    candidate: it shows whether the estimates move once the trend is more flexible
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


def year_anomaly_correlation(global_analysis: pd.DataFrame) -> pd.DataFrame:
    """Return the Pearson correlation between year and anomaly in each window.

    In a model with a trend and the anomaly, the anomaly effect is identified only from
    the anomaly's deviations from the trend, so a high correlation leaves little of it.
    """
    rows = []
    for window in WINDOWS:
        data = window_data(global_analysis, window)
        rows.append(
            {
                "window": window,
                "n": len(data),
                "correlation": float(np.corrcoef(data["year"], data[PREDICTOR])[0, 1]),
            }
        )
    return pd.DataFrame(rows)


OUT_OF_SAMPLE_MODELS = ["linear_2025", "trend_only_nb", "trend_anomaly_nb", "naive"]


def split_train_test(global_analysis: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the full window at TRAIN_LAST_YEAR into training and test years."""
    data = window_data(global_analysis, "1901-2021")
    train = data[data["year"] <= TRAIN_LAST_YEAR].reset_index(drop=True)
    test = data[data["year"] > TRAIN_LAST_YEAR].reset_index(drop=True)
    return train, test


def out_of_sample_predictions(global_analysis: pd.DataFrame) -> pd.DataFrame:
    """Fit four models on 1901-2000 and predict 2001-2021 with the observed anomaly.

    The models are the 2025 linear regression of count on anomaly, a linear-trend NB2,
    the same NB2 plus the anomaly, and a naive model that repeats the last training
    value. Every fit sees only the training rows; the test rows are used only to build
    the predictors and to compare. Returns one row per group, model and test year.
    """
    train, test = split_train_test(global_analysis)
    rows = []
    for group in GROUPS:
        column = outcome_column(PRIMARY_OUTCOME, group)
        linear = sm.OLS(train[column].astype(float), sm.add_constant(train[[PREDICTOR]])).fit()
        trend_only = fit_nb(train[column], design(train, "linear", False))
        trend_anomaly = fit_nb(train[column], design(train, "linear", True))
        predictions = {
            "linear_2025": linear.predict(sm.add_constant(test[[PREDICTOR]], has_constant="add")),
            "trend_only_nb": trend_only.predict(design(test, "linear", False)),
            "trend_anomaly_nb": trend_anomaly.predict(design(test, "linear", True)),
            "naive": pd.Series(float(train[column].iloc[-1]), index=test.index),
        }
        for model in OUT_OF_SAMPLE_MODELS:
            rows.append(
                pd.DataFrame(
                    {
                        "group": group,
                        "model": model,
                        "year": test["year"],
                        "observed": test[column].astype(float),
                        "predicted": np.asarray(predictions[model], dtype=float),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def out_of_sample_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return the mean absolute error and root mean squared error per group and model."""
    error = predictions["observed"] - predictions["predicted"]
    table = (
        predictions.assign(abs_error=error.abs(), sq_error=error**2)
        .groupby(["group", "model"], sort=False)
        .agg(mae=("abs_error", "mean"), mse=("sq_error", "mean"))
        .reset_index()
    )
    table["rmse"] = np.sqrt(table.pop("mse"))
    return table


def estimates(global_analysis: pd.DataFrame) -> pd.DataFrame:
    """Return every model estimate as one table, one row per model, outcome, group, window
    and, for the trend sensitivity, trend.
    """
    parts = []
    for outcome in OUTCOME_SETS:
        parts += [
            nb_models(global_analysis, outcome),
            first_differences(global_analysis, outcome),
            *[log_first_differences(global_analysis, outcome, m) for m in LOG_METHODS],
            *[stacked_log_first_differences(global_analysis, outcome, m) for m in LOG_METHODS],
            arima_errors(global_analysis, outcome),
            negative_control(global_analysis, outcome),
            extended_spline_models(global_analysis, outcome),
        ]
    table = pd.concat(parts, ignore_index=True).reindex(columns=ESTIMATE_COLUMNS)
    return table


TREND_LABELS = {
    "linear": "Linear",
    "quadratic": "Quadratic",
    **{f"spline_{k}": f"Spline, {k} df" for k in range(3, 11)},
}
GROUP_LABELS = {
    "climate_related": "Climate-related",
    "geophysical": "Geophysical",
    "climate_vs_geophysical": "Climate vs geophysical",
}
MODEL_LABELS = {
    "linear_2025": "2025 linear model",
    "trend_only_nb": "Trend only (NB, linear trend)",
    "trend_anomaly_nb": "Trend + anomaly (NB, linear trend)",
    "naive": "Naive (2000 value repeated)",
}


def fmt_interval(effect: float, low: float, high: float, digits: int = 2) -> str:
    """Return an estimate with its 95% interval, such as 1.11 (0.67 to 1.82)."""
    return f"{effect:,.{digits}f} ({low:,.{digits}f} to {high:,.{digits}f})"


def fmt_percent(row) -> str:
    """Return a percent change with its 95% interval, such as +127% (+40% to +268%)."""
    return f"{row.effect:+.0f}% ({row.ci_low:+.0f}% to {row.ci_high:+.0f}%)"


def ci(row, digits: int = 2) -> str:
    """Return a row's effect with its 95% interval, as fmt_interval does."""
    return fmt_interval(row.effect, row.ci_low, row.ci_high, digits)


def _excludes(row, null: float) -> bool:
    return row.ci_low > null or row.ci_high < null


def _pick(table: pd.DataFrame, **where) -> pd.DataFrame:
    for column, value in where.items():
        table = table[table[column] == value]
    return table


def _one(table: pd.DataFrame, **where):
    rows = _pick(table, **where)
    assert len(rows) == 1, where
    return next(rows.itertuples())


def expected_pattern(estimates: pd.DataFrame) -> dict[str, bool]:
    """Return the facts the report's interpretive paragraphs rely on, each true or false.

    The interpretation was written after seeing the final estimates. render prints it
    only when every fact still holds, so a change in the data cannot leave the report
    asserting a pattern the numbers no longer show.
    """
    events = _pick(estimates, outcome=PRIMARY_OUTCOME)
    sens = _pick(events, model="nb_trend_sensitivity")
    climate_full = _pick(sens, group="climate_related", window="1901-2021")
    splines = climate_full[climate_full["trend"].str.startswith("spline")]
    rigid = climate_full[climate_full["trend"].isin(["linear", "quadratic"])]
    climate_recent = _pick(sens, group="climate_related", window="2000-2021")
    changes = events[events["model"].isin(["first_differences", "arima_errors"])]
    stacked_recent = _pick(events, model="stacked_sensitivity", window="2000-2021")
    rows = _pick(estimates, outcome="rows")
    rows_sens = _pick(rows, model="nb_trend_sensitivity")
    log_events = _pick(events, model="log_first_differences")
    stacked_log = _pick(events, model="stacked_log_first_differences")
    return {
        "climate full window: main interval includes 1": not _excludes(
            _one(events, model="nb_main", group="climate_related", window="1901-2021"), 1
        ),
        "climate full window: every spline interval includes 1": not any(
            _excludes(r, 1) for r in splines.itertuples()
        ),
        "climate full window: linear and quadratic below 1": bool((rigid["ci_high"] < 1).all()),
        "climate 2000-2021: every trend above 1": bool((climate_recent["ci_low"] > 1).all()),
        "geophysical: main interval includes 1 in both windows": not any(
            _excludes(r, 1)
            for r in _pick(events, model="nb_main", group="geophysical").itertuples()
        ),
        "negative control: main ratio includes 1 in both windows": not any(
            _excludes(r, 1) for r in _pick(events, model="stacked_main").itertuples()
        ),
        "change models: climate above 0 in both windows": bool(
            (_pick(changes, group="climate_related")["ci_low"] > 0).all()
        ),
        "change models: geophysical includes 0 in both windows": not any(
            _excludes(r, 0) for r in _pick(changes, group="geophysical").itertuples()
        ),
        "geophysical: some trend gives an interval excluding 1": any(
            _excludes(r, 1) for r in _pick(sens, group="geophysical").itertuples()
        ),
        "negative control 2000-2021: only the three most flexible splines exclude 1, none "
        "favoured by AIC": set(stacked_recent.loc[stacked_recent["ci_low"] > 1, "trend"])
        == set(TREND_CANDIDATES[-3:])
        and not (stacked_recent["ci_high"] < 1).any()
        and bool(
            (
                stacked_recent.loc[
                    stacked_recent["trend"].isin(TREND_CANDIDATES[-3:]), "aic_trend_only"
                ]
                > stacked_recent["aic_trend_only"].min()
            ).all()
        ),
        "rows: geophysical 2000-2021 NB never converges": not _pick(
            rows_sens, group="geophysical", window="2000-2021"
        )["converged"]
        .astype(bool)
        .any(),
        "rows: geophysical 2000-2021 first differences below 0": _one(
            rows, model="first_differences", group="geophysical", window="2000-2021"
        ).ci_high
        < 0,
        "rows: climate ARIMA intervals include 0 in both windows": not any(
            _excludes(r, 0)
            for r in _pick(rows, model="arima_errors", group="climate_related").itertuples()
        ),
        "log changes 1901-2021: both groups include 0": not any(
            _excludes(r, 0) for r in _pick(log_events, window="1901-2021").itertuples()
        ),
        "log changes 2000-2021: climate above 0, geophysical includes 0": (
            _one(log_events, group="climate_related", window="2000-2021").ci_low > 0
            and not _excludes(_one(log_events, group="geophysical", window="2000-2021"), 0)
        ),
        "log changes 2000-2021: geophysical estimate below 0": _one(
            log_events, group="geophysical", window="2000-2021"
        ).effect
        < 0,
        "year-to-year negative control: above 0 over 2000-2021, includes 0 over 1901-2021": (
            _one(stacked_log, window="2000-2021").ci_low > 0
            and not _excludes(_one(stacked_log, window="1901-2021"), 0)
        ),
        "rows: geophysical log change 2000-2021 below 0": _one(
            _pick(rows, model="log_first_differences"), group="geophysical", window="2000-2021"
        ).ci_high
        < 0,
    }


def render(parts: dict) -> str:
    """Return the global models report as markdown.

    Takes the dict the script computed: the estimates table, the year-anomaly
    correlations, and the out-of-sample predictions and errors. Every number in the text
    comes from parts. The interpretive paragraphs appear only while expected_pattern
    holds; otherwise the report says the interpretation needs revising.
    """
    est = parts["estimates"]
    events = _pick(est, outcome=PRIMARY_OUTCOME)
    rows_outcome = _pick(est, outcome="rows")
    correlation = parts["correlation"].set_index("window")["correlation"]
    errors, predictions = parts["oos_errors"], parts["oos_predictions"]
    pattern = expected_pattern(est)
    pattern_holds = all(pattern.values())

    r_full, r_recent = correlation["1901-2021"], correlation["2000-2021"]

    pre = _pick(events, model="nb_prespecified")
    main = _pick(events, model="nb_main")
    check_rows = []
    for row in pre.itertuples():
        chosen = _one(main, group=row.group, window=row.window)
        check_rows.append(
            {
                "Group": GROUP_LABELS[row.group],
                "Window": row.window,
                "IRR per °C, linear trend": ci(row),
                "AIC with anomaly, linear trend": f"{row.aic:.1f}",
                "AIC with anomaly, selected trend": (
                    f"{chosen.aic:.1f} ({TREND_LABELS[chosen.trend]})"
                ),
                "Pearson ACF lag 1": f"{row.acf_lag1:.2f}",
                "Ljung-Box p, lag 10": diagnostics.fmt_p(row.ljung_box_p_lag10),
            }
        )
    linear_table = pd.DataFrame(check_rows)

    main_table = pd.DataFrame(
        [
            {
                "Group": GROUP_LABELS[r.group],
                "Window": r.window,
                "Selected trend": TREND_LABELS[r.trend],
                "IRR per °C (95% CI)": ci(r),
                "p": diagnostics.fmt_p(r.p_value),
                "α": f"{r.alpha:.3f}",
                "Pearson ACF lag 1": f"{r.acf_lag1:.2f}",
                "Ljung-Box p, lag 10": diagnostics.fmt_p(r.ljung_box_p_lag10),
            }
            for r in main.itertuples()
        ]
    )

    sens = _pick(events, model="nb_trend_sensitivity")
    sensitivity_table = pd.DataFrame(
        [
            {
                "Group": GROUP_LABELS[r.group],
                "Window": r.window,
                "Trend": TREND_LABELS[r.trend]
                + (" (selected)" if r.trend == r.selected_trend else ""),
                "AIC, trend only": f"{r.aic_trend_only:.1f}"
                + ("" if r.trend_only_converged else "*"),
                "IRR per °C (95% CI)": ci(r) + ("" if r.converged else "*"),
                "p": diagnostics.fmt_p(r.p_value),
            }
            for r in sens.itertuples()
        ]
    )

    def summary(group, window):
        rows = _pick(sens, group=group, window=window)
        above = int((rows["ci_low"] > 1).sum())
        below = int((rows["ci_high"] < 1).sum())
        return rows["effect"].min(), rows["effect"].max(), above, below, len(rows)

    lines_sensitivity = []
    for group in GROUPS:
        for window in WINDOWS:
            low, high, above, below, total = summary(group, window)
            lines_sensitivity.append(
                f"{GROUP_LABELS[group]} events, {window}: IRR from {low:.2f} to {high:.2f}; "
                f"interval above 1 under {above} of {total} trends, below 1 under {below}."
            )

    stacked = _pick(events, model="stacked_sensitivity")
    stacked_table = pd.DataFrame(
        [
            {
                "Window": r.window,
                "Trend": TREND_LABELS[r.trend]
                + (" (selected)" if r.trend == r.selected_trend else ""),
                "AIC, trend only": f"{r.aic_trend_only:.1f}"
                + ("" if r.trend_only_converged else "*"),
                "Ratio of IRRs (95% CI)": ci(r) + ("" if r.converged else "*"),
                "p": diagnostics.fmt_p(r.p_value),
            }
            for r in stacked.itertuples()
        ]
    )
    stacked_main = _pick(events, model="stacked_main")

    changes = events[events["model"].isin(["first_differences", "arima_errors"])]
    change_table = pd.DataFrame(
        [
            {
                "Model": "First differences" if r.model == "first_differences" else "ARIMA errors",
                "Group": GROUP_LABELS[r.group],
                "Window": r.window,
                "Order": r.arima_order if isinstance(r.arima_order, str) else "",
                "Events per °C (95% CI)": ci(r, 1),
                "p": diagnostics.fmt_p(r.p_value),
                "Ljung-Box p, lag 10": diagnostics.fmt_p(r.ljung_box_p_lag10),
            }
            for r in changes.itertuples()
        ]
    )

    error_table = pd.DataFrame(
        [
            {
                "Group": GROUP_LABELS[r.group],
                "Model": MODEL_LABELS[r.model],
                "MAE": f"{r.mae:.1f}",
                "RMSE": f"{r.rmse:.1f}",
            }
            for r in errors.itertuples()
        ]
    )
    climate_errors = _pick(errors, group="climate_related").set_index("model")
    best_climate = climate_errors["mae"].idxmin()
    trend_only_2021 = _one(predictions, group="climate_related", model="trend_only_nb", year=2021)
    observed_recent = _pick(predictions, group="climate_related", model="naive")["observed"]

    rows_order = [
        "nb_main",
        "first_differences",
        "arima_errors",
        "log_first_differences",
        "stacked_main",
        "stacked_log_first_differences",
    ]
    sensitivity_rows = (
        rows_outcome[rows_outcome["model"].isin(rows_order)]
        .assign(order=lambda t: t["model"].map(rows_order.index))
        .sort_values("order", kind="stable")
    )
    rows_table = pd.DataFrame(
        [
            {
                "Model": {
                    "nb_main": "NB, selected trend (IRR)",
                    "first_differences": "First differences (per °C)",
                    "arima_errors": "ARIMA errors (per °C)",
                    "stacked_main": "Negative control (ratio of IRRs)",
                    "log_first_differences": "Log first differences (% per °C)",
                    "stacked_log_first_differences": "Negative control, year to year (%)",
                }[r.model],
                "Group": GROUP_LABELS[r.group],
                "Window": r.window,
                "Estimate (95% CI)": (
                    fmt_percent(r)
                    if r.scale.startswith("percent")
                    else fmt_interval(
                        r.effect, r.ci_low, r.ci_high, 2 if r.scale != "events per °C" else 1
                    )
                )
                + ("" if r.converged else "*"),
                "p": diagnostics.fmt_p(r.p_value),
            }
            for r in sensitivity_rows.itertuples()
        ]
    )

    failed_fits = est[
        ~est["converged"].astype(bool)
        & est["model"].isin(
            ["nb_trend_sensitivity", "stacked_sensitivity", "first_differences", "arima_errors"]
        )
    ]
    failed_where = sorted({(r.group, r.window) for r in failed_fits.itertuples()})
    where_text = " and ".join(f"{GROUP_LABELS[g].lower()} events over {w}" for g, w in failed_where)
    events_sens_failed = sorted(
        {(r.group, r.window) for r in _pick(sens, converged=False).itertuples()}
    )
    main_failed = _pick(events, converged=False)
    main_failed = main_failed[main_failed["model"].isin(["nb_main", "stacked_main"])]
    if failed_fits.empty:
        convergence_text = "Every fit converged."
    else:
        at_bound = bool((failed_fits["alpha"].dropna() < 1e-3).all())
        convergence_text = (
            f"{len(failed_fits)} fits did not converge, all of them for {where_text}"
            + (
                ", where the negative binomial's dispersion is at its lower bound of 0"
                if at_bound
                else ""
            )
            + ". They are marked in the tables. "
            + (
                "None of them is a main specification for distinct events."
                if main_failed.empty
                else "Some are main specifications for distinct events, so those estimates "
                "need care."
            )
        )
    sensitivity_intro_failed = (
        ", which happens for "
        + " and ".join(f"{GROUP_LABELS[g].lower()} events over {w}" for g, w in events_sens_failed)
        if events_sens_failed
        else ""
    )

    def ljung(row):
        return diagnostics.fmt_p(row.ljung_box_p_lag10)

    recent_linear = []
    for group in GROUPS:
        linear_row = _one(pre, group=group, window="2000-2021")
        chosen_row = _one(main, group=group, window="2000-2021")
        if chosen_row.trend == PRESPECIFIED_TREND:
            recent_linear.append(
                f"for {GROUP_LABELS[group].lower()} events it is the selected trend"
            )
        else:
            recent_linear.append(
                f"for {GROUP_LABELS[group].lower()} events its AIC is only "
                f"{linear_row.aic - chosen_row.aic:.1f} higher than the selected trend's"
            )
    recent_linear_text = (
        "Over 2000-2021 the linear trend fits well: " + "; ".join(recent_linear) + "."
    )

    residual_sentences = " ".join(
        f"For {GROUP_LABELS[r.group].lower()} events over 1901-2021 the selected model's "
        "Pearson residuals "
        + ("pass" if r.ljung_box_p_lag10 >= ALPHA else "fail")
        + f" the Ljung-Box test at lag 10 (p {ljung(r)}, lag-1 autocorrelation {r.acf_lag1:.2f})."
        for r in _pick(main, window="1901-2021").itertuples()
    )
    fd_full = _pick(changes, model="first_differences", window="1901-2021")
    fd_failing = [r for r in fd_full.itertuples() if r.ljung_box_p_lag10 < ALPHA]
    arima_passes = bool((_pick(changes, model="arima_errors")["ljung_box_p_lag10"] >= ALPHA).all())
    fd_residual_text = (
        "The first-difference residuals for 1901-2021 remain autocorrelated for "
        + " and ".join(
            f"{GROUP_LABELS[r.group].lower()} events (Ljung-Box p {ljung(r)} at lag 10)"
            for r in fd_failing
        )
        + ", which the Newey-West errors allow for. "
        if fd_failing
        else "The first-difference residuals for 1901-2021 pass the Ljung-Box test at lag 10. "
    ) + (
        "The ARIMA-error residuals pass the Ljung-Box test at lag 10 in every case."
        if arima_passes
        else "Some ARIMA-error residuals fail the Ljung-Box test at lag 10."
    )
    boundary = _pick(main, trend=TREND_CANDIDATES[-1])
    boundary_text = (
        "For "
        + " and ".join(
            f"{GROUP_LABELS[r.group].lower()} events over {r.window}" for r in boundary.itertuples()
        )
        + " the rule picks the most flexible candidate, a spline with "
        + f"{TREND_CANDIDATES[-1].removeprefix('spline_')} df, "
        "so a still more flexible trend might fit better. The candidate set has not been "
        "widened; splines with 7 to 10 df are fitted separately below as a sensitivity check."
        if not boundary.empty
        else ""
    )

    climate_pre_full = _one(pre, group="climate_related", window="1901-2021")
    climate_main_full = _one(main, group="climate_related", window="1901-2021")
    geo_pre_full = _one(pre, group="geophysical", window="1901-2021")
    geo_main_full = _one(main, group="geophysical", window="1901-2021")
    climate_main_recent = _one(main, group="climate_related", window="2000-2021")
    geo_main_recent = _one(main, group="geophysical", window="2000-2021")
    stacked_full = _one(stacked_main, window="1901-2021")
    stacked_recent = _one(stacked_main, window="2000-2021")
    fd_climate_full = _one(
        changes, model="first_differences", group="climate_related", window="1901-2021"
    )
    fd_climate_recent = _one(
        changes, model="first_differences", group="climate_related", window="2000-2021"
    )
    arima_climate_full = _one(
        changes, model="arima_errors", group="climate_related", window="1901-2021"
    )
    arima_climate_recent = _one(
        changes, model="arima_errors", group="climate_related", window="2000-2021"
    )

    recent_effects = _pick(sens, group="climate_related", window="2000-2021")["effect"]
    recent_range = (recent_effects.min(), recent_effects.max())

    climate_ljung, geo_ljung = ljung(climate_pre_full), ljung(geo_pre_full)
    linear_ljung_text = (
        f"Ljung-Box p {climate_ljung} at lag 10 for both"
        if climate_ljung == geo_ljung
        else f"Ljung-Box p {climate_ljung} and {geo_ljung} at lag 10"
    )

    extended = _pick(events, model="nb_extended_splines")
    stacked_extended = _pick(events, model="stacked_extended_splines")
    last_candidate = TREND_CANDIDATES[-1]
    beyond = {
        "climate_related": pd.concat(
            [
                _pick(sens, group="climate_related", window=EXTENDED_WINDOW, trend=last_candidate),
                _pick(extended, group="climate_related"),
            ]
        ),
        "geophysical": pd.concat(
            [
                _pick(sens, group="geophysical", window=EXTENDED_WINDOW, trend=last_candidate),
                _pick(extended, group="geophysical"),
            ]
        ),
        "climate_vs_geophysical": pd.concat(
            [
                _pick(stacked, window=EXTENDED_WINDOW, trend=last_candidate),
                stacked_extended,
            ]
        ),
    }
    extended_table = pd.DataFrame(
        [
            {
                "Estimate": "Ratio of IRRs (stacked)"
                if key == "climate_vs_geophysical"
                else f"IRR, {GROUP_LABELS[key].lower()}",
                "Trend": TREND_LABELS[r.trend]
                + (" (largest candidate)" if r.trend == last_candidate else ""),
                "AIC, trend only": f"{r.aic_trend_only:.1f}"
                + ("" if r.trend_only_converged else "*"),
                "Estimate per °C (95% CI)": ci(r) + ("" if r.converged else "*"),
                "p": diagnostics.fmt_p(r.p_value),
            }
            for key, rows in beyond.items()
            for r in rows.itertuples()
        ]
    )
    beyond_names = {
        "climate_related": "the climate-related rate ratio",
        "geophysical": "the geophysical rate ratio",
        "climate_vs_geophysical": "the stacked ratio of rate ratios",
    }
    stable = {}
    beyond_sentences = []
    for key, rows in beyond.items():
        excluding = [TREND_LABELS[r.trend] for r in rows.itertuples() if _excludes(r, 1)]
        stable[key] = not excluding
        beyond_sentences.append(
            f"From {last_candidate.removeprefix('spline_')} to "
            f"{EXTENDED_SPLINES[-1].removeprefix('spline_')} df {beyond_names[key]} ranges from "
            f"{rows['effect'].min():.2f} to {rows['effect'].max():.2f}"
            + (
                ", and every interval includes 1."
                if not excluding
                else f"; the interval excludes 1 under {', '.join(excluding).lower()}."
            )
        )
    model_names = {
        "climate_related": "climate-related events",
        "geophysical": "geophysical events",
        "climate_vs_geophysical": "the stacked model",
    }
    aic_sentences = []
    for key, rows in beyond.items():
        best = rows.loc[rows["aic_trend_only"].idxmin()]
        if best["trend"] != last_candidate:
            at_candidate = _one(rows, trend=last_candidate).aic_trend_only
            aic_sentences.append(
                f"for {model_names[key]} the trend-only AIC is lowest at "
                f"{best['trend'].removeprefix('spline_')} df ({best['aic_trend_only']:.1f}, "
                f"against {at_candidate:.1f} at {last_candidate.removeprefix('spline_')} df)"
            )
    aic_text = (
        "Had these splines been candidates, the rule would have chosen differently: "
        + "; ".join(aic_sentences)
        + ". They were added only to test stability, and the main specification is unchanged."
        if aic_sentences
        else "The trend-only AIC is lowest at 6 df in every case, so the rule's choice would "
        "not change had these splines been candidates."
    )
    stable_text = (
        "The climate-related estimate and the stacked negative-control test are stable "
        "beyond 6 df, so the full-record conclusion does not depend on where the candidate "
        "set stopped."
        if stable["climate_related"] and stable["climate_vs_geophysical"]
        else "The climate-related estimate or the stacked test is not stable beyond 6 df, so "
        "the full-record conclusion depends on how flexible the trend is allowed to be."
    )

    global_analysis = parts["global_analysis"]
    full_data = window_data(global_analysis, "1901-2021")
    recent_data = window_data(global_analysis, "2000-2021")
    size_ratio = (
        recent_data["n_events_climate_related"].sum() / recent_data["n_events_geophysical"].sum()
    )
    log_a = _pick(events, model="log_first_differences")
    log_b = _pick(events, model="log1p_first_differences")
    stacked_a = _pick(events, model="stacked_log_first_differences")
    stacked_b = _pick(events, model="stacked_log1p_first_differences")
    dropped_parts = []
    for group in GROUPS:
        row = _one(log_a, group=group, window="1901-2021")
        if row.n_dropped:
            zero_years = full_data.loc[
                full_data[outcome_column(PRIMARY_OUTCOME, group)] == 0, "year"
            ]
            dropped_parts.append(
                f"{int(row.n_dropped)} of {int(row.n + row.n_dropped)} for "
                f"{GROUP_LABELS[group].lower()} "
                f"events ({row.dropped_differences}; no events in "
                f"{', '.join(str(y) for y in zero_years)})"
            )
    recent_dropped = int(_pick(log_a, window="2000-2021")["n_dropped"].sum())
    dropped_text = (
        "A year with no recorded event has no log count, so the differences that touch it are "
        "dropped: "
        + " and ".join(dropped_parts)
        + (
            ", all over 1901-2021; every year of 2000-2021 has recorded events."
            if recent_dropped == 0
            else "."
        )
        if dropped_parts
        else "No year has a zero count, so no difference is dropped."
    )
    relative_rows = []
    agreements = []
    for key, table_a, table_b in [
        ("climate_related", log_a, log_b),
        ("geophysical", log_a, log_b),
        ("climate_vs_geophysical", stacked_a, stacked_b),
    ]:
        for window in WINDOWS:
            a = _one(table_a, group=key, window=window)
            b = _one(table_b, group=key, window=window)
            agreements.append(
                (a.effect > 0) == (b.effect > 0) and _excludes(a, 0) == _excludes(b, 0)
            )
            relative_rows.append(
                {
                    "Estimate": "Negative control, year to year"
                    if key == "climate_vs_geophysical"
                    else GROUP_LABELS[key],
                    "Window": window,
                    "% per °C, zero years dropped (95% CI)": fmt_percent(a),
                    "p": diagnostics.fmt_p(a.p_value),
                    "Differences used": f"{int(a.n)}",
                    "Check: log(count + 1) (95% CI)": fmt_percent(b),
                }
            )
    relative_table = pd.DataFrame(relative_rows)
    agreement_text = (
        "The log(count + 1) check agrees with the main version in direction and in whether "
        "the interval excludes 0 in every case."
        if all(agreements)
        else "The log(count + 1) check does not agree with the main version in every case, "
        "so the treatment of zero years matters; see the table."
    )
    climate_log_recent = _one(log_a, group="climate_related", window="2000-2021")
    geo_log_recent = _one(log_a, group="geophysical", window="2000-2021")
    climate_log_full = _one(log_a, group="climate_related", window="1901-2021")
    stacked_log_recent = _one(stacked_a, window="2000-2021")
    rows_geo_log = _one(
        _pick(rows_outcome, model="log_first_differences"), group="geophysical", window="2000-2021"
    )
    change_sd = recent_data[PREDICTOR].diff().std()
    typical = 100 * ((1 + climate_log_recent.effect / 100) ** change_sd - 1)
    typical_text = (
        "Year-to-year changes in the anomaly are small, with a standard deviation of "
        f"{change_sd:.2f} °C over 2000-2021, so the climate-related estimate for that window "
        f"amounts to about {typical:+.0f}% for a typical year-to-year change."
    )

    if pattern_holds:
        relative_text = [
            "On this scale the full-record association disappears: over 1901-2021 neither "
            "group's interval excludes 0. The early decades, with a handful of events a year, "
            "give very noisy log changes, and the residuals stay autocorrelated (Ljung-Box p "
            f"{diagnostics.fmt_p(climate_log_full.ljung_box_p_lag10)} at lag 10 for "
            "climate-related events). The events-per-°C association over 1901-2021 therefore "
            "rests on the large absolute changes of recent decades rather than on a relative "
            "response that holds across the record.",
            "",
            f"Over 2000-2021 climate-related events change by {fmt_percent(climate_log_recent)} "
            f"per °C and geophysical events by {fmt_percent(geo_log_recent)}, and the "
            "year-to-year negative-control test finds the climate-related response larger, by "
            f"{fmt_percent(stacked_log_recent)}. Unlike the stacked count model under its "
            "selected trend, this test separates the groups, and three cautions apply. Part of "
            "the difference comes from a geophysical estimate below 0, which cannot be a real "
            "effect of temperature; with country-event rows that estimate is "
            f"{fmt_percent(rows_geo_log)}, an interval entirely below 0. The window is 22 "
            "years. And an association between year-to-year changes says nothing about "
            "whether warming drives the long-run rise in recorded events.",
        ]
        rows_text = (
            "The pattern is close to that for distinct events, with three differences worth "
            "noting, and a fourth on the relative scale. For geophysical rows over 2000-2021 "
            "the negative binomial does not "
            "converge under any trend, again because the counts are no more dispersed than a "
            "Poisson count, and the first-difference estimate is negative with an interval "
            "below 0: a negative-control failure in the opposite direction, and a reminder of "
            "how little 22 years can settle. And the ARIMA-error estimates for climate-related "
            "rows have intervals that include 0 in both windows. On the relative scale the "
            "geophysical decline over 2000-2021 has an interval below 0, as noted above."
        )
        rq1 = [
            "Read across the table, the answer to RQ1 at the global level depends on the window. "
            f"Over 1901-2021 year and anomaly are correlated at {r_full:.3f}, so a straight "
            f"line in time already accounts for {100 * r_full**2:.0f}% of the anomaly's "
            "variance, and a trend flexible enough to follow the history of recording leaves "
            "the anomaly very little of its own to explain. The two rigid trends, which AIC "
            "rejects, put the climate-related rate ratio below 1, an implausible fall in events "
            "with warming that comes from the trend's misfit. Every spline trend gives an "
            "interval that includes 1. Over the full record, then, these data do not separate "
            "an effect of temperature on recorded climate-related events from the growth of "
            "recording: the honest result is no detectable effect, not evidence of no effect.",
            "",
            "Over 2000-2021 the climate-related rate ratio is above 1 under every trend, with "
            "every interval excluding 1, so climate-related events were recorded more often in "
            "years when the anomaly was above its trend. Three things limit this. The window is "
            f"22 years and year and anomaly are still correlated at {r_recent:.3f}. The size "
            f"of the ratio depends on the trend: from {recent_range[0]:.2f} to "
            f"{recent_range[1]:.2f} across the six trends, and {climate_main_recent.effect:.2f} "
            "under the selected one. "
            "And, as the negative control below shows, the stacked test does not find the "
            "climate-related association larger than the geophysical one under the selected "
            "trend.",
        ]
        rq2 = [
            "Under the selected trends the geophysical rate ratio is close to 1 in both "
            f"windows, {ci(geo_main_full)} "
            "over 1901-2021 and "
            f"{ci(geo_main_recent)} "
            "over 2000-2021, which is what a method that separates temperature from recording "
            "should give. It does not hold under every trend: the sensitivity table shows "
            "trends under which temperature appears to change the number of earthquakes and "
            "eruptions recorded, which cannot be a real effect and shows how far an apparent "
            "anomaly effect can come from the choice of trend alone.",
            "",
            "The stacked test asks directly whether temperature relates to climate-related "
            "counts more than to geophysical ones. Under the selected trend the ratio of rate "
            f"ratios is {ci(stacked_full)} "
            "over 1901-2021 and "
            f"{ci(stacked_recent)} "
            "over 2000-2021. Neither interval excludes 1. Over 2000-2021 the ratio exceeds 1 "
            "with an interval above 1 only under the three most flexible splines, which the "
            "trend-only AIC does not favour. At the global level, then, the negative control "
            "does not confirm a climate-specific association with temperature.",
        ]
        change_text = (
            "Both models of year-to-year change find that climate-related counts rise in years "
            "when the anomaly rises, in both windows: first differences give "
            f"{ci(fd_climate_full, 1)} "
            "events per °C over 1901-2021 and "
            f"{ci(fd_climate_recent, 1)} "
            "over 2000-2021, and the ARIMA-error models "
            f"{ci(arima_climate_full, 1)} "
            "and "
            f"{ci(arima_climate_recent, 1)}. "
            "Geophysical counts show no such association. Differencing removes the shared "
            "trend, so this is evidence about year-to-year variation: warmer years than the one "
            "before have more recorded climate-related events. It is not evidence that the "
            "long-run rise in recorded events is caused by warming, and it cannot say whether "
            "temperature itself or conditions that come with warm years, such as El Niño, are "
            "responsible."
        )
    else:
        revise = (
            "The estimates no longer show the pattern this interpretation was written for, so "
            "it has been left out and needs revising. The checks that failed: "
            + "; ".join(k for k, v in pattern.items() if not v)
            + "."
        )
        rq1, rq2, change_text, rows_text = [revise], [revise], revise, revise
        relative_text = [revise]

    lines = [
        "# Corrected global models",
        "",
        "This report is generated by `scripts/07_global_models.py` from "
        "`data/processed/global_analysis.csv`. Change the code rather than editing this file, "
        "which is overwritten on every run. All estimates are in "
        "`data/processed/global_model_estimates.csv`.",
        "",
        "Step 06 showed that the 2025 regression of disaster counts on temperature cannot be "
        "trusted: both series trend, its errors are autocorrelated, and it fits a straight "
        "line to a count. This step fits models that address each of those problems and uses "
        "them to answer RQ1 (is warming associated with recorded climate-related disasters "
        "once the growth of reporting is allowed for?) and RQ2 (does the same method find no "
        "association for geophysical disasters, which temperature cannot cause?). Every model "
        "is fitted to climate-related and geophysical events separately and over two windows, "
        "1901-2021 and 2000-2021. The outcome is the number of distinct events per year; "
        "country-event rows are a sensitivity check at the end.",
        "",
        "## The main model",
        "",
        "The main model is a negative binomial (NB2) regression of yearly distinct events on a "
        "year trend and the NOAA anomaly. Its result is an incidence rate ratio (IRR) per 1 °C "
        "with a 95% interval from Newey-West standard errors, which allow for autocorrelated "
        "errors. The trend is chosen separately for each group and window by AIC among "
        "trend-only models: linear, quadratic, and natural cubic splines with 3 to 6 degrees "
        "of freedom. The anomaly never enters those fits, so the choice of trend cannot favour "
        "any particular anomaly effect; the anomaly is then added to the chosen trend.",
        "",
        "This rule was adopted after exploratory fits, not before. The trend specified in "
        "advance was a straight line on the log scale. Exploratory fits showed that it cannot "
        "follow the rise and later plateau of recorded events, that AIC rejects it heavily, "
        "and that the anomaly's estimated effect moved with the trend. A rule that picks the "
        "trend without looking at the anomaly is the way to correct that without choosing a "
        "trend for the answer it gives. The pre-specified model is still reported below, as "
        "specified, together with the checks it fails, and the conclusions are drawn from the "
        "final estimates, which differ in detail from the exploratory ones.",
        "",
        "## Why the trend matters",
        "",
        "In a model with a trend and the anomaly, the anomaly's effect is identified only from "
        "the anomaly's deviations from the trend. The correlation between year and anomaly "
        "shows how little of those deviations there is.",
        "",
        report.markdown_table(
            pd.DataFrame(
                {
                    "Window": parts["correlation"]["window"],
                    "Years": parts["correlation"]["n"].astype(str),
                    "Correlation of year and anomaly": parts["correlation"]["correlation"].map(
                        lambda v: f"{v:.3f}"
                    ),
                }
            ),
            right=["Years", "Correlation of year and anomaly"],
        ),
        "",
        "## The pre-specified linear trend",
        "",
        "With the linear trend specified in advance, the climate-related rate ratio over "
        f"1901-2021 is {ci(climate_pre_full)}, "
        "which would mean that each degree of warming cuts recorded events by "
        f"{100 * (1 - climate_pre_full.effect):.0f}%. The model fails its checks. Its AIC is "
        f"{climate_pre_full.aic - climate_main_full.aic:.1f} higher than with the selected "
        f"trend for climate-related events and {geo_pre_full.aic - geo_main_full.aic:.1f} "
        "higher for geophysical events, and its Pearson residuals are autocorrelated (lag-1 "
        f"autocorrelation {climate_pre_full.acf_lag1:.2f} and {geo_pre_full.acf_lag1:.2f}, "
        f"{linear_ljung_text}). "
        f"{recent_linear_text}",
        "",
        report.markdown_table(linear_table),
        "",
        "## Main results",
        "",
        "With the trend chosen by the anomaly-blind rule:",
        "",
        report.markdown_table(
            main_table, right=["p", "α", "Pearson ACF lag 1", "Ljung-Box p, lag 10"]
        ),
        "",
        f"{residual_sentences} Where residuals stay autocorrelated, the Newey-West "
        "intervals allow for it in the standard errors, but the model does not describe it, "
        "which the ARIMA-error models below do. Where α is close to 0 the "
        "negative binomial has reduced to a Poisson model, because those counts vary no more "
        f"than a Poisson count would. {boundary_text}",
        "",
        "## Sensitivity to the trend",
        "",
        "Every candidate trend, with the anomaly added. The trend-only AIC is the one the "
        "selection rule uses; an asterisk marks a fit whose optimiser did not converge"
        f"{sensitivity_intro_failed}.",
        "",
        report.markdown_table(sensitivity_table, right=["AIC, trend only", "p"]),
        "",
        *[f"- {line}" for line in lines_sensitivity],
        "",
        *rq1,
        "",
        "## Negative control",
        "",
        "Temperature cannot change how many earthquakes and eruptions happen, so an apparent "
        "effect of the anomaly on geophysical counts is evidence about the method: it shows "
        "that a specification is picking up reporting growth or trend misfit rather than "
        "temperature.",
        "",
        *rq2,
        "",
        "The stacked model fits both groups together with group, trend, group × trend, "
        "anomaly and group × anomaly terms. The ratio of IRRs is the exponentiated group × "
        "anomaly coefficient: the climate-related rate ratio divided by the geophysical one. "
        "Its trend is chosen by the same anomaly-blind rule, applied to trend-only stacked "
        "fits. Its standard errors are Driscoll-Kraay, which allow for the two groups being "
        "correlated within a year, and it shares one dispersion parameter between the groups, "
        "which is a simplification.",
        "",
        report.markdown_table(stacked_table, right=["AIC, trend only", "p"]),
        "",
        "## Splines beyond 6 df",
        "",
        "Added after the anomaly-blind rule picked its largest candidate, a spline with 6 df, "
        "for both groups over 1901-2021. These splines with 7 to 10 df are a sensitivity "
        "check only: they are not candidates for the rule and do not change the main "
        "specification. The 6 df rows repeat the largest candidate for comparison; an "
        "asterisk marks a fit whose optimiser did not converge.",
        "",
        report.markdown_table(extended_table, right=["AIC, trend only", "p"]),
        "",
        " ".join(beyond_sentences) + f" {stable_text}",
        "",
        aic_text,
        "",
        "## Models of year-to-year change",
        "",
        "First differences regress the change in count on the change in anomaly, with a "
        "constant for the average yearly drift in recording and Newey-West standard errors. "
        "The ARIMA-error models regress the count on the anomaly with errors that follow an "
        f"ARIMA(p, {ARIMA_D}, q) process and a drift, choosing p and q from 0 to "
        f"{ARIMA_MAX_ORDER} by AIC. Both treat the count as continuous.",
        "",
        report.markdown_table(change_table, right=["p", "Ljung-Box p, lag 10"]),
        "",
        change_text,
        "",
        "Two caveats apply to the ARIMA models. The errors are differenced once (d = 1) "
        "because step 06 found a unit root in every series in levels over 1901-2021, but "
        "stationarity was not tested over 2000-2021, where 22 values give the tests little "
        "power, and for climate-related events the test of first differences was "
        f"inconclusive. {fd_residual_text}",
        "",
        "## Year-to-year change on a relative scale",
        "",
        "Events per °C cannot be compared between the groups, because over 2000-2021 "
        f"climate-related events outnumber geophysical ones about {size_ratio:.0f} to 1. The "
        "models below regress the yearly change in log count on the change in anomaly, with "
        "Newey-West errors, and report the slope as percent change per °C. A constant absorbs "
        f"the average yearly growth in recording. {dropped_text} As a check, the same models "
        "with log(count + 1), which keep every year, are shown alongside. The stacked version "
        "regresses both groups' log changes on group, change in anomaly and their interaction, "
        "with Driscoll-Kraay errors; the interaction, as a percent, is how much larger the "
        "climate-related response per °C is than the geophysical one, and is the "
        "negative-control test for year-to-year variation. The events-per-°C estimates above "
        "are unchanged.",
        "",
        report.markdown_table(relative_table, right=["p", "Differences used"]),
        "",
        f"{agreement_text} {typical_text}",
        "",
        *relative_text,
        "",
        "## Out-of-sample check",
        "",
        "Four models are fitted on 1901-2000 and used to predict 2001-2021 from the observed "
        "anomaly, so this tests the models rather than forecasting: the 2025 linear "
        "regression of count on anomaly, a negative binomial with a linear trend only, the "
        "same with the anomaly added, and a naive model that repeats the 2000 value. Nothing "
        "from 2001-2021 enters any fit.",
        "",
        report.markdown_table(error_table, right=["MAE", "RMSE"]),
        "",
        f"For climate-related events the {MODEL_LABELS[best_climate].lower()} has the smallest "
        "error. "
        + ("That is not support for the 2025 inference. " if best_climate == "linear_2025" else "")
        + "The exercise tests "
        "extrapolation, and recorded climate-related events stopped rising around 2000: "
        f"observed counts in 2001-2021 range from {observed_recent.min():.0f} to "
        f"{observed_recent.max():.0f}, while the trend learned on 1901-2000 predicts "
        f"{trend_only_2021.predicted:.0f} for 2021. No trend learned on 1901-2000 anticipates "
        "that plateau in recording. "
        + (
            "The 2025 model's straight line in the anomaly happens to stay near the plateau "
            "because the anomaly rose only modestly after 2000; it is good at this "
            "extrapolation for that reason, not because temperature drives the counts. "
            if best_climate == "linear_2025"
            else ""
        )
        + "Figure 5.2 shows the predictions.",
        "",
        "## Figures",
        "",
        "![Figure 5.1](figures/fig5_1_anomaly_effects.png)",
        "",
        "*Figure 5.1.* Estimated effect of the NOAA anomaly with 95% intervals, by model, "
        "group and window. (a) Rate ratios per °C from the negative binomial with the "
        "pre-specified linear trend and with the selected trend, and the negative-control "
        "ratio of rate ratios, on a log scale. (b) Percent change in events per °C from "
        "first differences of log counts, with years without recorded events dropped, and "
        "the year-to-year negative-control test (how much larger the climate-related "
        "response is than the geophysical one), also on a log scale. The events-per-°C "
        "estimates of the first-difference and ARIMA-error models are in the table above.",
        "",
        "![Figure 5.2](figures/fig5_2_out_of_sample.png)",
        "",
        "*Figure 5.2.* Observed distinct events for 2001-2021 against the predictions of four "
        "models fitted on 1901-2000, for (a) climate-related and (b) geophysical events.",
        "",
        "## Sensitivity: country-event rows",
        "",
        "The same models with country-event rows as the outcome. An asterisk marks a fit whose "
        "optimiser did not converge.",
        "",
        report.markdown_table(rows_table, right=["p"]),
        "",
        rows_text,
        "",
        "## Convergence",
        "",
        convergence_text,
        "",
    ]
    return "\n".join(lines)
