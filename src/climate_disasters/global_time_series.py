"""Time-series models of the step 07 global counts.

First differences of counts and of log counts, the year-to-year stacked negative
control, and regression with ARIMA errors. Each removes the shared trend by differencing
rather than by modelling it.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf

from climate_disasters import diagnostics
from climate_disasters.global_count_models import (
    LJUNG_BOX_LAGS,
    _effect,
    _quiet_fit,
    residual_checks,
)
from climate_disasters.global_trends import (
    GROUP_LABELS,
    GROUPS,
    PREDICTOR,
    WINDOWS,
    outcome_column,
    window_data,
)

# Step 06 found a unit root in every series in levels, so the ARIMA errors are
# differenced once. The same d is used for 2000-2021, where stationarity was not tested.
ARIMA_D = 1


ARIMA_MAX_ORDER = 2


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
    differences that touch it are dropped and listed in the column dropped. Nothing is
    imputed. With "log1p" the log of count + 1 is used instead, which keeps every year
    but makes the slope only approximately a per cent change where counts are small.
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

    On the log scale the slope is a relative change, reported as per cent change per °C,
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
    100 (exp(coefficient) - 1), is the percentage by which the climate-related response per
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
