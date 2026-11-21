"""Corrected global models of yearly disaster counts against the NOAA anomaly (RQ1, RQ2).

Step 06 found that the 2025 regression of counts on temperature fails because both
series trend, its errors are autocorrelated, and a straight line is fitted to a count.
The global_* modules fit the models that answer those problems, for climate-related and
geophysical events separately and for 1901-2021 and 2000-2021 side by side:

- a negative binomial (NB2) with a year trend plus the anomaly, the main model;
- first differences, OLS of the change in count on the change in anomaly;
- regression with ARIMA errors;
- a stacked negative binomial in which geophysical events are the negative control.

Every model function returns tidy rows, so the estimates table, the report and the
tests all read the same numbers. Distinct events (n_events_*) are the primary outcome;
country-event rows (n_rows_*) are a sensitivity check.

This module builds the estimates table from all of them. It also re-exports every name
the other global_* modules define, so code written against the single module it used to
be keeps working.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from climate_disasters.global_count_models import (
    ACF_LAGS,
    ALPHA,
    LJUNG_BOX_LAGS,
    _effect,
    _quiet_fit,
    _stacked_row,
    extended_spline_models,
    fit_nb,
    fit_stacked,
    nb_models,
    negative_control,
    pearson_residuals,
    residual_checks,
    select_trend,
    stack_groups,
    stacked_design,
)
from climate_disasters.global_models_report import (
    MODEL_LABELS,
    TREND_LABELS,
    _excludes,
    _one,
    _pick,
    ci,
    expected_pattern,
    fmt_interval,
    fmt_percent,
    render,
)
from climate_disasters.global_out_of_sample import (
    OUT_OF_SAMPLE_MODELS,
    TRAIN_LAST_YEAR,
    out_of_sample_errors,
    out_of_sample_predictions,
    split_train_test,
)
from climate_disasters.global_time_series import (
    ARIMA_D,
    ARIMA_MAX_ORDER,
    ARIMA_ORDERS,
    LOG_METHODS,
    _dropped_text,
    arima_errors,
    first_differences,
    fit_arima_errors,
    log_changes,
    log_first_differences,
    select_arima_order,
    stacked_log_first_differences,
)
from climate_disasters.global_trends import (
    EXTENDED_SPLINES,
    EXTENDED_WINDOW,
    GROUP_LABELS,
    GROUPS,
    OUTCOME_SETS,
    PREDICTOR,
    PRESPECIFIED_TREND,
    PRIMARY_OUTCOME,
    TREND_CANDIDATES,
    TREND_REFERENCE_YEAR,
    WINDOWS,
    design,
    outcome_column,
    trend_basis,
    window_data,
)

__all__ = [
    "ACF_LAGS",
    "ALPHA",
    "ARIMA_D",
    "ARIMA_MAX_ORDER",
    "ARIMA_ORDERS",
    "ESTIMATE_COLUMNS",
    "EXTENDED_SPLINES",
    "EXTENDED_WINDOW",
    "GROUPS",
    "GROUP_LABELS",
    "LJUNG_BOX_LAGS",
    "LOG_METHODS",
    "MODEL_LABELS",
    "OUTCOME_SETS",
    "OUT_OF_SAMPLE_MODELS",
    "PREDICTOR",
    "PRESPECIFIED_TREND",
    "PRIMARY_OUTCOME",
    "TRAIN_LAST_YEAR",
    "TREND_CANDIDATES",
    "TREND_LABELS",
    "TREND_REFERENCE_YEAR",
    "WINDOWS",
    "_dropped_text",
    "_effect",
    "_excludes",
    "_one",
    "_pick",
    "_quiet_fit",
    "_stacked_row",
    "arima_errors",
    "ci",
    "design",
    "estimates",
    "expected_pattern",
    "extended_spline_models",
    "first_differences",
    "fit_arima_errors",
    "fit_nb",
    "fit_stacked",
    "fmt_interval",
    "fmt_percent",
    "log_changes",
    "log_first_differences",
    "nb_models",
    "negative_control",
    "out_of_sample_errors",
    "out_of_sample_predictions",
    "outcome_column",
    "pearson_residuals",
    "render",
    "residual_checks",
    "select_arima_order",
    "select_trend",
    "split_train_test",
    "stack_groups",
    "stacked_design",
    "stacked_log_first_differences",
    "trend_basis",
    "window_data",
    "year_anomaly_correlation",
]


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
