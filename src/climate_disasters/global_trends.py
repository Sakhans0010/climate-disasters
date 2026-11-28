"""Shared choices for the step 07 global models, and the year trends they use.

Defines the groups, outcomes, windows and predictor, the candidate year trends with the
pre-specified one, and the design matrix that combines a trend with the NOAA anomaly.
The other global_* modules build on these.
"""

from __future__ import annotations

import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix

from climate_disasters import diagnostics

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


def outcome_column(outcome: str, group: str) -> str:
    """Return the global_analysis column for an outcome set ("events" or "rows") and group."""
    return OUTCOME_SETS[outcome].format(group=group)


def trend_basis(years: pd.Series, trend: str) -> pd.DataFrame:
    """Return the trend columns for one of TREND_CANDIDATES, indexed like years.

    Linear and quadratic trends are in decades from TREND_REFERENCE_YEAR. Splines are
    natural cubic regression splines (patsy's cr) with knots at quantiles of the years
    passed in, centred so they do not duplicate the model's intercept. spline_k has k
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


def window_data(global_analysis: pd.DataFrame, window: str) -> pd.DataFrame:
    """Return the rows of global_analysis in one of WINDOWS, re-indexed from 0."""
    return diagnostics.window(global_analysis, window)


GROUP_LABELS = {
    "climate_related": "Climate-related",
    "geophysical": "Geophysical",
    "climate_vs_geophysical": "Climate vs geophysical",
}
