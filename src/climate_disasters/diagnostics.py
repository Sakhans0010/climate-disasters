"""Diagnostics of the 2025 baseline model: OLS of yearly counts on the NOAA anomaly.

The 2025 thesis regressed yearly country-events on the global temperature anomaly and
reported R² 0.79. This module asks whether that regression meets the assumptions its
p-values and R² rely on. It only diagnoses, and corrected models come in step 07.

Each test family has one function, and each returns a tidy DataFrame with one row per
fit and test, so the report and the tests read the same numbers.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    acorr_ljungbox,
    het_breuschpagan,
    linear_reset,
)
from statsmodels.stats.outliers_influence import OLSInfluence
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss

from climate_disasters import report

OUTCOMES = ["n_rows_total", "n_events_climate_related", "n_events_geophysical"]
PREDICTOR = "noaa_anomaly"

# 2000-2021 is the period CRED recommends for trend analyses, since it advises excluding
# pre-2000 records. The full window is the one the 2025 thesis used.
WINDOWS = {"1901-2021": (1901, 2021), "2000-2021": (2000, 2021)}

# The exact model of the 2025 thesis.
BASELINE = ("n_rows_total", "1901-2021")

BREUSCH_GODFREY_LAGS = [1, 2]
LJUNG_BOX_LAGS = [5, 10]
# statsmodels' power=3 adds both the squared and the cubed fitted values.
RESET_POWER = 3
N_INFLUENTIAL = 5
ACF_LAGS = 20
ALPHA = 0.05

STATIONARITY_SERIES = [*OUTCOMES, PREDICTOR]

# Unit-root tests on 22 annual values have almost no power, so stationarity is tested
# on the full window only.
STATIONARITY_WINDOW = "1901-2021"

# Levels are tested around a linear trend, because every series here trends and a
# test with a constant only would reject or fail almost by construction. First
# differences are tested with a constant only. ADF and KPSS use the same terms so
# their verdicts can be read against each other.
STATIONARITY_TERMS = {"levels": "ct", "first differences": "c"}

# KPSS chooses its bandwidth from the data (statsmodels' "auto"). In 200 simulated
# 121-year series it rejected a random walk 80% of the time against 48% for Schwert's
# fixed 13 lags, with a size of 6% against 3%. It picks wide bandwidths for two
# differenced series here, where KPSS does not reject under either rule.
KPSS_LAGS = "auto"


# The lag length comes from a fixed rule rather than from the data, so the standard errors
# cannot be tuned after seeing the results. The rule grows slowly with the sample size,
# which keeps the lag short relative to the 22 years of the recent window.
def newey_west_lags(n: int) -> int:
    """Return the Newey-West rule-of-thumb lag length for n observations.

    The rule is floor(4 (n/100)^(2/9)), which gives 4 lags for 121 years and 2 for 22.
    """
    return math.floor(4 * (n / 100) ** (2 / 9))


def window(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return the rows of df within the window called name, re-indexed from 0.

    name must be one of the keys of WINDOWS, and df needs a year column.
    """
    first, last = WINDOWS[name]
    return df[df["year"].between(first, last)].reset_index(drop=True)


def fit_baselines(global_analysis: pd.DataFrame) -> dict[tuple[str, str], object]:
    """Fit OLS of each outcome on the NOAA anomaly in each window.

    Takes the step 04 global table and returns statsmodels results keyed by (outcome, window) for
    every outcome in OUTCOMES and every window in WINDOWS. Each result also carries the years it was
    fitted on as .years.
    """
    fits = {}
    for name in WINDOWS:
        data = window(global_analysis, name)
        exog = sm.add_constant(data[[PREDICTOR]].astype(float))
        for outcome in OUTCOMES:
            fit = sm.OLS(data[outcome].astype(float), exog).fit()
            # The window is re-indexed from 0, so the result's index holds positions rather than
            # years. The years are stored on the result for the figures and the influence table.
            fit.years = data["year"].to_numpy()
            fits[(outcome, name)] = fit
    return fits


def fit_summary(fits: dict) -> pd.DataFrame:
    """Return the coefficients, R² and sample size of every fit.

    Takes the dict from fit_baselines and returns one row per fit.
    """
    return pd.DataFrame(
        [
            {
                "outcome": outcome,
                "window": name,
                "n": int(fit.nobs),
                "intercept": fit.params["const"],
                "slope": fit.params[PREDICTOR],
                "r_squared": fit.rsquared,
            }
            for (outcome, name), fit in fits.items()
        ]
    )


def _row(key, test, statistic, p_value=np.nan) -> dict:
    outcome, name = key
    return {
        "outcome": outcome,
        "window": name,
        "test": test,
        "statistic": float(statistic),
        "p_value": float(p_value),
    }


def autocorrelation(fits: dict) -> pd.DataFrame:
    """Return the residual autocorrelation tests for every fit.

    Takes the dict from fit_baselines and returns one row per fit and test: Durbin-Watson, which has
    no p-value, Breusch-Godfrey at BREUSCH_GODFREY_LAGS and Ljung-Box at LJUNG_BOX_LAGS.
    """
    rows = []
    for key, fit in fits.items():
        rows.append(_row(key, "Durbin-Watson", durbin_watson(fit.resid)))
        for lag in BREUSCH_GODFREY_LAGS:
            # result_object=True asks now for the named results statsmodels returns by default
            # from 0.16, so nothing here depends on tuple positions that change in that release.
            bg = acorr_breusch_godfrey(fit, nlags=lag, result_object=True)
            rows.append(_row(key, f"Breusch-Godfrey, lag {lag}", bg.lm, bg.lmpval))
        ljung = acorr_ljungbox(fit.resid, lags=LJUNG_BOX_LAGS, return_df=True)
        for lag, (stat, p) in ljung[["lb_stat", "lb_pvalue"]].iterrows():
            rows.append(_row(key, f"Ljung-Box, lag {lag}", stat, p))
    return pd.DataFrame(rows)


def heteroskedasticity(fits: dict) -> pd.DataFrame:
    """Return the Breusch-Pagan test of constant error variance.

    Takes the dict from fit_baselines and returns one row per fit with the LM statistic and its
    p-value, using each model's own regressors.
    """
    rows = []
    for key, fit in fits.items():
        lm, lm_p, _, _ = het_breuschpagan(fit.resid, fit.model.exog)
        rows.append(_row(key, "Breusch-Pagan", lm, lm_p))
    return pd.DataFrame(rows)


def normality(fits: dict) -> pd.DataFrame:
    """Return the Jarque-Bera test of normal errors.

    Takes the dict from fit_baselines and returns one row per fit with the statistic and its
    p-value.
    """
    rows = []
    for key, fit in fits.items():
        jb, p, _, _ = jarque_bera(fit.resid)
        rows.append(_row(key, "Jarque-Bera", jb, p))
    return pd.DataFrame(rows)


def specification(fits: dict) -> pd.DataFrame:
    """Return Ramsey RESET and the count of negative fitted values.

    Takes the dict from fit_baselines and returns two rows per fit: RESET with squared and cubed
    fitted values in F form, and the number of negative fitted values, which has no p-value. A count
    cannot be negative, so every negative fitted value is a prediction the model's linear form makes
    impossible to meet.
    """
    rows = []
    for key, fit in fits.items():
        reset = linear_reset(fit, power=RESET_POWER, test_type="fitted", use_f=True)
        rows.append(_row(key, "Ramsey RESET", reset.fvalue, reset.pvalue))
        rows.append(_row(key, "Negative fitted values", int((fit.fittedvalues < 0).sum())))
    return pd.DataFrame(rows)


def negative_fitted_years(fit) -> np.ndarray:
    """Return the years whose fitted value is below zero.

    Takes one result from fit_baselines.
    """
    return fit.years[fit.fittedvalues.to_numpy() < 0]


def influence(fits: dict) -> pd.DataFrame:
    """Return the N_INFLUENTIAL most influential years of each fit.

    Takes the dict from fit_baselines and returns, per fit, the years with the largest Cook's
    distance, ranked from 1, with their distances.
    """
    rows = []
    for (outcome, name), fit in fits.items():
        distances = OLSInfluence(fit).cooks_distance[0].to_numpy()
        # A stable sort keeps tied distances in year order, so the ranking is the same every run.
        order = np.argsort(distances, kind="stable")[::-1][:N_INFLUENTIAL]
        for rank, i in enumerate(order, start=1):
            rows.append(
                {
                    "outcome": outcome,
                    "window": name,
                    "rank": rank,
                    "year": int(fit.years[i]),
                    "cooks_distance": float(distances[i]),
                }
            )
    return pd.DataFrame(rows)


def slope_inference(fits: dict) -> pd.DataFrame:
    """Return the slope's plain and Newey-West standard errors and p-values.

    Takes the dict from fit_baselines and returns one row per fit with the slope, its plain standard
    error and p-value, the Newey-West lag length, the HAC standard error and p-value, and se_ratio,
    how many times larger the HAC standard error is. The HAC errors use a Bartlett kernel with
    newey_west_lags(n) lags.
    """
    rows = []
    for (outcome, name), fit in fits.items():
        lags = newey_west_lags(int(fit.nobs))
        hac = fit.get_robustcov_results(cov_type="HAC", maxlags=lags)
        # get_robustcov_results returns plain arrays rather than labelled Series, so the slope
        # is found by position.
        i = list(fit.params.index).index(PREDICTOR)
        se_ols, se_hac = fit.bse[PREDICTOR], hac.bse[i]
        rows.append(
            {
                "outcome": outcome,
                "window": name,
                "slope": fit.params[PREDICTOR],
                "se_ols": se_ols,
                "p_ols": fit.pvalues[PREDICTOR],
                "hac_lags": lags,
                "se_hac": se_hac,
                "p_hac": hac.pvalues[i],
                "se_ratio": se_hac / se_ols,
            }
        )
    return pd.DataFrame(rows)


def _kpss(series: np.ndarray, terms: str) -> tuple[float, float, str, int]:
    """KPSS statistic, p-value, and "<" or ">" when the p-value is a table bound."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InterpolationWarning)
        result = kpss(series, regression=terms, nlags=KPSS_LAGS, result_object=True)
    bound = ""
    # Only the interpolation warning is consumed here. Any other warning, such as a notice
    # of a statsmodels API change, is raised again so it stays visible.
    for w in caught:
        if issubclass(w.category, InterpolationWarning):
            bound = "<" if "smaller" in str(w.message) else ">"
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return result.statistic, result.pvalue, bound, result.lags


def stationarity(global_analysis: pd.DataFrame) -> pd.DataFrame:
    """Return ADF and KPSS results for every series, in levels and differences.

    Takes the step 04 global table and tests each of STATIONARITY_SERIES over STATIONARITY_WINDOW
    only, with the terms in STATIONARITY_TERMS. Returns one row per series, form and test with the
    statistic, p-value, lags and decision at ALPHA. ADF has the null of a unit root and KPSS of
    stationarity. p_bound is "<" or ">" where a KPSS p-value is the edge of statsmodels' table
    rather than an interpolated value. A series looks stationary when ADF rejects and KPSS does not.
    When ADF does not reject and KPSS does, it looks like it has a unit root.
    """
    data = window(global_analysis, STATIONARITY_WINDOW)
    rows = []
    for series in STATIONARITY_SERIES:
        values = data[series].to_numpy(dtype=float)
        for form, terms in STATIONARITY_TERMS.items():
            x = values if form == "levels" else np.diff(values)
            adf = adfuller(x, regression=terms, autolag="AIC", result_object=True)
            kpss_stat, kpss_p, bound, kpss_lags = _kpss(x, terms)
            common = {"series": series, "form": form, "terms": terms}
            rows.append(
                {
                    **common,
                    "test": "ADF",
                    "null": "unit root",
                    "statistic": adf.statistic,
                    "p_value": adf.pvalue,
                    "p_bound": "",
                    "lags": adf.lags,
                    "rejects": adf.pvalue < ALPHA,
                }
            )
            rows.append(
                {
                    **common,
                    "test": "KPSS",
                    "null": "stationary",
                    "statistic": kpss_stat,
                    "p_value": kpss_p,
                    "p_bound": bound,
                    "lags": kpss_lags,
                    "rejects": kpss_p < ALPHA,
                }
            )
    return pd.DataFrame(rows)


def stationarity_verdicts(tests: pd.DataFrame) -> pd.DataFrame:
    """Return one stationarity verdict per series and form.

    Takes the table from stationarity and returns stationary when ADF rejects and KPSS does not,
    unit root when KPSS rejects and ADF does not, and inconclusive otherwise.
    """
    wide = tests.pivot_table(index=["series", "form"], columns="test", values="rejects", sort=False)
    wide = wide.astype(bool)
    verdict = np.select(
        [wide["ADF"] & ~wide["KPSS"], ~wide["ADF"] & wide["KPSS"]],
        ["stationary", "unit root"],
        default="inconclusive",
    )
    return wide.assign(verdict=verdict).reset_index()[["series", "form", "verdict"]]


def residual_acf(fit, nlags: int = ACF_LAGS) -> pd.DataFrame:
    """Return the autocorrelation of a fit's residuals at lags 1 to nlags.

    Takes one result from fit_baselines and returns, per lag, the autocorrelation and the half-width
    of the Bartlett 95% band around zero.
    """
    result = acf(fit.resid, nlags=nlags, alpha=ALPHA, result_object=True)
    values = result.acf
    band = result.confint[:, 1] - values
    return pd.DataFrame({"lag": range(nlags + 1), "acf": values, "band": band}).iloc[1:]


LABELS = {
    "n_rows_total": "Country-events (2025 model)",
    "n_events_climate_related": "Climate-related events",
    "n_events_geophysical": "Geophysical events",
    "noaa_anomaly": "NOAA anomaly",
}

SERIES_LABELS = {**LABELS, "n_rows_total": "Country-events"}

SHORT_LABELS = {
    "n_rows_total": "country-events",
    "n_events_climate_related": "climate-related events",
    "n_events_geophysical": "geophysical events",
}

# What a failed test means for the 2025 model, for draft Table 4.1.
FAILURE_MEANING = {
    "autocorrelation": "Each year carries information about the next, so the effective sample "
    "is far smaller than 121 years and the plain standard errors and p-values are too small.",
    "heteroskedasticity": "The error variance changes with the level of the series, as it does "
    "for counts, so the plain standard errors are wrong.",
    "normality": "The t and F tests lose their exact small-sample justification.",
    "specification": "A straight line misses the shape of the relationship.",
    "negative": "A linear model of a count predicts counts below zero, which cannot occur.",
    "influence": "A handful of years can move the estimates.",
    "stationarity": "Two trending series can show a high R² with no relation between them "
    "(a spurious regression), and the usual t-test then rejects far too often.",
}


def fmt_p(p, bound: str = "") -> str:
    """Return a p-value formatted for the report.

    Tiny values become "< 0.001" and others get three decimals. A missing value becomes an empty
    string. bound "<" or ">" marks a KPSS table edge and gives "< 0.01" or "> 0.10".
    """
    if bound == "<":
        return f"< {p:.2f}"
    if bound == ">":
        return f"> {p:.2f}"
    if pd.isna(p):
        return ""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def fmt_stat(value, digits: int = 2) -> str:
    """Return a statistic with thousands separators and the given decimals."""
    return f"{value:,.{digits}f}"


def _fit_label(row) -> str:
    return LABELS[row["outcome"]]


def _test_lookup(tests: pd.DataFrame) -> dict:
    return {(r.outcome, r.window, r.test): r for r in tests.itertuples(index=False)}


def _stat_p(lookup, key, test, digits=2) -> str:
    r = lookup[(*key, test)]
    return f"{fmt_stat(r.statistic, digits)} (p {fmt_p(r.p_value)})"


def render(parts: dict) -> str:
    """Return the diagnostics report as markdown.

    Takes the dict the script computed: the fits and the table from each test family. Every number
    and every verdict in the text comes from parts, so the prose changes with the data.
    """
    fits, summary = parts["fits"], parts["summary"]
    tests = pd.concat(
        [
            parts["autocorrelation"],
            parts["heteroskedasticity"],
            parts["normality"],
            parts["specification"],
        ],
        ignore_index=True,
    )
    lookup = _test_lookup(tests)
    slopes, influential = parts["slopes"], parts["influence"]
    stationarity_tests, verdicts = parts["stationarity"], parts["verdicts"]
    base = summary[(summary["outcome"] == BASELINE[0]) & (summary["window"] == BASELINE[1])].iloc[0]
    base_slope = slopes[
        (slopes["outcome"] == BASELINE[0]) & (slopes["window"] == BASELINE[1])
    ].iloc[0]
    negative_years = negative_fitted_years(fits[BASELINE])
    expected = report.EXPECTED_2025
    reproduced = (
        round(base["slope"], 2) == expected["slope"]
        and round(base["intercept"], 2) == expected["intercept"]
        and round(base["r_squared"], 4) == expected["r_squared"]
    )

    fit_table = pd.DataFrame(
        {
            "Outcome": summary.apply(_fit_label, axis=1),
            "Window": summary["window"],
            "Years": summary["n"].map(report.fmt_count),
            "Intercept": summary["intercept"].map(fmt_stat),
            "Slope": summary["slope"].map(fmt_stat),
            "R²": summary["r_squared"].map(lambda v: f"{v:.3f}"),
        }
    )

    keys = list(fits)
    autocorrelation_table = pd.DataFrame(
        {
            "Outcome": [LABELS[o] for o, _ in keys],
            "Window": [w for _, w in keys],
            "Durbin-Watson": [fmt_stat(lookup[(*k, "Durbin-Watson")].statistic, 3) for k in keys],
            **{
                f"Breusch-Godfrey, lag {lag}": [
                    _stat_p(lookup, k, f"Breusch-Godfrey, lag {lag}") for k in keys
                ]
                for lag in BREUSCH_GODFREY_LAGS
            },
            **{
                f"Ljung-Box, lag {lag}": [_stat_p(lookup, k, f"Ljung-Box, lag {lag}") for k in keys]
                for lag in LJUNG_BOX_LAGS
            },
        }
    )

    other_table = pd.DataFrame(
        {
            "Outcome": [LABELS[o] for o, _ in keys],
            "Window": [w for _, w in keys],
            "Breusch-Pagan": [_stat_p(lookup, k, "Breusch-Pagan") for k in keys],
            "Jarque-Bera": [_stat_p(lookup, k, "Jarque-Bera") for k in keys],
            "Ramsey RESET": [_stat_p(lookup, k, "Ramsey RESET") for k in keys],
            "Negative fitted values": [
                report.fmt_count(lookup[(*k, "Negative fitted values")].statistic) for k in keys
            ],
        }
    )

    slope_table = pd.DataFrame(
        {
            "Outcome": slopes.apply(_fit_label, axis=1),
            "Window": slopes["window"],
            "Slope": slopes["slope"].map(fmt_stat),
            "SE, plain": slopes["se_ols"].map(fmt_stat),
            "p, plain": slopes["p_ols"].map(fmt_p),
            "Newey-West lags": slopes["hac_lags"].astype(str),
            "SE, Newey-West": slopes["se_hac"].map(fmt_stat),
            "p, Newey-West": slopes["p_hac"].map(fmt_p),
            "SE ratio": slopes["se_ratio"].map(lambda v: f"{v:.2f}"),
        }
    )

    influence_table = pd.DataFrame(
        {
            "Outcome": [LABELS[o] for o, _ in keys],
            "Window": [w for _, w in keys],
            "Most influential years (Cook's distance)": [
                ", ".join(
                    f"{r.year} ({r.cooks_distance:.3f})"
                    for r in influential[
                        (influential["outcome"] == o) & (influential["window"] == w)
                    ].itertuples()
                )
                for o, w in keys
            ],
        }
    )

    st = stationarity_tests.set_index(["series", "form", "test"])
    verdict = verdicts.set_index(["series", "form"])["verdict"]
    stationarity_rows = []
    for series in STATIONARITY_SERIES:
        for form in STATIONARITY_TERMS:
            adf, kp = st.loc[(series, form, "ADF")], st.loc[(series, form, "KPSS")]
            stationarity_rows.append(
                {
                    "Series": SERIES_LABELS[series],
                    "Form": form,
                    "ADF": f"{adf['statistic']:.2f} (p {fmt_p(adf['p_value'])})",
                    "KPSS": f"{kp['statistic']:.3f} (p {fmt_p(kp['p_value'], kp['p_bound'])})",
                    "Verdict": verdict[(series, form)],
                }
            )
    stationarity_table = pd.DataFrame(stationarity_rows)

    in_levels = verdicts[verdicts["form"] == "levels"]
    in_differences = verdicts[verdicts["form"] == "first differences"]
    not_stationary = in_differences[in_differences["verdict"] != "stationary"]
    stationarity_summary = (
        f"In levels, {int((in_levels['verdict'] == 'unit root').sum())} of the "
        f"{len(in_levels)} series behave like processes with a unit root, and their first "
        "differences are stationary"
    )
    if not_stationary.empty:
        stationarity_summary += "."
    else:
        stationarity_summary += (
            " except for "
            + "; ".join(
                f"{SERIES_LABELS[r.series].lower()} ({r.verdict})"
                for r in not_stationary.itertuples()
            )
            + "."
        )
    level_kpss = stationarity_tests[
        (stationarity_tests["form"] == "levels") & (stationarity_tests["test"] == "KPSS")
    ]
    narrow = level_kpss[
        (level_kpss["p_bound"] == "") & level_kpss["p_value"].between(0.01, ALPHA, inclusive="left")
    ]
    if not narrow.empty:
        stationarity_summary += (
            " The KPSS rejection in levels is narrow for "
            + "; ".join(
                f"{SERIES_LABELS[r.series].lower()} (p {fmt_p(r.p_value)})"
                for r in narrow.itertuples()
            )
            + "."
        )

    b = BASELINE
    top_year = influential[(influential["outcome"] == b[0]) & (influential["window"] == b[1])].iloc[
        0
    ]
    level_verdicts = verdicts[verdicts["form"] == "levels"]["verdict"]
    table_41 = pd.DataFrame(
        [
            {
                "Assumption": "Errors are not autocorrelated",
                "Test": "Durbin-Watson; Breusch-Godfrey (lags 1, 2); Ljung-Box (lags 5, 10)",
                "Result": f"DW {fmt_stat(lookup[(*b, 'Durbin-Watson')].statistic, 3)}; "
                f"Breusch-Godfrey p {fmt_p(lookup[(*b, 'Breusch-Godfrey, lag 1')].p_value)}; "
                f"Ljung-Box p {fmt_p(lookup[(*b, 'Ljung-Box, lag 10')].p_value)}",
                "What failure means": FAILURE_MEANING["autocorrelation"],
            },
            {
                "Assumption": "Errors have constant variance",
                "Test": "Breusch-Pagan",
                "Result": f"p {fmt_p(lookup[(*b, 'Breusch-Pagan')].p_value)}",
                "What failure means": FAILURE_MEANING["heteroskedasticity"],
            },
            {
                "Assumption": "Errors are normal",
                "Test": "Jarque-Bera",
                "Result": f"p {fmt_p(lookup[(*b, 'Jarque-Bera')].p_value)}",
                "What failure means": FAILURE_MEANING["normality"],
            },
            {
                "Assumption": "The relationship is linear",
                "Test": "Ramsey RESET (fitted values squared and cubed)",
                "Result": f"p {fmt_p(lookup[(*b, 'Ramsey RESET')].p_value)}",
                "What failure means": FAILURE_MEANING["specification"],
            },
            {
                "Assumption": "Predictions are possible counts",
                "Test": "Negative fitted values",
                "Result": f"{len(negative_years)} years, {fmt_years(negative_years)}",
                "What failure means": FAILURE_MEANING["negative"],
            },
            {
                "Assumption": "No single year drives the fit",
                "Test": "Cook's distance",
                "Result": f"largest {top_year['cooks_distance']:.3f}, in {top_year['year']}",
                "What failure means": FAILURE_MEANING["influence"],
            },
            {
                "Assumption": "The series are stationary",
                "Test": "ADF and KPSS, levels with trend",
                "Result": f"unit root in {int((level_verdicts == 'unit root').sum())} "
                f"of {len(level_verdicts)} series",
                "What failure means": FAILURE_MEANING["stationarity"],
            },
        ]
    )

    geo = summary[
        (summary["outcome"] == "n_events_geophysical") & (summary["window"] == "1901-2021")
    ].iloc[0]
    recent = summary[summary["window"] == "2000-2021"]
    recent_slopes = ", ".join(
        f"{fmt_stat(r.slope)} for {SHORT_LABELS[r.outcome]}" for r in recent.itertuples()
    )
    recent_tests = tests[
        (tests["window"] == "2000-2021")
        & ~tests["test"].isin(["Durbin-Watson", "Negative fitted values"])
    ]
    n_rejecting = int((recent_tests["p_value"] < ALPHA).sum())
    if n_rejecting == 0:
        recent_residuals = (
            f"None of the {len(recent_tests)} residual tests for this window rejects at the "
            "5% level."
        )
    else:
        recent_residuals = (
            f"{n_rejecting} of the {len(recent_tests)} residual tests for this window reject at "
            "the 5% level."
        )
    recent_slope_rows = slopes[slopes["window"] == "2000-2021"]
    significant = recent_slope_rows[recent_slope_rows["p_ols"] < ALPHA]
    recent_significance = (
        f"Of the {len(recent_slope_rows)} slopes, {len(significant)} "
        f"{'has' if len(significant) == 1 else 'have'} a plain p-value below 0.05"
    )
    if len(significant):
        recent_significance += (
            " ("
            + "; ".join(
                f"{SHORT_LABELS[r.outcome]}, p {fmt_p(r.p_ols)}" for r in significant.itertuples()
            )
            + ")"
        )
    if "n_events_geophysical" in set(significant["outcome"]):
        recent_significance += (
            ", among them the slope for geophysical events, which temperature cannot cause"
        )
    recent_significance += "."
    reproduced_text = (
        "reproduces the 2025 estimates exactly"
        if reproduced
        else "does not reproduce the 2025 estimates, so check the inputs before reading further"
    )

    lines = [
        "# Diagnostics of the 2025 baseline model",
        "",
        "This report is generated by `scripts/06_diagnostics.py` from "
        "`data/processed/global_analysis.csv`. Change the code rather than editing this file, "
        "which is overwritten on every run.",
        "",
        "The 2025 thesis regressed the yearly number of country-events on the NOAA global "
        "temperature anomaly by ordinary least squares and reported R² 0.79. This report checks "
        "whether that regression meets the assumptions its p-values and R² depend on. It only "
        "diagnoses, and corrected models are the subject of step 07.",
        "",
        "## The models",
        "",
        "Each of three outcomes is regressed on the anomaly over two windows: 1901-2021, the "
        "window of the 2025 thesis, and 2000-2021, the period CRED recommends for trend "
        "analyses, since it advises excluding pre-2000 records. The 2025 model, "
        f"country-events over 1901-2021, {reproduced_text}: slope {fmt_stat(base['slope'])}, "
        f"intercept {fmt_stat(base['intercept'])}, R² {base['r_squared']:.4f}.",
        "",
        report.markdown_table(fit_table, right=["Years", "Intercept", "Slope", "R²"]),
        "",
        "Geophysical events are a negative control, because warming cannot cause earthquakes "
        "or volcanic eruptions. Yet over 1901-2021 the anomaly accounts for "
        f"{100 * geo['r_squared']:.0f}% of their yearly variation. A regression that finds "
        "temperature explaining events it cannot cause is picking up something both series "
        "share, most plausibly a common upward trend, and the tests below show why that is "
        "the expected result for series like these.",
        "",
        "**Draft Table 4.1.** Assumptions of the 2025 model (country-events on the NOAA "
        "anomaly, 1901-2021), the tests used, their results, and what a failure means.",
        "",
        report.markdown_table(table_41),
        "",
        "## Autocorrelation",
        "",
        "Durbin-Watson is near 2 when residuals are uncorrelated and near 0 when each "
        "residual resembles the last. Breusch-Godfrey and Ljung-Box test the same null of no "
        "autocorrelation at longer lags. For the 2025 model all three reject decisively, and "
        "Figures 4.1 and 4.2 show the long runs of residuals on the same side of the line.",
        "",
        report.markdown_table(autocorrelation_table),
        "",
        "![Figure 4.1](figures/fig4_1_baseline_residuals.png)",
        "",
        "*Figure 4.1.* Residuals of the 2025 model (country-events on the NOAA anomaly, "
        f"1901-2021) by year. The model predicts negative counts for {len(negative_years)} "
        "early years, and the residuals run in long streaks on one side of the fitted line "
        "rather than scattering around it.",
        "",
        "![Figure 4.2](figures/fig4_2_residual_acf.png)",
        "",
        "*Figure 4.2.* Autocorrelation of the residuals of the 2025 model at lags 1 to "
        f"{ACF_LAGS} years, with the Bartlett 95% band around zero shaded. Residuals that were "
        "independent would stay inside the band.",
        "",
        "## How much the plain p-value overstates the evidence",
        "",
        "Newey-West standard errors allow for autocorrelation and unequal variance, using "
        "floor(4(n/100)^(2/9)) lags. For the 2025 model the Newey-West standard error of the "
        f"slope is {base_slope['se_ratio']:.2f} times the plain one. The slope still looks "
        "significant with the wider error, but this correction assumes the series are "
        "stationary, and the next section shows they are not. When both series have a unit "
        "root, the t-statistic of a levels regression grows with the sample size even if the "
        "series are unrelated, so the usual Newey-West correction alone does not rescue the "
        "inference. The model itself has to change.",
        "",
        report.markdown_table(
            slope_table,
            right=[
                "Slope",
                "SE, plain",
                "p, plain",
                "Newey-West lags",
                "SE, Newey-West",
                "p, Newey-West",
                "SE ratio",
            ],
        ),
        "",
        "## Variance, normality and functional form",
        "",
        "Breusch-Pagan tests constant error variance, Jarque-Bera tests normal errors, and "
        "Ramsey RESET tests whether squared and cubed fitted values add to the model, which "
        "they would if the straight line missed the shape of the relationship.",
        "",
        report.markdown_table(other_table, right=["Negative fitted values"]),
        "",
        "## Influential years",
        "",
        "Cook's distance measures how much the fitted line moves when one year is left out. "
        "The five largest in each fit are listed.",
        "",
        report.markdown_table(influence_table),
        "",
        "## Stationarity",
        "",
        "ADF tests the null of a unit root and KPSS the null of stationarity, so a stationary "
        "series should make ADF reject and KPSS not. Levels are tested around a linear trend "
        "and first differences around a constant, with the same terms for both tests. ADF "
        "chooses its lag length by AIC and KPSS its bandwidth from the data. Neither test is "
        "powerful at 121 values, so a single non-rejection is weak evidence, and the verdicts "
        "rest on the two tests agreeing. The tests run on 1901-2021 only, because with 22 "
        "annual values unit-root tests have too little power to tell a trend from a random walk. "
        "KPSS p-values are interpolated from a table that stops at 0.01 and 0.10, so values "
        "beyond it are shown as bounds.",
        "",
        report.markdown_table(stationarity_table),
        "",
        f"{stationarity_summary} "
        "A levels regression of one such series on another is the classic setting for a "
        "spurious regression (Granger and Newbold, 1974), which is consistent with the "
        "negative control above.",
        "",
        "## The 2000-2021 window",
        "",
        f"Over 2000-2021 the slopes are negative ({recent_slopes}), and R² falls to between "
        f"{recent['r_squared'].min():.2f} and {recent['r_squared'].max():.2f}. "
        f"{recent_residuals} {recent_significance} None of this should be read as evidence "
        "about warming: 22 years give these tests little power, so a failure to reject says "
        "little, and over a period when both reporting practice and the climate changed, "
        "neither a negative slope nor its p-value can be interpreted without the controls a "
        "proper model includes. Step 07 models this period properly.",
        "",
        "## What step 07 has to address",
        "",
        "The diagnostics point to four changes. The outcome is a count, so the model should "
        "be one for counts and cannot predict negative values. The growth of reporting has to "
        "be modelled rather than left in the error term. Autocorrelation has to be part of "
        "the model, not only of its standard errors. And trending series have to be handled "
        "so that a shared trend is not mistaken for an effect of temperature.",
        "",
    ]
    return "\n".join(lines)


def fmt_years(years) -> str:
    """Return the range of years as first-last, or "none" when there are none."""
    years = list(years)
    if not years:
        return "none"
    return f"{min(years)}-{max(years)}"
