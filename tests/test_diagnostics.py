"""Tests for step 06.

The unit tests build series whose answer is known, so they check that each test
family detects what it should. The integration tests reproduce the 2025 numbers from
the step 04 output when it is present.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climate_disasters import diagnostics, paths, plotting, report

YEARS = np.arange(1901, 2022)
N = len(YEARS)


def make_global(outcome, anomaly=None) -> pd.DataFrame:
    """A global_analysis-shaped table with the same outcome in all three outcome columns."""
    rng = np.random.default_rng(1)
    anomaly = rng.normal(size=N) if anomaly is None else anomaly
    df = pd.DataFrame({"year": YEARS, "noaa_anomaly": anomaly})
    for column in diagnostics.OUTCOMES:
        df[column] = outcome(df["noaa_anomaly"].to_numpy())
    return df


def white_noise_errors(x):
    return 5 + 2 * x + np.random.default_rng(2).normal(size=len(x))


def ar1_errors(x, phi=0.9):
    shocks = np.random.default_rng(3).normal(size=len(x))
    errors = np.zeros(len(x))
    for t in range(1, len(x)):
        errors[t] = phi * errors[t - 1] + shocks[t]
    return 5 + 2 * x + errors


FULL = ("n_rows_total", "1901-2021")


def p_value(table, test, key=FULL):
    row = table[
        (table["outcome"] == key[0]) & (table["window"] == key[1]) & (table["test"] == test)
    ]
    return row["p_value"].iloc[0]


def statistic(table, test, key=FULL):
    row = table[
        (table["outcome"] == key[0]) & (table["window"] == key[1]) & (table["test"] == test)
    ]
    return row["statistic"].iloc[0]


def test_newey_west_rule_of_thumb():
    assert diagnostics.newey_west_lags(121) == 4
    assert diagnostics.newey_west_lags(22) == 2


def test_six_fits_with_the_right_windows():
    fits = diagnostics.fit_baselines(make_global(white_noise_errors))
    summary = diagnostics.fit_summary(fits)
    assert len(summary) == 6
    assert summary.groupby("window")["n"].first().to_dict() == {"1901-2021": 121, "2000-2021": 22}


def test_white_noise_residuals_pass_autocorrelation_tests():
    table = diagnostics.autocorrelation(diagnostics.fit_baselines(make_global(white_noise_errors)))
    assert 1.6 < statistic(table, "Durbin-Watson") < 2.4
    assert p_value(table, "Breusch-Godfrey, lag 1") > 0.05
    assert p_value(table, "Ljung-Box, lag 10") > 0.05


def test_ar1_residuals_fail_autocorrelation_tests():
    table = diagnostics.autocorrelation(diagnostics.fit_baselines(make_global(ar1_errors)))
    assert statistic(table, "Durbin-Watson") < 1
    assert p_value(table, "Breusch-Godfrey, lag 1") < 0.001
    assert p_value(table, "Ljung-Box, lag 5") < 0.001


def test_breusch_pagan_detects_growing_variance():
    x = np.linspace(0, 3, N)
    noise = np.random.default_rng(4).normal(size=N)
    table = diagnostics.heteroskedasticity(
        diagnostics.fit_baselines(make_global(lambda a: 5 + 2 * a + noise * (0.1 + 3 * a), x))
    )
    assert p_value(table, "Breusch-Pagan") < 0.01
    calm = diagnostics.heteroskedasticity(
        diagnostics.fit_baselines(make_global(white_noise_errors))
    )
    assert p_value(calm, "Breusch-Pagan") > 0.05


def test_jarque_bera_detects_skewed_errors():
    skewed = np.random.default_rng(5).exponential(size=N) ** 2
    table = diagnostics.normality(diagnostics.fit_baselines(make_global(lambda a: 2 * a + skewed)))
    assert p_value(table, "Jarque-Bera") < 0.001


def test_reset_detects_a_quadratic_truth():
    noise = np.random.default_rng(6).normal(scale=0.1, size=N)
    table = diagnostics.specification(
        diagnostics.fit_baselines(make_global(lambda a: a**2 + noise))
    )
    assert p_value(table, "Ramsey RESET") < 0.001
    linear = diagnostics.specification(diagnostics.fit_baselines(make_global(white_noise_errors)))
    assert p_value(linear, "Ramsey RESET") > 0.05


def test_negative_fitted_values_are_counted():
    # An offset keeps x away from exactly zero, where the fitted value is zero up to rounding.
    x = np.linspace(-1, 1, N) + 0.004
    fits = diagnostics.fit_baselines(make_global(lambda a: 10 * a, x))
    table = diagnostics.specification(fits)
    assert statistic(table, "Negative fitted values") == (x < 0).sum()
    assert list(diagnostics.negative_fitted_years(fits[FULL])) == list(YEARS[x < 0])


def test_cooks_distance_ranks_an_outlier_first():
    outcome = white_noise_errors(make_global(white_noise_errors)["noaa_anomaly"].to_numpy())
    outcome[YEARS == 1950] += 100
    table = diagnostics.influence(diagnostics.fit_baselines(make_global(lambda a: outcome)))
    top = table[(table["outcome"] == FULL[0]) & (table["window"] == FULL[1])]
    assert len(top) == diagnostics.N_INFLUENTIAL
    assert top["year"].iloc[0] == 1950
    assert top["cooks_distance"].is_monotonic_decreasing


def test_newey_west_widens_the_error_under_autocorrelation():
    ratios = {"ar1": [], "white": []}
    for seed in range(5):
        trend = np.cumsum(np.random.default_rng(100 + seed).normal(size=N))
        for name, outcome in [("ar1", ar1_errors), ("white", white_noise_errors)]:
            slopes = diagnostics.slope_inference(
                diagnostics.fit_baselines(make_global(outcome, trend))
            )
            ratios[name].append(slopes.set_index(["outcome", "window"]).loc[FULL, "se_ratio"])
    assert all(a > w for a, w in zip(ratios["ar1"], ratios["white"], strict=True))
    assert np.mean(ratios["ar1"]) > 1.5
    assert np.mean(ratios["white"]) < 1.2


def test_newey_west_lags_follow_the_window():
    slopes = diagnostics.slope_inference(diagnostics.fit_baselines(make_global(ar1_errors)))
    lags = slopes.set_index(["outcome", "window"])["hac_lags"]
    assert lags[FULL] == 4
    assert lags[("n_rows_total", "2000-2021")] == 2


def _levels_verdict(series) -> str:
    verdicts = diagnostics.stationarity_verdicts(
        diagnostics.stationarity(make_global(lambda a: a, series))
    )
    return verdicts.set_index(["series", "form"]).loc[("noaa_anomaly", "levels"), "verdict"]


def test_random_walk_fails_and_white_noise_passes_stationarity():
    # Unit-root tests are not exact at 121 values: ADF over-rejects a little and KPSS
    # misses some random walks. So the test checks rates over 40 draws, not one draw.
    draws = 40
    walks = [
        _levels_verdict(np.cumsum(np.random.default_rng(s).normal(size=N))) for s in range(draws)
    ]
    noise = [_levels_verdict(np.random.default_rng(1000 + s).normal(size=N)) for s in range(draws)]
    assert walks.count("unit root") / draws >= 0.6
    assert walks.count("stationary") / draws <= 0.1
    assert noise.count("stationary") / draws >= 0.8
    assert noise.count("unit root") == 0


def test_stationarity_uses_the_agreed_terms_and_window():
    tests = diagnostics.stationarity(make_global(white_noise_errors))
    assert set(tests.loc[tests["form"] == "levels", "terms"]) == {"ct"}
    assert set(tests.loc[tests["form"] == "first differences", "terms"]) == {"c"}
    assert len(tests) == len(diagnostics.STATIONARITY_SERIES) * 2 * 2


def test_kpss_bounds_are_flagged():
    # White noise gives a KPSS statistic below the smallest value in statsmodels' table,
    # which is what produces a ">" bound.
    noise = np.random.default_rng(10).normal(size=N)
    tests = diagnostics.stationarity(make_global(lambda a: noise, noise))
    kpss = tests[(tests["test"] == "KPSS") & (tests["series"] == "noaa_anomaly")]
    assert ">" in set(kpss["p_bound"])
    assert diagnostics.fmt_p(0.1, ">") == "> 0.10"
    assert diagnostics.fmt_p(0.01, "<") == "< 0.01"
    assert diagnostics.fmt_p(0.0004) == "< 0.001"


def test_verdicts_follow_both_tests():
    tests = pd.DataFrame(
        {
            "series": ["s"] * 6,
            "form": ["a", "a", "b", "b", "c", "c"],
            "test": ["ADF", "KPSS"] * 3,
            "rejects": [True, False, False, True, False, False],
        }
    )
    verdicts = diagnostics.stationarity_verdicts(tests).set_index("form")["verdict"]
    assert verdicts.to_dict() == {"a": "stationary", "b": "unit root", "c": "inconclusive"}


def test_residual_acf_starts_at_lag_one_and_sees_ar1():
    fit = diagnostics.fit_baselines(make_global(ar1_errors))[FULL]
    table = diagnostics.residual_acf(fit)
    assert table["lag"].tolist() == list(range(1, diagnostics.ACF_LAGS + 1))
    assert table["acf"].iloc[0] > table["band"].iloc[0]


def test_new_figures_are_written_at_thesis_width(tmp_path):
    fit = diagnostics.fit_baselines(make_global(ar1_errors))[FULL]
    written = plotting.save(plotting.residuals_figure(fit.years, fit.resid), tmp_path, "res")
    written += plotting.save(plotting.acf_figure(diagnostics.residual_acf(fit)), tmp_path, "acf")
    assert [p.suffix for p in written] == [".pdf", ".png", ".pdf", ".png"]
    for png in written[1::2]:
        width = int.from_bytes(png.read_bytes()[16:20], "big")
        assert width == round(plotting.WIDTH_INCHES * plotting.PNG_DPI)


needs_global = pytest.mark.skipif(
    not paths.GLOBAL_ANALYSIS.exists(), reason="step 04 output not present locally"
)


@pytest.fixture(scope="module")
def real():
    if not paths.GLOBAL_ANALYSIS.exists():
        pytest.skip("step 04 output not present locally")
    global_analysis = pd.read_csv(paths.GLOBAL_ANALYSIS)
    return global_analysis, diagnostics.fit_baselines(global_analysis)


@needs_global
def test_real_baseline_reproduces_2025(real):
    _, fits = real
    fit = fits[diagnostics.BASELINE]
    expected = report.EXPECTED_2025
    assert round(fit.params[diagnostics.PREDICTOR], 2) == expected["slope"]
    assert round(fit.params["const"], 2) == expected["intercept"]
    assert round(fit.rsquared, 4) == expected["r_squared"]
    dw = diagnostics.autocorrelation({diagnostics.BASELINE: fit})["statistic"].iloc[0]
    assert round(dw, 3) == expected["durbin_watson"]


@needs_global
def test_real_baseline_matches_step_05_numpy_fit(real):
    global_analysis, fits = real
    fit = fits[diagnostics.BASELINE]
    check = report.ols(global_analysis["noaa_anomaly"], global_analysis["n_rows_total"])
    assert fit.params[diagnostics.PREDICTOR] == pytest.approx(check["slope"], rel=1e-10)
    assert fit.params["const"] == pytest.approx(check["intercept"], rel=1e-10)
    assert fit.rsquared == pytest.approx(check["r_squared"], rel=1e-10)


@needs_global
def test_real_baseline_predicts_negative_counts_early(real):
    _, fits = real
    years = diagnostics.negative_fitted_years(fits[diagnostics.BASELINE])
    assert (len(years), years.min(), years.max()) == (21, 1902, 1933)


@needs_global
def test_real_series_have_a_unit_root_in_levels(real):
    global_analysis, _ = real
    verdicts = diagnostics.stationarity_verdicts(diagnostics.stationarity(global_analysis))
    levels = verdicts[verdicts["form"] == "levels"]
    assert set(levels["verdict"]) == {"unit root"}
