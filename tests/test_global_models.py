"""Tests for step 07.

The unit tests simulate yearly counts whose answer is known: a rate ratio, an absent
effect, an interaction, an ARIMA order. The leakage test changes every year the
out-of-sample models are asked to predict and checks that nothing they learned moves.
The integration tests need the step 04 output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climate_disasters import global_models, paths, plotting

YEARS = np.arange(1901, 2022)


def nb_counts(rng, mu, alpha=0.02):
    """Draw NB2 counts with mean mu and variance mu + alpha mu², as a gamma-Poisson mixture."""
    return rng.poisson(rng.gamma(1 / alpha, mu * alpha))


def synthetic_global(
    climate_irr=1.0, geophysical_irr=1.0, seed=0, levels=(4.0, 3.0)
) -> pd.DataFrame:
    """A global_analysis-shaped table with known anomaly effects on each group.

    The anomaly is drawn independently of the year, so a trend cannot stand in for it
    and the true rate ratios are identifiable. Rows equal events, which is enough for
    the code paths that read n_rows_*. levels are the log means of the two groups in
    2000; larger values give larger counts and so more precise estimates.
    """
    rng = np.random.default_rng(seed)
    anomaly = rng.normal(0, 0.5, len(YEARS))
    decades = (YEARS - 2000) / 10
    climate = nb_counts(rng, np.exp(levels[0] + 0.15 * decades + np.log(climate_irr) * anomaly))
    geophysical = nb_counts(
        rng, np.exp(levels[1] + 0.05 * decades + np.log(geophysical_irr) * anomaly)
    )
    return pd.DataFrame(
        {
            "year": YEARS,
            "noaa_anomaly": anomaly,
            "n_events_climate_related": climate,
            "n_events_geophysical": geophysical,
            "n_rows_climate_related": climate,
            "n_rows_geophysical": geophysical,
        }
    )


def test_trend_bases_have_the_stated_number_of_columns():
    years = pd.Series(YEARS)
    widths = {
        t: global_models.trend_basis(years, t).shape[1] for t in global_models.TREND_CANDIDATES
    }
    assert widths == {
        "linear": 1,
        "quadratic": 2,
        "spline_3": 3,
        "spline_4": 4,
        "spline_5": 5,
        "spline_6": 6,
    }
    for trend in global_models.TREND_CANDIDATES:
        exog = global_models.design(pd.DataFrame({"year": YEARS}), trend, with_anomaly=False)
        assert np.linalg.matrix_rank(exog.to_numpy()) == exog.shape[1]


def test_linear_trend_is_in_decades_from_2000():
    basis = global_models.trend_basis(pd.Series([1990, 2000, 2020]), "linear")
    assert basis["trend"].tolist() == [-1.0, 0.0, 2.0]


def test_negative_binomial_recovers_a_known_rate_ratio():
    data = synthetic_global(climate_irr=1.5)
    result = global_models.fit_nb(
        data["n_events_climate_related"], global_models.design(data, "linear", True), hac_lags=4
    )
    low, high = np.exp(result.conf_int().loc["noaa_anomaly"])
    assert np.exp(result.params["noaa_anomaly"]) == pytest.approx(1.5, abs=0.15)
    assert low < 1.5 < high


def test_pearson_residuals_follow_the_nb2_variance():
    data = synthetic_global()
    y = data["n_events_climate_related"]
    result = global_models.fit_nb(y, global_models.design(data, "linear", False))
    mu, alpha = result.predict(), result.params["alpha"]
    expected = (y - mu) / np.sqrt(mu + alpha * mu**2)
    assert np.allclose(global_models.pearson_residuals(result, y), expected)


def test_trend_selection_never_sees_the_anomaly():
    data = synthetic_global(climate_irr=2.0)
    scrambled = data.assign(
        noaa_anomaly=data["noaa_anomaly"].sample(frac=1, random_state=1).to_numpy()
    )
    first = global_models.select_trend(data, "n_events_climate_related")
    second = global_models.select_trend(scrambled, "n_events_climate_related")
    pd.testing.assert_frame_equal(first, second)
    assert first["selected"].sum() == 1


def test_nb_models_label_prespecified_main_and_sensitivity_rows():
    table = global_models.nb_models(synthetic_global(), "events")
    counts = table.groupby("model").size().to_dict()
    assert counts == {"nb_main": 4, "nb_prespecified": 4, "nb_trend_sensitivity": 24}
    main = table[table["model"] == "nb_main"]
    assert (main["trend"] == main["selected_trend"]).all()
    assert set(table.loc[table["model"] == "nb_prespecified", "trend"]) == {"linear"}


def test_first_differences_find_no_effect_when_there_is_none():
    rng = np.random.default_rng(3)
    data = synthetic_global()
    # Two independent random walks. Both trend and neither causes the other, which is the
    # spurious-regression setting the differenced model is meant to handle.
    data["noaa_anomaly"] = np.cumsum(rng.normal(0, 0.1, len(YEARS)))
    data["n_events_climate_related"] = 200 + np.cumsum(rng.normal(2, 10, len(YEARS)))
    table = global_models.first_differences(data, "events")
    row = table[(table["group"] == "climate_related") & (table["window"] == "1901-2021")].iloc[0]
    assert row["ci_low"] < 0 < row["ci_high"]
    assert row["scale"] == "events per °C"


def test_first_differences_recover_a_known_slope():
    rng = np.random.default_rng(4)
    data = synthetic_global()
    data["noaa_anomaly"] = np.cumsum(rng.normal(0, 0.1, len(YEARS)))
    data["n_events_climate_related"] = (
        100 + 50 * data["noaa_anomaly"] + rng.normal(0, 1, len(YEARS))
    )
    table = global_models.first_differences(data, "events")
    row = table[(table["group"] == "climate_related") & (table["window"] == "1901-2021")].iloc[0]
    assert row["effect"] == pytest.approx(50, abs=5)


def _arima_draw(seed):
    """y = 20 x plus ARIMA(1, 1, 0) errors, with x a random walk."""
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 0.1, len(YEARS)))
    shocks = rng.normal(0, 5, len(YEARS))
    errors = np.zeros(len(YEARS))
    for t in range(1, len(YEARS)):
        errors[t] = 0.8 * errors[t - 1] + shocks[t]
    return pd.Series(20 * x + np.cumsum(errors)), pd.Series(x, name="noaa_anomaly")


def test_arima_order_selection_across_draws():
    # AIC picks the true order most often but not always. In 20 trial draws it chose
    # (1, 1, 0) 12 times and always kept the AR term. So the test checks rates over
    # ten seeded draws rather than the order chosen in one.
    chosen, covered = [], 0
    for seed in range(100, 110):
        y, x = _arima_draw(seed)
        order, result = global_models.select_arima_order(y, x)
        chosen.append(order)
        low, high = result.conf_int().loc["noaa_anomaly"]
        covered += low < 20 < high
    assert all(order[0] >= 1 for order in chosen)
    assert max(set(chosen), key=chosen.count) == (1, 1, 0)
    assert covered >= 8


def test_arima_selection_takes_the_lowest_aic():
    y, x = _arima_draw(100)
    order, result = global_models.select_arima_order(y, x)
    aics = {o: global_models.fit_arima_errors(y, x, o).aic for o in global_models.ARIMA_ORDERS}
    assert result.aic == min(aics.values())
    assert order == min(aics, key=aics.get)


def _stacked_linear_row(data):
    table = global_models.negative_control(data, "events")
    return table[
        (table["model"] == "stacked_sensitivity")
        & (table["window"] == "1901-2021")
        & (table["trend"] == "linear")
    ].iloc[0]


@pytest.mark.parametrize("climate_irr, geophysical_irr", [(1.5, 1.0), (1.3, 1.3)])
def test_negative_control_recovers_the_ratio_of_rate_ratios(climate_irr, geophysical_irr):
    # One draw misses the truth about one time in twenty by design, and in 30 trial draws
    # of the first case the interval covered 1.5 in 28. So the test checks the average
    # and the coverage over ten seeded draws rather than a single draw.
    truth = climate_irr / geophysical_irr
    rows = [
        _stacked_linear_row(
            synthetic_global(climate_irr, geophysical_irr, seed=seed, levels=(6.0, 5.0))
        )
        for seed in range(10)
    ]
    assert np.mean([r["effect"] for r in rows]) == pytest.approx(truth, abs=0.05)
    assert sum(r["ci_low"] < truth < r["ci_high"] for r in rows) >= 8


def test_stacked_ratio_matches_separate_fits():
    # With one dispersion shared between groups the stacked fit is not exactly two
    # separate fits, but its ratio of rate ratios should agree with theirs closely.
    data = synthetic_global(climate_irr=1.4, geophysical_irr=0.9, seed=8)
    separate = {
        group: global_models.fit_nb(
            data[f"n_events_{group}"], global_models.design(data, "linear", True)
        ).params["noaa_anomaly"]
        for group in global_models.GROUPS
    }
    expected = np.exp(separate["climate_related"] - separate["geophysical"])
    assert _stacked_linear_row(data)["effect"] == pytest.approx(expected, rel=0.02)


def test_out_of_sample_split_has_no_leakage():
    data = synthetic_global(climate_irr=1.4)
    tampered = data.copy()
    later = tampered["year"] > global_models.TRAIN_LAST_YEAR
    for column in ["n_events_climate_related", "n_events_geophysical"]:
        tampered.loc[later, column] = tampered.loc[later, column] * 10 + 7
    original = global_models.out_of_sample_predictions(data)
    changed = global_models.out_of_sample_predictions(tampered)
    pd.testing.assert_series_equal(original["predicted"], changed["predicted"])
    assert not original["observed"].equals(changed["observed"])
    assert original["year"].min() == global_models.TRAIN_LAST_YEAR + 1


def test_naive_model_repeats_the_last_training_value():
    data = synthetic_global()
    predictions = global_models.out_of_sample_predictions(data)
    naive = predictions[(predictions["model"] == "naive") & (predictions["group"] == "geophysical")]
    last = data.loc[data["year"] == global_models.TRAIN_LAST_YEAR, "n_events_geophysical"].iloc[0]
    assert (naive["predicted"] == last).all()


def test_out_of_sample_errors():
    predictions = pd.DataFrame(
        {
            "group": ["g"] * 4,
            "model": ["m", "m", "n", "n"],
            "year": [2001, 2002, 2001, 2002],
            "observed": [10.0, 20.0, 10.0, 20.0],
            "predicted": [13.0, 16.0, 10.0, 20.0],
        }
    )
    errors = global_models.out_of_sample_errors(predictions).set_index("model")
    assert errors.loc["m", "mae"] == pytest.approx(3.5)
    assert errors.loc["m", "rmse"] == pytest.approx(np.sqrt(12.5))
    assert errors.loc["n", "mae"] == 0


def test_year_anomaly_correlation_per_window():
    data = synthetic_global()
    data["noaa_anomaly"] = (data["year"] - 1950) / 100
    table = global_models.year_anomaly_correlation(data).set_index("window")
    assert table.loc["1901-2021", "correlation"] == pytest.approx(1.0)
    assert table.loc["2000-2021", "n"] == 22


def test_figures_are_written_at_thesis_width(tmp_path):
    data = synthetic_global(climate_irr=1.3)
    estimates = global_models.estimates(data)
    primary = estimates[estimates["outcome"] == global_models.PRIMARY_OUTCOME]
    predictions = global_models.out_of_sample_predictions(data)
    written = plotting.save(plotting.anomaly_effects_figure(primary), tmp_path, "effects")
    written += plotting.save(plotting.out_of_sample_figure(predictions), tmp_path, "oos")
    for png in written[1::2]:
        width = int.from_bytes(png.read_bytes()[16:20], "big")
        assert width == round(plotting.WIDTH_INCHES * plotting.PNG_DPI)


@pytest.fixture(scope="module")
def real():
    if not paths.GLOBAL_ANALYSIS.exists():
        pytest.skip("step 04 output not present locally")
    global_analysis = pd.read_csv(paths.GLOBAL_ANALYSIS)
    predictions = global_models.out_of_sample_predictions(global_analysis)
    return {
        "global_analysis": global_analysis,
        "estimates": global_models.estimates(global_analysis),
        "correlation": global_models.year_anomaly_correlation(global_analysis),
        "oos_predictions": predictions,
        "oos_errors": global_models.out_of_sample_errors(predictions),
    }


def _row(table, **where):
    for column, value in where.items():
        table = table[table[column] == value]
    assert len(table) == 1, where
    return table.iloc[0]


def test_real_year_anomaly_correlation(real):
    correlation = real["correlation"].set_index("window")["correlation"]
    assert round(correlation["1901-2021"], 3) == 0.915


def test_real_prespecified_model_and_its_failed_checks(real):
    est = real["estimates"]
    pre = _row(
        est, model="nb_prespecified", outcome="events", group="climate_related", window="1901-2021"
    )
    main = _row(est, model="nb_main", outcome="events", group="climate_related", window="1901-2021")
    assert round(pre["effect"], 2) == 0.24
    assert pre["ci_high"] < 1
    assert pre["aic"] > main["aic"]
    assert pre["ljung_box_p_lag10"] < 0.001


def test_real_main_trends_and_negative_control(real):
    est = real["estimates"]
    main = est[(est["model"] == "nb_main") & (est["outcome"] == "events")]
    keys = zip(main["group"], main["window"], strict=True)
    assert dict(zip(keys, main["trend"], strict=True)) == {
        ("climate_related", "1901-2021"): "spline_6",
        ("climate_related", "2000-2021"): "quadratic",
        ("geophysical", "1901-2021"): "spline_6",
        ("geophysical", "2000-2021"): "linear",
    }
    geophysical = main[main["group"] == "geophysical"]
    assert ((geophysical["ci_low"] < 1) & (geophysical["ci_high"] > 1)).all()
    assert main["converged"].astype(bool).all()


def test_real_out_of_sample_errors(real):
    errors = real["oos_errors"].set_index(["group", "model"])
    assert round(errors.loc[("climate_related", "linear_2025"), "mae"], 1) == 51.5
    assert errors.loc[("climate_related", "trend_only_nb"), "mae"] > 300


def test_real_report_keeps_its_interpretation(real):
    pattern = global_models.expected_pattern(real["estimates"])
    assert all(pattern.values()), [k for k, v in pattern.items() if not v]
    text = global_models.render(real)
    assert "needs revising" not in text
    assert text.index("## The main model") < text.index("## Main results")


def test_extended_splines_stay_out_of_the_main_specification():
    data = synthetic_global(climate_irr=1.2)
    extended = global_models.extended_spline_models(data, "events")
    assert set(extended["model"]) == {"nb_extended_splines", "stacked_extended_splines"}
    assert set(extended["trend"]) == set(global_models.EXTENDED_SPLINES)
    assert set(extended["window"]) == {global_models.EXTENDED_WINDOW}
    assert len(extended) == len(global_models.EXTENDED_SPLINES) * (len(global_models.GROUPS) + 1)
    assert not set(global_models.EXTENDED_SPLINES) & set(global_models.TREND_CANDIDATES)
    main = global_models.nb_models(data, "events")
    assert set(main["selected_trend"]) <= set(global_models.TREND_CANDIDATES)


def test_log_changes_drop_the_differences_touching_a_zero_year():
    data = pd.DataFrame(
        {"year": [1901, 1902, 1903, 1904, 1905], "noaa_anomaly": 0.0, "n": [5, 0, 7, 8, 9]}
    )
    changes = global_models.log_changes(data, "n", "drop_zero")
    assert changes.loc[changes["dropped"], "year"].tolist() == [1902, 1903]
    assert changes.loc[~changes["dropped"], "d_log"].notna().all()
    assert not global_models.log_changes(data, "n", "log1p")["dropped"].any()


def _log_draw(seed, climate_factor, geophysical_factor):
    """Counts whose log changes respond to the anomaly change by known factors per °C."""
    rng = np.random.default_rng(seed)
    data = synthetic_global()
    anomaly = np.cumsum(rng.normal(0, 0.1, len(YEARS)))
    data["noaa_anomaly"] = anomaly
    for group, factor, level in [
        ("climate_related", climate_factor, 6.0),
        ("geophysical", geophysical_factor, 5.0),
    ]:
        log_count = level + 0.01 * np.arange(len(YEARS)) + np.log(factor) * anomaly
        counts = np.round(np.exp(log_count + rng.normal(0, 0.02, len(YEARS))))
        data[f"n_events_{group}"] = counts
    return data


def test_log_first_differences_recover_a_known_percent_change():
    table = global_models.log_first_differences(_log_draw(9, 1.5, 1.0), "events")
    row = table[(table["group"] == "climate_related") & (table["window"] == "1901-2021")].iloc[0]
    # The simulated noise gives an interval of roughly 8 points either side of the truth,
    # so the check is that the 95% interval covers +50%, not a fixed tolerance.
    assert row["ci_low"] < 50 < row["ci_high"]
    assert row["ci_low"] > 0
    assert row["scale"] == "percent per °C"
    assert row["n_dropped"] == 0


def test_stacked_log_first_differences_recover_the_difference_between_groups():
    table = global_models.stacked_log_first_differences(_log_draw(10, 1.5, 1.0), "events")
    full = table[table["window"] == "1901-2021"].iloc[0]
    assert full["ci_low"] < 50 < full["ci_high"]
    assert full["ci_low"] > 0
    alike = global_models.stacked_log_first_differences(_log_draw(11, 1.3, 1.3), "events")
    full = alike[alike["window"] == "1901-2021"].iloc[0]
    assert full["ci_low"] < 0 < full["ci_high"]
