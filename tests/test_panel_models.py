"""Known-answer tests for the step 09 Poisson models with fixed effects."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climate_disasters import panel_models, paths

YEARS = np.arange(1993, 2022)
TRUE_RATIO = 1.3


def simulate(seed, n_units=200, confounded=False, shocked=False):
    """A panel with a known temperature rate ratio and optional confounding."""
    rng = np.random.default_rng(seed)
    units = [f"u{i:03d}" for i in range(n_units)]
    data = pd.DataFrame([(u, y) for u in units for y in YEARS], columns=["iso", "year"])
    level = data["iso"].map(dict(zip(units, rng.normal(0, 1, n_units), strict=True)))
    shock = data["year"].map(dict(zip(YEARS, rng.normal(0, 0.5, len(YEARS)), strict=True)))
    data["tas"] = 20 + rng.normal(0, 0.4, len(data))
    log_rate = level + np.log(TRUE_RATIO) * data["tas"] - 20 * np.log(TRUE_RATIO)
    if confounded:
        # Hotter countries report more for reasons unrelated to temperature.
        data["tas"] += 3 * level
        log_rate += 1.5 * level
    if shocked:
        # A common shock moves temperature and counts together in some years.
        data["tas"] += 2 * shock
        log_rate += 2 * shock
    data["y"] = rng.poisson(np.exp(log_rate))
    return data


def ratio(data, **kwargs):
    return float(np.exp(panel_models.fit(data, "y", ["tas"], **kwargs).params["tas"]))


def test_recovers_a_known_rate_ratio():
    assert ratio(simulate(1)) == pytest.approx(TRUE_RATIO, rel=0.05)


def test_country_effects_remove_a_country_level_confounder():
    data = simulate(2, confounded=True)
    pooled = np.exp(
        np.polyfit(data["tas"], np.log(data["y"].groupby(data["iso"]).transform("mean") + 1), 1)[0]
    )
    assert pooled > 1.5
    assert ratio(data) == pytest.approx(TRUE_RATIO, rel=0.05)


def test_year_effects_absorb_a_common_shock():
    assert ratio(simulate(3, shocked=True)) == pytest.approx(TRUE_RATIO, rel=0.05)


def test_units_without_events_are_dropped_and_reported():
    data = simulate(4, n_units=50)
    data.loc[data["iso"].isin(["u000", "u007"]), "y"] = 0
    result = panel_models.fit(data, "y", ["tas"])
    assert result.dropped == {"u000": panel_models.NO_EVENTS, "u007": panel_models.NO_EVENTS}
    assert result.n_units == 48
    assert result.n_obs == 48 * len(YEARS)


def test_a_trend_cannot_identify_events_only_at_the_edge():
    data = simulate(5, n_units=50)
    edge = data["iso"] == "u001"
    data.loc[edge, "y"] = np.where(data.loc[edge, "year"] == YEARS[-1], 3, 0)
    middle = data["iso"] == "u002"
    data.loc[middle, "y"] = np.where(data.loc[middle, "year"] == 2005, 3, 0)
    reasons = panel_models.unidentified_units(data, "y", trend=True)
    assert reasons == {"u001": panel_models.EDGE_ONLY}
    assert panel_models.unidentified_units(data, "y") == {}
    assert panel_models.fit(data, "y", ["tas"], trend=True).converged


def test_conditional_likelihood_matches_the_dummy_fit():
    data = simulate(6, n_units=60)
    data.loc[data["iso"] == "u000", "y"] = 0
    fitted = panel_models.fit(data, "y", ["tas"]).params["tas"]
    assert panel_models.conditional_check(data, "y", ["tas"])["tas"] == pytest.approx(
        fitted, abs=1e-8
    )


def test_stacked_interaction_is_the_difference_of_separate_fits():
    data = simulate(7, n_units=60).rename(columns={"y": "a"})
    data["b"] = np.random.default_rng(8).poisson(np.exp(0.2 * (data["tas"] - 20)))
    separate = {g: panel_models.fit(data, g, ["tas"]).params["tas"] for g in ["a", "b"]}
    stacked = panel_models.stack(data, {"a": "a", "b": "b"}, ["tas"])
    joint = panel_models.fit(
        stacked, "count", ["tas", "tas_x_b"], unit="unit", time="time", cluster="iso"
    )
    assert joint.params["tas"] == pytest.approx(separate["a"], abs=1e-7)
    assert joint.params["tas_x_b"] == pytest.approx(separate["b"] - separate["a"], abs=1e-7)


def test_a_collinear_design_raises():
    data = simulate(9, n_units=30)
    data["tas_copy"] = 2 * data["tas"]
    with pytest.raises(panel_models.PanelModelError, match="rank"):
        panel_models.fit(data, "y", ["tas", "tas_copy"])


def test_effect_scales_the_ratio_and_its_interval():
    result = panel_models.fit(simulate(10, n_units=60), "y", ["tas"])
    per_degree = panel_models.effect(result, "tas", "cluster")
    per_half = panel_models.effect(result, "tas", "cluster", scale=0.5)
    assert per_half["irr"] == pytest.approx(per_degree["irr"] ** 0.5)
    assert per_half["ci_high"] == pytest.approx(per_degree["ci_high"] ** 0.5)


@pytest.mark.skipif(
    not (paths.COUNTRY_YEAR_ANALYSIS.exists() and paths.PANEL_ESTIMATES.exists()),
    reason="step 04 and step 09 outputs not present locally",
)
def test_real_main_model_drops_the_units_without_events():
    estimates = pd.read_csv(paths.PANEL_ESTIMATES)
    main = estimates[(estimates["spec"] == "main") & (estimates["term"] == "tas")]
    by_outcome = main.set_index("outcome")
    assert by_outcome.loc["n_climate_related", "n_units"] == 200
    assert by_outcome.loc["n_geophysical", "n_units"] == 101
    assert estimates["converged"].all()
