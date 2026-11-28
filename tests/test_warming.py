"""Tests for the country warming measures of step 08."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climate_disasters import cckp, paths, warming

YEARS = np.arange(1901, 2022)


def tidy(series: dict[str, np.ndarray]) -> pd.DataFrame:
    """A tidy CCKP-shaped table from one array of yearly values per code."""
    return pd.concat(
        [
            pd.DataFrame({"iso": iso, "year": YEARS, "tas": values})
            for iso, values in series.items()
        ],
        ignore_index=True,
    )


def step(early: float, late: float) -> np.ndarray:
    """A series at early until 1960 and at late afterwards."""
    return np.where(YEARS <= 1960, early, late)


def test_normals_warming_on_a_constructed_series():
    table = warming.normals_warming(tidy({"AAA": step(10.0, 11.5)})).set_index("iso")
    assert table.loc["AAA", "tas_early"] == pytest.approx(10.0)
    assert table.loc["AAA", "tas_late"] == pytest.approx(11.5)
    assert table.loc["AAA", "warming"] == pytest.approx(1.5)


def test_an_incomplete_normal_gives_no_warming_and_is_dropped():
    gap = step(10.0, 11.0)
    gap[YEARS == 1910] = np.nan
    table, dropped = warming.country_warming(tidy({"AAA": step(10.0, 11.0), "BBB": gap}), set())
    assert list(table["iso"]) == ["AAA"]
    assert dropped == ["BBB"]


def test_trend_recovers_a_known_slope():
    rng = np.random.default_rng(0)
    rising = 10 + 0.08 * (YEARS - 1901) / 10 + rng.normal(0, 0.05, len(YEARS))
    trend = warming.warming_trend(tidy({"AAA": rising}), ["AAA"]).iloc[0]
    assert trend["trend_per_decade"] == pytest.approx(0.08, abs=0.005)
    assert trend["trend_ci_low"] < 0.08 < trend["trend_ci_high"]


def test_sample_flag_and_agreement():
    rng = np.random.default_rng(1)
    series = {
        code: 10 + slope * (YEARS - 1901) / 10 + rng.normal(0, 0.05, len(YEARS))
        for code, slope in [("AAA", 0.02), ("BBB", 0.06), ("CCC", 0.1), ("DDD", 0.14)]
    }
    table, dropped = warming.country_warming(tidy(series), {"AAA", "CCC"})
    assert dropped == []
    assert table.set_index("iso")["in_step04_sample"].to_dict() == {
        "AAA": True,
        "BBB": False,
        "CCC": True,
        "DDD": False,
    }
    assert warming.agreement(table)["pearson"] > 0.99


def test_sharp_outliers_flag_only_a_country_unlike_all_its_neighbours():
    table = pd.DataFrame({"iso": ["A", "B", "C", "D"], "warming": [1.8, 1.1, 1.2, 1.4]})
    neighbours = {"A": ["B", "C", "D"], "B": ["A", "C", "D"], "C": ["A", "B"], "D": ["B", "C"]}
    flagged = warming.sharp_outliers(table, neighbours)
    # A is 0.4 above its highest neighbour, and D is 0.2 above its highest, inside the margin.
    assert list(flagged["iso"]) == ["A"]
    assert flagged.iloc[0]["outside_by"] == pytest.approx(0.4)


@pytest.fixture(scope="module")
def real():
    if not paths.CCKP_RAW.exists():
        pytest.skip("CCKP file not present locally")
    tas = cckp.tidy(cckp.validate(cckp.read_raw(paths.CCKP_RAW)))
    return warming.country_warming(tas, set())


def test_real_countries_with_complete_normals(real):
    table, dropped = real
    assert len(table) == 244
    assert dropped == ["BLM", "BVT"]


def test_real_measures_agree(real):
    table, _ = real
    assert warming.agreement(table)["pearson"] > 0.98


def test_area_weighted_mean_counts_large_units_more():
    table = pd.DataFrame({"warming": [2.0, 0.0], "area_km2": [3.0, 1.0]})
    assert warming.area_weighted_mean(table) == pytest.approx(1.5)


def test_series_warming_differences_the_normals_and_ignores_the_baseline():
    years = np.arange(1890, 2030)
    step = np.where(years >= 1992, 1.2, 0.0)
    for baseline in (0.0, 0.7):
        series = pd.DataFrame({"year": years, "anomaly": step - baseline})
        assert warming.series_warming(series) == pytest.approx(1.2)


def test_series_warming_names_missing_normal_years():
    series = pd.DataFrame({"year": np.arange(1905, 2022), "anomaly": 0.0})
    with pytest.raises(ValueError, match=r"\[1901, 1902, 1903, 1904\]"):
        warming.series_warming(series)
