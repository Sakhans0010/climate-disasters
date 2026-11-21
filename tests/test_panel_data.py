"""Tests for building the step 09 country-year panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climate_disasters import panel_data, paths


def test_type_counts_count_distinct_events():
    events = pd.DataFrame(
        {
            "event_id": ["e1", "e1", "e2", "e3"],
            "year": [2000, 2000, 2000, 2001],
            "iso_modern": ["AAA", "AAA", "AAA", "AAA"],
            "disaster_type": ["Flood", "Flood", "Storm", "Flood"],
        }
    )
    counts = panel_data.type_counts(events, panel_data.TYPE_OUTCOMES).set_index("year")
    assert counts.loc[2000, "n_flood"] == 1
    assert counts.loc[2000, "n_storm"] == 1
    assert counts.loc[2001, "n_flood"] == 1


def test_type_counts_reject_an_event_with_two_types():
    events = pd.DataFrame(
        {
            "event_id": ["e1", "e1"],
            "year": [2000, 2000],
            "iso_modern": ["AAA", "BBB"],
            "disaster_type": ["Flood", "Storm"],
        }
    )
    with pytest.raises(panel_data.PanelDataError, match="e1"):
        panel_data.type_counts(events, panel_data.TYPE_OUTCOMES)


def sample_rows():
    return pd.DataFrame(
        {
            "iso": ["AAA", "AAA", "BBB", "BBB"],
            "year": [1993, 1994, 1993, 1994],
            "in_emdat": True,
            "tas": [10.0, 11.0, 20.0, 21.0],
            "population": 1e6,
            "log_population": np.log(1e6),
            "n_climate_related": [1, 0, 2, 3],
            "n_geophysical": [0, 0, 1, 0],
        }
    )


def climate(values, name):
    rows = [(iso, year) for iso in ["AAA", "BBB"] for year in [1992, 1993, 1994]]
    table = pd.DataFrame(rows, columns=["iso", "year"])
    table[name] = values
    return table


def test_build_adds_lags_precipitation_and_zero_type_counts():
    tas = climate([9.0, 10.0, 11.0, 19.0, 20.0, 21.0], "tas")
    pr = climate([100.0] * 6, "pr")
    types = pd.DataFrame({"iso": ["AAA"], "year": [1994], "n_flood": [2], "n_storm": [1]})
    panel = panel_data.build(sample_rows(), tas, pr, types).set_index(["iso", "year"])
    assert panel.loc[("AAA", 1993), "tas_lag1"] == 9.0
    assert panel.loc[("BBB", 1994), "tas_lag1"] == 20.0
    assert panel.loc[("AAA", 1994), "n_flood"] == 2
    assert panel.loc[("BBB", 1993), "n_flood"] == 0
    assert panel.loc[("AAA", 1993), "log_pr"] == pytest.approx(np.log(100.0))


def test_build_lists_every_problem():
    tas = climate([9.0, 10.0, 11.0, 19.0, 20.0, 21.0], "tas")
    tas = tas[~((tas["iso"] == "BBB") & (tas["year"] == 1992))]
    pr = climate([100.0, 100.0, 0.0, 100.0, 100.0, 100.0], "pr")
    pr = pr[~((pr["iso"] == "BBB") & (pr["year"] == 1994))]
    types = pd.DataFrame(columns=["iso", "year", "n_flood", "n_storm"])
    with pytest.raises(panel_data.PanelDataError) as error:
        panel_data.build(sample_rows(), tas, pr, types)
    message = str(error.value)
    assert "without tas_lag1: ['BBB']" in message
    assert "without pr: ['BBB']" in message
    assert "not positive in ['AAA']" in message


def test_within_sd_removes_country_and_year_means():
    rows = [(iso, year) for iso in ["A", "B", "C"] for year in range(1993, 1998)]
    panel = pd.DataFrame(rows, columns=["iso", "year"])
    panel["tas"] = panel["iso"].map({"A": 5, "B": 15, "C": 25}) + 0.1 * (panel["year"] - 1993)
    assert panel_data.within_sd(panel) == pytest.approx(0, abs=1e-10)
    assert panel_data.within_sd(panel, two_way=False) > 0.1


def test_top_units_rank_by_climate_related_events():
    panel = sample_rows()
    assert panel_data.top_units(panel, 1) == ["BBB"]


@pytest.mark.skipif(not paths.COUNTRY_YEAR_ANALYSIS.exists(), reason="step 04 output not present")
def test_real_sample_matches_step_04():
    sample = panel_data.read_sample(pd.read_csv(paths.COUNTRY_YEAR_ANALYSIS))
    assert (len(sample), sample["iso"].nunique()) == (6206, 214)
    assert (sample["year"].min(), sample["year"].max()) == panel_data.YEARS
    assert panel_data.within_sd(sample) == pytest.approx(0.356, abs=0.001)


def test_repeats_count_identical_years_and_find_the_longest_run():
    years = list(range(1990, 2022))
    values = [float(y) for y in years]
    for frozen in range(2001, 2006):
        values[years.index(frozen)] = 2000.0
    values[years.index(2015)] = values[years.index(2014)]
    table = pd.DataFrame({"iso": "AAA", "year": years, "tas": values})
    other = pd.DataFrame({"iso": "BBB", "year": years, "tas": [float(y) for y in years]})
    found = panel_data.repeats(pd.concat([table, other]), "tas", {"AAA", "BBB"})
    assert found["iso"].tolist() == ["AAA"]
    row = found.iloc[0]
    assert (row["n_repeats"], row["longest"], row["run"]) == (6, 6, "2000-2005")


def test_repeats_compare_the_first_sample_year_with_the_year_before():
    years = list(range(1990, 2022))
    values = [float(y) for y in years]
    values[years.index(1993)] = values[years.index(1992)]
    table = pd.DataFrame({"iso": "AAA", "year": years, "pr": values})
    found = panel_data.repeats(table, "pr", {"AAA"})
    assert (found.iloc[0]["n_repeats"], found.iloc[0]["run"]) == (1, "1993-1993")
