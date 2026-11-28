"""Tests for the step 05 tables.

The unit tests build small tables by hand. The integration tests need the outputs of
steps 01 to 04, and the yearly comparison also needs the git-ignored 2025 table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climate_disasters import emdat, groups, paths, plotting, report


def fake_events() -> pd.DataFrame:
    """Four events in five rows. The flood covers two countries, one without a death figure."""
    df = pd.DataFrame(
        {
            "event_id": ["2005-0001", "2005-0001", "2005-0002", "1950-0003", "2013-0004"],
            "year": [2005, 2005, 2005, 1950, 2013],
            "subgroup": [
                "Hydrological",
                "Hydrological",
                "Geophysical",
                "Meteorological",
                "Extra-terrestrial",
            ],
            "deaths": [10, None, None, 3, None],
        }
    )
    df["subgroup"] = df["subgroup"].astype("string")
    df["deaths"] = df["deaths"].astype("Int64")
    return groups.classify(df)


def fake_yearly() -> pd.DataFrame:
    """1900-2021 with one climate-related and one geophysical country-event every year."""
    years = range(emdat.FIRST_YEAR, emdat.LAST_YEAR + 1)
    df = pd.DataFrame({"year": years})
    for g in [*groups.GROUPS, "total"]:
        n = {"climate_related": 1, "geophysical": 1, "total": 2}.get(g, 0)
        df[f"n_rows_{g}"] = n
        df[f"n_events_{g}"] = n
        df[f"deaths_n_missing_{g}"] = 0
    # Geophysical deaths are missing in every year from 2000, climate-related never.
    df.loc[df["year"] >= 2000, ["deaths_n_missing_geophysical", "deaths_n_missing_total"]] = 1
    return df


def test_number_formatting():
    assert report.fmt_count(16126) == "16,126"
    assert report.fmt_share(0.2918) == "29.2%"
    assert report.fmt_share(float("nan")) == "n/a"
    assert report.fmt_years(1993, 2021) == "1993-2021"


def test_markdown_table_aligns_numbers_right():
    table = report.markdown_table(pd.DataFrame({"Name": ["a"], "N": ["1,000"]}), right=["N"])
    assert table.splitlines() == ["| Name | N |", "| --- | ---: |", "| a | 1,000 |"]


def test_subgroup_table_counts_rows_events_and_missing_deaths():
    table = report.subgroup_table(fake_events()).set_index(["group", "subgroup"])
    hydro = table.loc[("climate_related", "Hydrological")]
    assert (hydro["country_events"], hydro["events"], hydro["share_without_deaths"]) == (2, 1, 0.5)
    climate = table.loc[("climate_related", "all")]
    assert (climate["country_events"], climate["events"]) == (3, 2)
    assert ("geophysical", "all") not in table.index
    total = table.loc[("total", "all")]
    assert (total["country_events"], total["events"], total["share_without_deaths"]) == (5, 4, 0.6)


def test_overall_missing_deaths_per_row_and_per_event():
    overall = report.missing_death_overall(fake_events())
    assert overall["country_events"] == pytest.approx(3 / 5)
    # The flood has a figure in one of its rows, so only two of four events have none.
    assert overall["events"] == pytest.approx(2 / 4)


def test_decade_table_labels_and_sums():
    table = report.decade_table(fake_yearly())
    assert table["decade"].tolist()[:2] == ["1900-09", "1910-19"]
    assert table["decade"].iloc[-1] == "2020-21"
    assert table["climate_related"].iloc[0] == 10
    assert table["climate_related"].iloc[-1] == 2
    assert table["total"].sum() == fake_yearly()["n_events_total"].sum()


def test_missing_share_by_decade():
    shares = report.missing_share_by_decade(fake_yearly()).set_index("decade")
    assert shares.loc["1990-99", "geophysical"] == 0
    assert shares.loc["2000-09", "geophysical"] == 1
    assert shares.loc["2000-09", "climate_related"] == 0
    assert pd.isna(shares.loc["2000-09", "biological"])


def test_missing_by_period():
    periods = report.missing_by_period(fake_yearly()).set_index("period")
    assert periods.index.tolist() == ["1900-1959", "1960-1999", "2000-2021"]
    assert periods.loc["2000-2021", "geophysical"] == 1
    assert periods.loc["2000-2021", "total"] == 0.5
    assert periods.loc["1900-1959", "country_events"] == 120


def test_match_and_outside_sample_tables():
    match = report.match_table({"emdat_without_population": ["TWN", "GLP"], "population_only": []})
    assert match["codes"].tolist() == [2, 0]
    assert match["list"].tolist() == ["TWN GLP", ""]

    table = pd.DataFrame(
        {
            "iso_modern": ["TWN", "TWN", "GLP", "ESP"],
            "in_analysis_sample": [False, False, False, True],
            "exclusion_reason": ["no population", "no population", "no population", ""],
            "n_events_total": [3, 1, 2, 9],
        }
    )
    outside = report.outside_sample_table(table).iloc[0]
    assert (outside["reason"], outside["units"], outside["codes"], outside["country_events"]) == (
        "no population",
        2,
        "GLP TWN",
        6,
    )


def test_ols_recovers_a_known_line():
    x = np.arange(10.0)
    fit = report.ols(x, 3 + 2 * x)
    assert fit["slope"] == pytest.approx(2)
    assert fit["intercept"] == pytest.approx(3)
    assert fit["r_squared"] == pytest.approx(1)


def test_durbin_watson_known_values():
    # Residuals that alternate in sign make every difference large, giving 3.0, while two
    # runs of equal sign leave two differences at zero, giving 1.0.
    assert report.durbin_watson(np.array([1.0, -1.0, 1.0, -1.0])) == pytest.approx(3.0)
    assert report.durbin_watson(np.array([1.0, 1.0, -1.0, -1.0])) == pytest.approx(1.0)


def test_replication_without_the_2025_table_skips_the_yearly_check():
    table = pd.DataFrame(
        {"year": [1901, 1902, 1903], "noaa_anomaly": [0.0, 1.0, 2.0], "n_rows_total": [1, 3, 5]}
    )
    rep = report.replication(table, None)
    assert rep["slope"] == pytest.approx(2)
    assert rep["years_identical"] is None


REAL_INPUTS = [paths.EMDAT_HARMONISED, paths.GLOBAL_YEAR, paths.GLOBAL_ANALYSIS]
needs_outputs = pytest.mark.skipif(
    not all(p.exists() for p in REAL_INPUTS), reason="outputs of steps 01-04 not present locally"
)


@needs_outputs
def test_real_replication_matches_2025():
    rep = report.replication(pd.read_csv(paths.GLOBAL_ANALYSIS), None)
    assert rep["n"] == 121
    assert round(rep["slope"], 2) == report.EXPECTED_2025["slope"]
    assert round(rep["intercept"], 2) == report.EXPECTED_2025["intercept"]
    assert round(rep["r_squared"], 4) == report.EXPECTED_2025["r_squared"]
    assert round(rep["durbin_watson"], 3) == report.EXPECTED_2025["durbin_watson"]


@needs_outputs
@pytest.mark.skipif(
    not paths.ARCHIVE_PER_YEAR.exists(), reason="2025 tables are git-ignored and not present"
)
def test_real_yearly_counts_identical_to_2025():
    rep = report.replication(
        pd.read_csv(paths.GLOBAL_ANALYSIS), pd.read_csv(paths.ARCHIVE_PER_YEAR)
    )
    assert rep["years_compared"] == 121
    assert rep["years_identical"]


@needs_outputs
def test_real_missing_death_shares():
    events = groups.classify(emdat.read_events(paths.EMDAT_HARMONISED))
    overall = report.missing_death_overall(events)
    assert report.fmt_share(overall["country_events"]) == "29.2%"
    assert report.fmt_share(overall["events"]) == "27.1%"
    total = report.subgroup_table(events).iloc[-1]
    assert (total["country_events"], total["events"]) == (16_126, 14_381)


@needs_outputs
def test_real_figures_are_written(tmp_path):
    yearly, global_analysis = pd.read_csv(paths.GLOBAL_YEAR), pd.read_csv(paths.GLOBAL_ANALYSIS)
    written = plotting.save(
        plotting.missing_deaths_figure(report.missing_share_by_decade(yearly)),
        tmp_path,
        "fig3_2_missing_deaths",
    )
    written += plotting.save(
        plotting.global_series_figure(global_analysis), tmp_path, "fig3_3_global_series"
    )
    assert sorted(p.name for p in written) == [
        "fig3_2_missing_deaths.pdf",
        "fig3_2_missing_deaths.png",
        "fig3_3_global_series.pdf",
        "fig3_3_global_series.png",
    ]
    assert all(p.stat().st_size > 1000 for p in written)


def test_wilson_interval_five_of_ten():
    low, high = report.wilson_interval(5, 10)
    assert low == pytest.approx(0.237, abs=1e-3)
    assert high == pytest.approx(0.763, abs=1e-3)


def test_wilson_interval_edges():
    low, high = report.wilson_interval(np.array([0, 10, 0]), np.array([10, 10, 0]))
    assert low[0] == pytest.approx(0) and 0 < high[0] < 0.35
    assert high[1] == pytest.approx(1) and 0.65 < low[1] < 1
    assert np.isnan(low[2]) and np.isnan(high[2])


def test_missing_share_by_decade_carries_counts_intervals_and_ticks():
    shares = report.missing_share_by_decade(fake_yearly()).set_index("decade")
    assert shares["decade_tick"].iloc[0] == "1900s"
    assert shares["decade_tick"].iloc[-1] == "2020-21"
    row = shares.loc["2000-09"]
    assert row["geophysical_n"] == 10
    assert row["geophysical_low"] < row["geophysical"] <= row["geophysical_high"]
    assert (shares["climate_related_low"] <= shares["climate_related"]).all()
