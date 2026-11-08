"""Tests for step 03.

The unit tests build a handful of harmonised events by hand, so they run without the
EM-DAT file. The integration tests run only when the step 02 output is present, and
the comparison with the 2025 tables only when the git-ignored archive data is too.
"""

from __future__ import annotations

import pandas as pd
import pytest

from climate_disasters import aggregate, countries, emdat, groups, paths

ARCHIVE_PER_YEAR = (
    paths.ROOT / "archive/original_2025/Data_Analysis/Datasets/DISASTERS_PER_YEAR.csv"
)


def fake_events() -> pd.DataFrame:
    """Five events in seven rows.

    2004-0001 is a heatwave in mainland Spain and the Canary Islands, which merge
    under ESP. 2005-0002 is a flood in Czechia and Slovakia, which share G_CSK.
    1985-0003 is a Soviet earthquake. 2005-0004 is a Haitian storm with no death
    figure, and 2010-0005 a Haitian epidemic.
    """
    rows = [
        ("2004-0001", 2004, "ESP", "ESP", "ESP", "Meteorological", 26),
        ("2004-0001", 2004, "SPI", "ESP", "ESP", "Meteorological", 13),
        ("2005-0002", 2005, "CZE", "CZE", "G_CSK", "Hydrological", 6),
        ("2005-0002", 2005, "SVK", "SVK", "G_CSK", "Hydrological", 54),
        ("1985-0003", 1985, "SUN", "SUN", "G_SUN", "Geophysical", 100),
        ("2005-0004", 2005, "HTI", "HTI", "HTI", "Meteorological", None),
        ("2010-0005", 2010, "HTI", "HTI", "HTI", "Biological", 7),
    ]
    df = pd.DataFrame(
        rows,
        columns=["event_id", "year", "iso_emdat", "iso_modern", "iso_stable", "subgroup", "deaths"],
    )
    for col in ["event_id", "iso_emdat", "iso_modern", "iso_stable", "subgroup"]:
        df[col] = df[col].astype("string")
    df["deaths"] = df["deaths"].astype("Int64")
    return groups.classify(df)


def at(table: pd.DataFrame, **where) -> pd.Series:
    match = pd.Series(True, index=table.index)
    for col, value in where.items():
        match &= table[col] == value
    assert match.sum() == 1
    return table[match].iloc[0]


def test_multi_country_event_counts_once_as_event_and_per_country_as_rows():
    # 2005 holds the flood in Czechia and Slovakia plus the storm in Haiti.
    row = at(aggregate.global_year(fake_events()), year=2005)
    assert row["n_rows_climate_related"] == 3
    assert row["n_events_climate_related"] == 2
    assert row["n_rows_total"] == 3
    assert row["n_events_total"] == 2


def test_two_rows_under_one_merged_key_count_as_one_event():
    row = at(aggregate.country_year_modern(fake_events()), iso_modern="ESP", year=2004)
    assert row["n_events_total"] == 1
    assert row["deaths_reported_total"] == 26 + 13

    row = at(aggregate.country_year_stable(fake_events()), iso_stable="G_CSK", year=2005)
    assert row["n_events_climate_related"] == 1
    assert row["deaths_reported_climate_related"] == 6 + 54


def test_missing_deaths_are_counted_not_summed_as_zero():
    yearly = aggregate.global_year(fake_events())
    row = at(yearly, year=2005)
    assert row["deaths_reported_total"] == 60
    assert row["deaths_n_missing_total"] == 1

    modern = aggregate.country_year_modern(fake_events())
    unknown = at(modern, iso_modern="HTI", year=2005)
    nothing = at(modern, iso_modern="HTI", year=2006)
    assert (unknown["deaths_reported_total"], unknown["deaths_n_missing_total"]) == (0, 1)
    assert (nothing["deaths_reported_total"], nothing["deaths_n_missing_total"]) == (0, 0)


def test_years_with_no_events_appear_with_zeros():
    yearly = aggregate.global_year(fake_events())
    assert yearly["year"].tolist() == list(range(emdat.FIRST_YEAR, emdat.LAST_YEAR + 1))
    assert (at(yearly, year=1950).drop("year") == 0).all()


@pytest.mark.parametrize(
    "build, key, first_year",
    [
        (aggregate.country_year_modern, "iso_modern", aggregate.MODERN_FIRST_YEAR),
        (aggregate.country_year_stable, "iso_stable", emdat.FIRST_YEAR),
    ],
)
def test_panels_are_balanced(build, key, first_year):
    panel = build(fake_events())
    years = list(range(first_year, emdat.LAST_YEAR + 1))
    assert len(panel) == panel[key].nunique() * len(years)
    assert not panel.duplicated([key, "year"]).any()
    assert all(unit_years.tolist() == years for _, unit_years in panel.groupby(key)["year"])


def test_modern_panel_starts_in_1993_without_dissolved_states():
    modern = aggregate.country_year_modern(fake_events())
    assert modern["year"].min() == aggregate.MODERN_FIRST_YEAR
    assert not modern["iso_modern"].isin(countries.DISSOLVED_CODES).any()
    assert sorted(modern["iso_modern"].unique()) == ["CZE", "ESP", "HTI", "SVK"]


def test_stable_panel_units_are_codes_with_an_event():
    stable = aggregate.country_year_stable(fake_events())
    assert sorted(stable["iso_stable"].unique()) == ["ESP", "G_CSK", "G_SUN", "HTI"]


def test_groups_sum_to_total():
    yearly = aggregate.global_year(fake_events())
    for measure in ["n_rows", "deaths_reported", "deaths_n_missing"]:
        parts = sum(yearly[f"{measure}_{g}"] for g in groups.GROUPS)
        assert (parts == yearly[f"{measure}_total"]).all()


def real_events() -> pd.DataFrame:
    return groups.validate(groups.classify(emdat.read_events(paths.EMDAT_HARMONISED)))


needs_events = pytest.mark.skipif(
    not paths.EMDAT_HARMONISED.exists(), reason="step 02 output not present locally"
)
needs_archive = pytest.mark.skipif(
    not ARCHIVE_PER_YEAR.exists(), reason="2025 tables are git-ignored and not present"
)


@needs_events
def test_real_totals():
    yearly = aggregate.global_year(real_events())
    assert yearly["n_rows_total"].sum() == 16_126
    assert yearly["n_events_total"].sum() == 14_381


@needs_events
def test_real_panel_dimensions():
    events = real_events()
    assert aggregate.country_year_modern(events).shape[0] == 217 * 29
    assert aggregate.country_year_stable(events).shape[0] == 197 * 122


@needs_events
@needs_archive
def test_real_yearly_rows_match_2025_total_disasters():
    yearly = aggregate.global_year(real_events()).set_index("year")
    original = pd.read_csv(ARCHIVE_PER_YEAR).set_index("Year")
    assert yearly.index.tolist() == original.index.tolist()
    assert (yearly["n_rows_total"] == original["Total_Disasters"]).all()


@needs_events
@needs_archive
def test_real_yearly_deaths_match_2025_total_deaths():
    # The 2025 code summed blank deaths as zero, which gives the same total as summing
    # only the reported figures. The difference is that deaths_n_missing now says how
    # many rows each total leaves out.
    yearly = aggregate.global_year(real_events()).set_index("year")
    original = pd.read_csv(ARCHIVE_PER_YEAR).set_index("Year")
    assert (yearly["deaths_reported_total"] == original["Total_Deaths"]).all()
