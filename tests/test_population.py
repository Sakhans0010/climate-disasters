"""Tests for the World Bank population reader used in step 04."""

from __future__ import annotations

import pytest

from climate_disasters import paths, population

NOTES = '"Data Source","World Development Indicators",\n\n"Last Updated Date","2026-10-08",\n\n'
HEADER = '"Country Name","Country Code","Indicator Name","Indicator Code","1993","1994",\n'


def write(tmp_path, rows, metadata):
    data = tmp_path / "API_SP.POP.TOTL.csv"
    data.write_text(
        NOTES
        + HEADER
        + "".join(f'"{c}","{c}","Population, total","SP.POP.TOTL",{a},{b},\n' for c, a, b in rows)
    )
    meta = tmp_path / "Metadata_Country.csv"
    meta.write_text(
        '"Country Code","Region","IncomeGroup",\n'
        + "".join(f'"{c}","{r}","",\n' for c, r in metadata)
    )
    return data, meta


def read(tmp_path, rows, metadata):
    return population.tidy(population.read_raw(*write(tmp_path, rows, metadata)))


# WLD has an empty Region and INX is missing from the metadata, the two ways an
# aggregate appears in the real files. PSE has a blank population for 1993.
ROWS = [
    ("CHN", 1180000000, 1190000000),
    ("WLD", 5600000000, 5700000000),
    ("INX", "", ""),
    ("PSE", "", 2500000),
]
METADATA = [("CHN", "East Asia & Pacific"), ("WLD", ""), ("PSE", "Middle East & North Africa")]


def test_aggregates_and_unlisted_codes_are_dropped(tmp_path):
    df = read(tmp_path, ROWS, METADATA)
    assert sorted(df["iso"].unique()) == ["CHN", "PSE"]
    assert population.find_problems(df) == []


def test_population_is_integer_and_blanks_stay_missing(tmp_path):
    df = read(tmp_path, ROWS, METADATA).set_index(["iso", "year"])
    assert df["population"].dtype == "Int64"
    assert df.loc[("CHN", 1993), "population"] == 1_180_000_000
    assert df["population"].isna().sum() == 1


def test_negative_population_fails(tmp_path):
    df = read(tmp_path, [("CHN", -5, 10)], METADATA)
    with pytest.raises(population.PopulationValidationError, match="negative population"):
        population.validate(df)


def test_remaining_aggregate_fails(tmp_path):
    df = read(tmp_path, ROWS, METADATA)
    df.loc[0, "region"] = None
    with pytest.raises(population.PopulationValidationError, match="aggregates or unlisted"):
        population.validate(df)


def test_missing_metadata_column_fails_on_read(tmp_path):
    data, meta = write(tmp_path, ROWS, METADATA)
    meta.write_text('"Country Code","IncomeGroup",\n"CHN","",\n')
    with pytest.raises(population.PopulationValidationError, match="Region"):
        population.read_raw(data, meta)


needs_population = pytest.mark.skipif(
    not paths.POPULATION_RAW.exists(), reason="World Bank population not present locally"
)


@needs_population
def test_real_file_drops_world_and_keeps_china_and_india():
    df = population.validate(
        population.tidy(population.read_raw(paths.POPULATION_RAW, paths.POPULATION_METADATA))
    )
    assert "WLD" not in set(df["iso"])
    assert "INX" not in set(df["iso"])
    assert df["iso"].nunique() == 217
    for code in ["CHN", "IND"]:
        years = df.loc[(df["iso"] == code) & df["population"].notna(), "year"]
        assert set(range(1993, 2022)) <= set(years)
