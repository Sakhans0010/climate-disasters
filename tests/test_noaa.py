"""Tests for the NOAA reader used in step 04."""

from __future__ import annotations

import pytest

from climate_disasters import noaa, paths


def write(tmp_path, text):
    path = tmp_path / "noaa.csv"
    path.write_text(text)
    return path


def test_reads_years_and_anomalies(tmp_path):
    df = noaa.read_raw(write(tmp_path, "Year,Anomaly\n1901,-0.11\n1902,-0.22\n"))
    assert df.columns.tolist() == ["year", "anomaly"]
    assert noaa.find_problems(df) == []
    assert noaa.summarise(df)["years"] == 2


def test_missing_column_fails_on_read(tmp_path):
    with pytest.raises(noaa.NoaaValidationError, match="Anomaly"):
        noaa.read_raw(write(tmp_path, "Year,Value\n1901,-0.11\n"))


def test_all_problems_reported_together(tmp_path):
    # 1901 appears twice, its second value is not a number, and 1902 and 1903 are missing:
    # three problems.
    df = noaa.read_raw(write(tmp_path, "Year,Anomaly\n1901,-0.11\n1901,x\n1904,0.1\n"))
    problems = noaa.find_problems(df)
    assert len(problems) == 3
    with pytest.raises(
        noaa.NoaaValidationError, match="years missing from the series: \\[1902, 1903\\]"
    ):
        noaa.validate(df)


@pytest.mark.skipif(not paths.NOAA_RAW.exists(), reason="NOAA file not present locally")
def test_real_series_covers_1901_2022():
    summary = noaa.summarise(noaa.validate(noaa.read_raw(paths.NOAA_RAW)))
    assert (summary["first_year"], summary["last_year"], summary["years"]) == (1901, 2022, 122)


def test_reads_the_land_export_with_its_header(tmp_path):
    text = (
        '# Title: "Global Land January - December Average Temperature Departures"\n'
        "# Units: Degrees Celsius\n# Base Period: 1901-2000\n"
        "Year,Departure from Average\n1850,-0.52\n1851,-0.33\n"
    )
    df = noaa.read_raw(write(tmp_path, text), noaa.LAND_COLUMNS)
    assert df["year"].tolist() == [1850, 1851]
    assert df["anomaly"].tolist() == [-0.52, -0.33]


@pytest.mark.skipif(not paths.NOAA_LAND_RAW.exists(), reason="NOAA land file not present locally")
def test_real_land_series_covers_both_normals():
    land = noaa.validate(noaa.read_raw(paths.NOAA_LAND_RAW, noaa.LAND_COLUMNS))
    assert land["year"].min() <= 1901 and land["year"].max() >= 2021
