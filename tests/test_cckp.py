"""Tests for the CCKP reader and the country anomaly used in step 04."""

from __future__ import annotations

import json

import pytest

from climate_disasters import cckp, paths

BASELINE = range(cckp.BASELINE_YEARS[0], cckp.BASELINE_YEARS[1] + 1)


def write(tmp_path, data):
    path = tmp_path / "cckp.json"
    path.write_text(json.dumps({"metadata": {"status": "success"}, "data": data}))
    return path


def series(values_by_year):
    return {f"{year}-07": value for year, value in values_by_year.items()}


def flat(level, extra=None):
    """The same value in every baseline year, plus any years given in extra."""
    return series({**dict.fromkeys(BASELINE, level), **(extra or {})})


def test_reads_one_row_per_country_and_year(tmp_path):
    raw = cckp.read_raw(write(tmp_path, {"ABW": flat(28.0), "CHE": flat(5.0)}))
    df = cckp.tidy(cckp.validate(raw))
    assert len(df) == 2 * len(BASELINE)
    assert df.columns.tolist() == ["iso", "year", "tas", "tas_anomaly"]


def test_anomaly_is_against_the_country_own_baseline(tmp_path):
    raw = cckp.read_raw(
        write(tmp_path, {"ABW": flat(28.0, {2000: 29.5}), "CHE": flat(5.0, {2000: 6.0})})
    )
    df = cckp.tidy(raw).set_index(["iso", "year"])
    assert df.loc[("ABW", 2000), "tas_anomaly"] == pytest.approx(1.5)
    assert df.loc[("CHE", 2000), "tas_anomaly"] == pytest.approx(1.0)
    assert df.loc[("ABW", 1915), "tas_anomaly"] == pytest.approx(0.0)


def test_incomplete_baseline_gives_no_anomaly_and_nothing_is_interpolated(tmp_path):
    values = flat(10.0, {2000: 11.0})
    values["1910-07"] = None
    df = cckp.tidy(cckp.read_raw(write(tmp_path, {"ABC": values})))
    assert df["tas_anomaly"].isna().all()
    assert df["tas"].isna().sum() == 1


def test_null_series_stays_missing_and_counts_as_a_gap(tmp_path):
    df = cckp.tidy(cckp.read_raw(write(tmp_path, {"BLM": flat(None), "ABW": flat(28.0)})))
    assert df.loc[df["iso"] == "BLM", "tas"].isna().all()
    gaps = cckp.coverage_gaps(df)
    assert gaps["BLM"] == 121
    assert gaps["ABW"] == 121 - len(BASELINE)


def test_kosovo_is_read_as_xkx(tmp_path):
    df = cckp.tidy(cckp.read_raw(write(tmp_path, {"KSV": flat(10.0)})))
    assert set(df["iso"]) == {"XKX"}


@pytest.mark.parametrize(
    "data, expected",
    [
        ({"ab1": flat(1.0)}, "not ISO3-shaped"),
        ({"ABW": {"1901-01": 1.0}}, "labels not of the form"),
        ({"ABW": flat(1.0, {1905: "warm"})}, "non-numeric values"),
        ({"ABW": flat(1.0, {1905: True})}, "non-numeric values"),
        ({"KSV": flat(1.0), "XKX": flat(2.0)}, "repeated country-years after aliasing"),
    ],
)
def test_validation_catches_each_problem(tmp_path, data, expected):
    with pytest.raises(cckp.CckpValidationError, match=expected):
        cckp.validate(cckp.read_raw(write(tmp_path, data)))


def test_all_problems_reported_together(tmp_path):
    # A lowercase code, a January label where the file uses July, and a text value: three
    # problems in a single entry.
    raw = cckp.read_raw(write(tmp_path, {"ab1": {"1901-01": "x"}}))
    assert len(cckp.find_problems(raw)) == 3


def test_file_without_data_fails_on_read(tmp_path):
    path = tmp_path / "cckp.json"
    path.write_text(json.dumps({"metadata": {"status": "error"}}))
    with pytest.raises(cckp.CckpValidationError, match="no 'data'"):
        cckp.read_raw(path)


@pytest.mark.skipif(not paths.CCKP_RAW.exists(), reason="CCKP file not present locally")
def test_real_file_has_china_and_india_for_every_year():
    df = cckp.tidy(cckp.validate(cckp.read_raw(paths.CCKP_RAW)))
    for code in ["CHN", "IND"]:
        years = df.loc[(df["iso"] == code) & df["tas"].notna(), "year"]
        assert set(range(1901, 2022)) <= set(years)
    assert set(cckp.coverage_gaps(df)) == {"BLM", "BVT"}
    assert "KSV" not in set(df["iso"])
