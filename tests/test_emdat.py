"""Tests for step 01.

The unit tests build a tiny fake export, so they run anywhere (including GitHub
Actions) without the EM-DAT file, which cannot be redistributed. The final test
runs against the real file only when it is present locally.
"""

from __future__ import annotations

import pandas as pd
import pytest

from climate_disasters import emdat, paths


def fake_export(**overrides) -> pd.DataFrame:
    """Three rows: one event across two countries plus one single-country event."""
    rows = {
        "Year": [2005, 2005, 2010],
        "Seq": [12, 12, 3],
        "ISO": ["PAK", "IND", "HTI"],
        "Country": ["Pakistan", "India", "Haiti"],
        "Region": ["Southern Asia", "Southern Asia", "Caribbean"],
        "Continent": ["Asia", "Asia", "Americas"],
        "Disaster Subgroup": ["Geophysical", "Geophysical", "Geophysical"],
        "Disaster Type": ["Earthquake"] * 3,
        "Disaster Subtype": ["Ground movement"] * 3,
        "Start Year": [2005, 2005, 2010],
        "Total Deaths": [73338, None, 222570],
        "Total Affected": [5128000, 156622, 3700000],
        "Unused column": ["x", "y", "z"],
    }
    rows.update(overrides)
    return pd.DataFrame(rows)


def test_identifiers_follow_emdat_disno():
    df = emdat.tidy(fake_export())
    assert df["disno"].tolist() == ["2005-0012-PAK", "2005-0012-IND", "2010-0003-HTI"]
    assert df["event_id"].nunique() == 2


def test_unused_columns_are_dropped():
    df = emdat.tidy(fake_export())
    assert "Unused column" not in df.columns


def test_missing_deaths_stay_missing_not_zero():
    df = emdat.tidy(fake_export())
    assert df["deaths"].isna().sum() == 1
    assert df["deaths"].sum() == 73338 + 222570


def test_clean_export_passes_validation():
    assert emdat.find_problems(emdat.tidy(fake_export())) == []


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"Year": [1899, 2005, 2010]}, "year outside"),
        # The two 2005 rows share year and sequence number, so the same ISO code gives both
        # the same DisNo.
        ({"ISO": ["PAK", "PAK", "HTI"]}, "share a DisNo"),
        ({"ISO": ["PAK", "india", "HTI"]}, "three-letter ISO"),
        ({"Disaster Subgroup": ["Geophysical", "Geophysical", "Cosmic"]}, "unknown or missing"),
        ({"Total Deaths": [-1, None, 5]}, "negative deaths"),
    ],
)
def test_validation_catches_each_problem(overrides, expected):
    df = emdat.tidy(fake_export(**overrides))
    with pytest.raises(emdat.EmdatValidationError, match=expected):
        emdat.validate(df)


def test_all_problems_reported_together():
    df = emdat.tidy(fake_export(Year=[1899, 2005, 2010], **{"Total Deaths": [-1, None, 5]}))
    assert len(emdat.find_problems(df)) == 2


def test_missing_column_fails_on_read(tmp_path):
    path = tmp_path / "broken.csv"
    fake_export().drop(columns=["Seq"]).to_csv(path, index=False)
    with pytest.raises(emdat.EmdatValidationError, match="Seq"):
        emdat.read_raw(path)


def test_deaths_round_trip_as_integers_not_floats(tmp_path):
    path = tmp_path / "events.csv"
    emdat.tidy(fake_export()).to_csv(path, index=False)

    events = emdat.read_events(path)
    assert events["deaths"].dtype == "Int64"
    assert events["deaths"].isna().sum() == 1

    rewritten = tmp_path / "rewritten.csv"
    events.to_csv(rewritten, index=False)
    assert rewritten.read_text() == path.read_text()
    assert "73338.0" not in rewritten.read_text()


@pytest.mark.skipif(not paths.EMDAT_RAW.exists(), reason="EM-DAT export not present locally")
def test_real_export():
    df = emdat.validate(emdat.tidy(emdat.read_raw(paths.EMDAT_RAW)))
    summary = emdat.summarise(df)
    assert summary["country_event_rows"] == 16_126
    assert summary["physical_events"] == 14_381
