"""Tests for step 02.

The unit tests use a small fake policy and a few events, so they run without the
EM-DAT file. The final tests run against the real table only when it is present
locally.
"""

from __future__ import annotations

import pandas as pd
import pytest

from climate_disasters import countries, emdat, paths


def fake_policy(**overrides) -> pd.DataFrame:
    """One row of each unit type."""
    rows = {
        "emdat_iso": ["SPI", "DFR", "SCG", "SUN", "KAZ"],
        "emdat_name": [
            "Canary Is",
            "Germany Fed Rep",
            "Serbia Montenegro",
            "Soviet Union",
            "Kazakhstan",
        ],
        "iso_modern": ["ESP", "DEU", "SRB", "SUN", "KAZ"],
        "iso_stable": ["ESP", "DEU", "G_YUG", "G_SUN", "G_SUN"],
        "unit_type": [
            "subnational_merged",
            "historical_merged",
            "historical_merged",
            "historical",
            "successor",
        ],
        "note": ["a", "b", "c", "d", "e"],
    }
    rows.update(overrides)
    return pd.DataFrame(rows, dtype="string")


def fake_events(codes=("ESP", "SPI", "DFR", "SCG", "SUN", "KAZ", "HTI"), years=None):
    """One event per code unless the caller shares an event_id between rows."""
    years = years or [2004, 2004, 1985, 2000, 1985, 2000, 2010]
    return pd.DataFrame(
        {
            "disno": [
                f"{y}-{i:04d}-{c}" for i, (y, c) in enumerate(zip(years, codes, strict=True))
            ],
            "event_id": [f"{y}-{i:04d}" for i, y in enumerate(years)],
            "year": years,
            "seq": list(range(len(codes))),
            "iso_emdat": pd.array(codes, dtype="string"),
            "country_emdat": pd.array(codes, dtype="string"),
            "deaths": pd.array([1, None, 3, 4, 5, 6, 7][: len(codes)], dtype="Int64"),
        }
    )


# What the data would hold: the fake events plus the targets of the fake policy.
CODES = pd.Series(["ESP", "SPI", "DFR", "DEU", "SCG", "SRB", "SUN", "KAZ", "HTI"], dtype="string")


@pytest.mark.parametrize(
    "code, modern, stable, unit_type",
    [
        ("SPI", "ESP", "ESP", "subnational_merged"),
        ("DFR", "DEU", "DEU", "historical_merged"),
        ("SCG", "SRB", "G_YUG", "historical_merged"),
        ("SUN", "SUN", "G_SUN", "historical"),
        ("KAZ", "KAZ", "G_SUN", "successor"),
    ],
)
def test_each_mapping_type(code, modern, stable, unit_type):
    df = countries.harmonise(fake_events(), fake_policy())
    row = df[df["iso_emdat"] == code].iloc[0]
    assert (row["iso_modern"], row["iso_stable"], row["unit_type"]) == (modern, stable, unit_type)


def test_unlisted_code_passes_through_unchanged():
    df = countries.harmonise(fake_events(), fake_policy())
    row = df[df["iso_emdat"] == "HTI"].iloc[0]
    assert (row["iso_modern"], row["iso_stable"], row["unit_type"]) == ("HTI", "HTI", "country")


def test_rows_order_and_missing_deaths_are_kept():
    events = fake_events()
    df = countries.harmonise(events, fake_policy())
    assert df["disno"].tolist() == events["disno"].tolist()
    assert df["deaths"].isna().sum() == 1


def test_clean_policy_and_table_pass_validation():
    assert countries.find_policy_problems(fake_policy(), CODES) == []
    assert countries.find_problems(countries.harmonise(fake_events(), fake_policy())) == []


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"emdat_iso": ["SPI", "SPI", "SCG", "SUN", "KAZ"]}, "duplicate policy rows"),
        ({"iso_modern": ["ESP", "deu", "SRB", "SUN", "KAZ"]}, "malformed iso_modern"),
        ({"iso_modern": ["ESP", "DEU", "SRB", "SUN", None]}, "malformed iso_modern"),
        ({"iso_stable": ["ESP", "DEU", "G_YUGO", "G_SUN", "G_SUN"]}, "malformed iso_stable"),
        ({"iso_modern": ["ESP", "DEU", "SRB", "SUN", "KAZZ"]}, "malformed iso_modern"),
        ({"iso_modern": ["ESP", "RUZ", "SRB", "SUN", "KAZ"]}, "iso_modern targets not in EM-DAT"),
        ({"iso_stable": ["ESP", "DEU", "G_XXX", "G_SUN", "G_SUN"]}, "iso_stable values not in"),
        ({"iso_stable": ["ESP", "RUZ", "G_YUG", "G_SUN", "G_SUN"]}, "iso_stable values not in"),
    ],
)
def test_policy_validation_catches_each_problem(overrides, expected):
    with pytest.raises(countries.CountryValidationError, match=expected):
        countries.validate_policy(fake_policy(**overrides), CODES)


def test_all_policy_problems_reported_together():
    # SPI twice is a duplicate, RUZ is well formed but not a code in the data, and "bad" is
    # malformed: three separate problems.
    policy = fake_policy(
        emdat_iso=["SPI", "SPI", "SCG", "SUN", "KAZ"],
        iso_stable=["ESP", "RUZ", "G_YUG", "G_SUN", "bad"],
    )
    assert len(countries.find_policy_problems(policy, CODES)) == 3


def test_blank_policy_cell_is_reported_as_unmapped():
    # Only DFR has a blank unit type, and the fake events hold exactly one DFR row.
    policy = fake_policy(unit_type=["subnational_merged", None, "a", "b", "c"])
    df = countries.harmonise(fake_events(), policy)
    with pytest.raises(countries.CountryValidationError, match="1 rows without unit_type"):
        countries.validate(df)


@pytest.mark.parametrize("code", ["SUN", "YUG", "CSK"])
def test_dissolved_code_in_1995_fails(code):
    # YUG and CSK are not in the fake policy, so they pass through to iso_modern unchanged,
    # which is how they reach the check.
    events = fake_events(codes=(code,), years=[1995])
    with pytest.raises(countries.CountryValidationError, match="from 1992 onwards"):
        countries.validate(countries.harmonise(events, fake_policy()))


def test_dissolved_code_passes_in_1991():
    events = fake_events(codes=("SUN",), years=[1991])
    assert countries.find_problems(countries.harmonise(events, fake_policy())) == []


def test_mapping_summary_covers_changed_codes_only():
    events = fake_events(codes=("SUN", "SUN", "HTI"), years=[1950, 1980, 2010])
    summary = countries.mapping_summary(countries.harmonise(events, fake_policy()))
    row = summary.iloc[0]
    assert len(summary) == 1
    assert (row["iso_emdat"], row["rows"]) == ("SUN", 2)
    assert (row["first_year"], row["last_year"]) == (1950, 1980)


def test_repeated_keys_are_counted_for_each_key():
    events = fake_events(codes=("ESP", "SPI", "KAZ", "SUN"), years=[2004, 2004, 1985, 1985])
    events["event_id"] = ["2004-0001", "2004-0001", "1985-0002", "1985-0002"]
    summary = countries.summarise(countries.harmonise(events, fake_policy()))
    assert summary["repeated_event_keys_iso_modern"] == 1
    assert summary["rows_in_repeated_keys_iso_modern"] == 2
    assert summary["repeated_event_keys_iso_stable"] == 2
    assert summary["rows_in_repeated_keys_iso_stable"] == 4


@pytest.mark.skipif(not paths.EMDAT_EVENTS.exists(), reason="step 01 output not present locally")
def test_real_events_keep_every_row():
    events = emdat.read_events(paths.EMDAT_EVENTS)
    policy = countries.validate_policy(countries.read_policy(paths.ISO_POLICY), events["iso_emdat"])
    df = countries.validate(countries.harmonise(events, policy))
    summary = countries.summarise(df)

    assert len(df) == 16_126
    assert df["disno"].tolist() == events["disno"].tolist()
    assert len(policy) == 35
    assert len(countries.mapping_summary(df)) == 35
    assert summary["repeated_event_keys_iso_modern"] == 2
    assert summary["repeated_event_keys_iso_stable"] == 55
    assert df["deaths"].isna().sum() == 4_713
