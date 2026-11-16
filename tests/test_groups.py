"""Tests for the analysis groups used in step 03."""

from __future__ import annotations

import pandas as pd
import pytest

from climate_disasters import emdat, groups


def fake_events(subgroups=("Hydrological", "Hydrological", "Geophysical")) -> pd.DataFrame:
    """The first two rows are one event across two countries."""
    return pd.DataFrame(
        {
            "event_id": ["2005-0012", "2005-0012", "2010-0003"],
            "subgroup": pd.array(subgroups, dtype="string"),
        }
    )


def test_mapping_covers_exactly_the_known_subgroups():
    assert set(groups.SUBGROUP_GROUPS) == emdat.KNOWN_SUBGROUPS
    assert set(groups.SUBGROUP_GROUPS.values()) == set(groups.GROUPS)


@pytest.mark.parametrize(
    "subgroup, group",
    [
        ("Hydrological", "climate_related"),
        ("Meteorological", "climate_related"),
        ("Climatological", "climate_related"),
        ("Geophysical", "geophysical"),
        ("Biological", "biological"),
        ("Extra-terrestrial", "other"),
    ],
)
def test_each_subgroup_maps(subgroup, group):
    df = groups.classify(fake_events(subgroups=(subgroup, subgroup, "Geophysical")))
    assert df["group"].iloc[0] == group


def test_clean_events_pass_validation():
    assert groups.find_problems(groups.classify(fake_events())) == []


def test_unknown_subgroup_fails():
    df = groups.classify(fake_events(subgroups=("Hydrological", "Hydrological", "Cosmic")))
    with pytest.raises(groups.GroupValidationError, match="outside the mapping"):
        groups.validate(df)


def test_event_with_two_subgroups_fails():
    df = groups.classify(fake_events(subgroups=("Hydrological", "Meteorological", "Geophysical")))
    with pytest.raises(groups.GroupValidationError, match="more than one subgroup"):
        groups.validate(df)


def test_all_problems_reported_together():
    # The first event's two rows disagree on the subgroup, and Cosmic is outside the
    # mapping: two problems.
    df = groups.classify(fake_events(subgroups=("Hydrological", "Meteorological", "Cosmic")))
    assert len(groups.find_problems(df)) == 2
