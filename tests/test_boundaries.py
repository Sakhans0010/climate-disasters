"""Tests for matching Natural Earth boundaries to CCKP units in step 08."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import MultiPolygon, box

from climate_disasters import boundaries, paths


def fake_countries() -> gpd.GeoDataFrame:
    """A mainland with two overseas parts, and a separate country."""
    parent = MultiPolygon([box(0, 40, 10, 50), box(-55, 2, -52, 5), box(55, -21, 56, -20)])
    return gpd.GeoDataFrame(
        {"name": ["Parentland", "Other"], "adm0": ["PAR", "OTH"], "iso": ["PAR", "OTH"]},
        geometry=[parent, box(20, 40, 30, 50)],
        crs="EPSG:4326",
    )


def fake_split(**changes) -> pd.DataFrame:
    rows = {
        "cckp_iso": ["GUF", "REU"],
        "name": ["Guiana", "Reunion"],
        "parent_adm0": ["PAR", "PAR"],
        "lon_min": [-56.0, 54.0],
        "lon_max": [-51.0, 57.0],
        "lat_min": [1.0, -22.0],
        "lat_max": [6.0, -19.0],
        "note": ["", ""],
    }
    rows.update(changes)
    return pd.DataFrame(rows)


def test_split_gives_each_unit_its_parts_and_the_parent_its_mainland():
    units = boundaries.split_units(fake_countries(), fake_split()).set_index("iso")
    assert sorted(units.index) == ["GUF", "OTH", "PAR", "REU"]
    assert units.loc["PAR"].geometry.equals(box(0, 40, 10, 50))
    assert units.loc["GUF"].geometry.equals(box(-55, 2, -52, 5))
    assert units.loc["GUF", "name"] == "Guiana"


def test_a_part_inside_two_boxes_is_reported():
    split = fake_split(
        lon_min=[-56.0, -56.0], lon_max=[-51.0, -51.0], lat_min=[1.0, 1.0], lat_max=[6.0, 6.0]
    )
    problems = boundaries.find_split_problems(
        boundaries.assign_parts(fake_countries(), split), split
    )
    assert any("more than one box" in p for p in problems)


def test_a_box_that_catches_nothing_is_reported():
    split = fake_split(lon_min=[-56.0, 100.0], lon_max=[-51.0, 101.0])
    problems = boundaries.find_split_problems(
        boundaries.assign_parts(fake_countries(), split), split
    )
    assert any("no part" in p and "REU" in p for p in problems)


def test_a_box_over_the_mainland_is_reported():
    split = fake_split(
        lon_min=[-56.0, -1.0], lon_max=[-51.0, 11.0], lat_min=[1.0, 39.0], lat_max=[6.0, 51.0]
    )
    with pytest.raises(boundaries.BoundaryError, match="loses its largest part"):
        boundaries.split_units(fake_countries(), split)


def test_small_units_are_below_one_grid_cell():
    units = gpd.GeoDataFrame(
        {"iso": ["BIG", "TINY"], "name": ["Big", "Tiny"]},
        geometry=[box(0, 0, 5, 5), box(10, 0, 10.1, 0.1)],
        crs="EPSG:4326",
    )
    measures = boundaries.geometry_measures(units).set_index("iso")
    assert measures.loc["TINY", "small"]
    assert not measures.loc["BIG", "small"]
    assert measures.loc["BIG", "centroid_lon"] == pytest.approx(2.5, abs=0.01)


def test_match_report_lists_both_directions():
    units = fake_countries()
    report = boundaries.match_report(units, {"PAR", "XXX"})
    assert report == {"value_without_polygon": ["XXX"], "polygon_without_value": ["Other (OTH)"]}


@pytest.fixture(scope="module")
def real():
    if not paths.NATURAL_EARTH.exists():
        pytest.skip("Natural Earth file not present locally")
    countries = boundaries.read_countries(paths.NATURAL_EARTH)
    split = boundaries.read_split_parts(paths.NE_SPLIT_PARTS)
    return countries, split


def test_real_split_assigns_every_unit_once_and_keeps_mainlands(real):
    countries, split = real
    assignment = boundaries.assign_parts(countries, split)
    assert boundaries.find_split_problems(assignment, split) == []
    assert set(split["cckp_iso"]) <= set(assignment["unit"])
    assert (assignment["units"].map(len) <= 1).all()
    for parent in ["FRA", "NOR", "NLD", "NZL"]:
        parts = assignment[assignment["parent_adm0"] == parent]
        assert parts.loc[parts["area_deg2"].idxmax(), "unit"] == parent


def test_real_france_centroid_is_in_mainland_france(real):
    countries, split = real
    measures = boundaries.geometry_measures(boundaries.split_units(countries, split)).set_index(
        "iso"
    )
    lon, lat = measures.loc["FRA", ["centroid_lon", "centroid_lat"]]
    assert -5 < lon < 10 and 41 < lat < 51
