"""Country boundaries from Natural Earth, matched to the CCKP country codes.

The file is Natural Earth 1:10m Admin 0 Countries. Its ISO_A3 column is -99 for
France, Norway and others, and ISO_A3_EH repeats codes such as FRA and AUS across
several rows, so units are matched on ADM0_A3, which is complete and unique, with a few
Natural Earth codes translated to ISO (ADM0_ALIASES).

Ten CCKP units have no polygon of their own because Natural Earth draws them inside a
parent: French Guiana and four other overseas departments inside France, Svalbard and
Jan Mayen inside Norway, and so on. data/reference/ne_split_parts.csv lists a box for
each. Parts of the parent whose centroid falls in a box become that unit's polygon and
the parent keeps the rest, so French Guiana is not drawn with mainland France's value.

Areas are measured in the Equal Earth projection, which preserves area. Centroids are
taken from each unit's largest polygon, so that overseas parts do not pull a country's
centroid into the sea, and are returned as longitude and latitude for great-circle
neighbours.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

EQUAL_EARTH = "EPSG:8857"

# Natural Earth's own codes for units that have an ISO code elsewhere.
ADM0_ALIASES = {"KOS": "XKX", "PSX": "PSE", "SDS": "SSD", "SAH": "ESH", "ALD": "ALA"}

# Left off the maps: no CCKP value, and in Equal Earth it would fill the bottom of the
# figure.
OFF_MAP = ["ATA"]

# CRU TS is gridded at 0.5 degrees, so a country smaller than one cell at its own
# latitude takes its temperature from a cell that is mostly sea or neighbour.
GRID_DEGREES = 0.5
EARTH_RADIUS_KM = 6371.0088

SPLIT_COLUMNS = [
    "cckp_iso",
    "name",
    "parent_adm0",
    "lon_min",
    "lon_max",
    "lat_min",
    "lat_max",
    "note",
]


class BoundaryError(ValueError):
    """Raised when the boundaries or the split table break an assumption of this step."""


def read_countries(path: Path) -> gpd.GeoDataFrame:
    """Read the zipped Natural Earth file and return name, ADM0_A3, iso and geometry.

    iso is ADM0_A3 with ADM0_ALIASES applied. Raises BoundaryError if ADM0_A3 is
    missing, incomplete or not unique, since the matching relies on all three.
    """
    raw = gpd.read_file(f"zip://{path}")
    codes = raw.get("ADM0_A3")
    if codes is None or not codes.astype(str).str.fullmatch(r"[A-Z]{3}").all():
        raise BoundaryError(f"{path.name}: ADM0_A3 missing or incomplete")
    if not codes.is_unique:
        raise BoundaryError(f"{path.name}: ADM0_A3 is not unique")
    return gpd.GeoDataFrame(
        {"name": raw["ADMIN"], "adm0": codes, "iso": codes.replace(ADM0_ALIASES)},
        geometry=raw.geometry,
        crs=raw.crs,
    )


def read_split_parts(path: Path) -> pd.DataFrame:
    """Read data/reference/ne_split_parts.csv, one row per box. A unit may have several."""
    table = pd.read_csv(path)
    missing = sorted(set(SPLIT_COLUMNS) - set(table.columns))
    if missing:
        raise BoundaryError(f"{path.name} is missing expected columns: {missing}")
    return table


def _parts(geometry) -> list[Polygon]:
    return list(geometry.geoms) if isinstance(geometry, MultiPolygon) else [geometry]


def assign_parts(countries: gpd.GeoDataFrame, split: pd.DataFrame) -> pd.DataFrame:
    """Return every polygon part of the split parents with the unit it is assigned to.

    One row per part of each parent named in split, with the part's centroid and the
    unit: the cckp_iso of the box containing the centroid, or the parent's own iso. A
    part inside two boxes is reported by find_split_problems, not silently resolved.
    """
    rows = []
    for parent in split["parent_adm0"].unique():
        match = countries[countries["adm0"] == parent]
        if match.empty:
            raise BoundaryError(f"split parent {parent} is not in the boundaries")
        boxes = split[split["parent_adm0"] == parent]
        for number, part in enumerate(_parts(match.geometry.iloc[0])):
            point = part.centroid
            inside = boxes[
                boxes["lon_min"].le(point.x)
                & boxes["lon_max"].ge(point.x)
                & boxes["lat_min"].le(point.y)
                & boxes["lat_max"].ge(point.y)
            ]["cckp_iso"].unique()
            rows.append(
                {
                    "parent_adm0": parent,
                    "parent_iso": match["iso"].iloc[0],
                    "part": number,
                    "lon": point.x,
                    "lat": point.y,
                    "area_deg2": part.area,
                    "units": list(inside),
                    "unit": inside[0] if len(inside) == 1 else match["iso"].iloc[0],
                    "geometry": part,
                }
            )
    return pd.DataFrame(rows)


def find_split_problems(assignment: pd.DataFrame, split: pd.DataFrame) -> list[str]:
    """Check a part assignment: every unit gets a part, none is assigned twice, mainlands stay.

    A parent's mainland is its largest part. It must stay with the parent unless every
    part of the parent is split out, as for Indian Ocean Territories.
    """
    problems = []
    twice = assignment[assignment["units"].map(len) > 1]
    if not twice.empty:
        problems.append(
            f"parts inside more than one box: {twice[['parent_adm0', 'part']].values.tolist()}"
        )
    empty = sorted(set(split["cckp_iso"]) - set(assignment["unit"]))
    if empty:
        problems.append(f"split units with no part: {empty}")
    for parent, parts in assignment.groupby("parent_adm0"):
        largest = parts.loc[parts["area_deg2"].idxmax()]
        kept = parts["unit"].eq(parts["parent_iso"])
        if kept.any() and largest["unit"] != largest["parent_iso"]:
            problems.append(f"{parent} loses its largest part to {largest['unit']}")
    return problems


def split_units(countries: gpd.GeoDataFrame, split: pd.DataFrame) -> gpd.GeoDataFrame:
    """Return the boundaries with the split units drawn as polygons of their own.

    Raises BoundaryError if find_split_problems finds anything. A parent left with no
    parts, such as Indian Ocean Territories, is dropped.
    """
    assignment = assign_parts(countries, split)
    problems = find_split_problems(assignment, split)
    if problems:
        raise BoundaryError("Split checks failed:\n  - " + "\n  - ".join(problems))
    rows = []
    for unit, parts in assignment.groupby("unit", sort=True):
        own = split.loc[split["cckp_iso"] == unit, "name"]
        parent = countries[countries["iso"] == unit]
        name = own.iloc[0] if not own.empty else parent["name"].iloc[0]
        rows.append(
            {
                "name": name,
                "adm0": unit,
                "iso": unit,
                "geometry": unary_union(list(parts["geometry"])),
            }
        )
    untouched = countries[~countries["adm0"].isin(split["parent_adm0"])]
    combined = pd.concat([untouched, gpd.GeoDataFrame(rows, crs=countries.crs)], ignore_index=True)
    return gpd.GeoDataFrame(combined, crs=countries.crs).sort_values("iso", ignore_index=True)


def geometry_measures(units: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return area, centroid and the small-country flag for each unit.

    Area is in km² in the Equal Earth projection. The centroid is that of the unit's
    largest polygon, computed in Equal Earth and returned as longitude and latitude. A
    unit is small when its area is less than one GRID_DEGREES cell at its centroid
    latitude, measured exactly on the sphere.
    """
    projected = units.to_crs(EQUAL_EARTH)
    largest = projected.geometry.apply(lambda g: max(_parts(g), key=lambda p: p.area))
    centroids = gpd.GeoSeries(largest.centroid, crs=EQUAL_EARTH).to_crs(units.crs)
    lat = centroids.y.to_numpy()
    half = np.radians(GRID_DEGREES / 2)
    cell_km2 = (
        EARTH_RADIUS_KM**2
        * np.radians(GRID_DEGREES)
        * (np.sin(np.radians(lat) + half) - np.sin(np.radians(lat) - half))
    )
    area = projected.geometry.area.to_numpy() / 1e6
    return pd.DataFrame(
        {
            "iso": units["iso"].to_numpy(),
            "area_km2": area,
            "centroid_lon": centroids.x.to_numpy(),
            "centroid_lat": lat,
            "cell_km2": cell_km2,
            "small": area < cell_km2,
        }
    )


def match_report(units: gpd.GeoDataFrame, codes: set[str]) -> dict[str, list[str]]:
    """Return the codes with a value but no polygon, and the polygons with no value, by name."""
    with_polygon = set(units["iso"])
    no_value = units[~units["iso"].isin(codes)]
    return {
        "value_without_polygon": sorted(codes - with_polygon),
        "polygon_without_value": sorted(f"{row.name} ({row.iso})" for row in no_value.itertuples()),
    }
