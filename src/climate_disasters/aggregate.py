"""Yearly and country-year counts of disasters by analysis group.

Each table is wide, with one column per measure and group, such as
n_events_climate_related or deaths_reported_total. The total covers all four groups,
as the 2025 analysis did.

Two counting units appear. n_rows counts country-events, which is what the 2025
analysis counted, and is kept in the global table so its numbers can be reproduced.
n_events counts distinct event_id, so a flood across three countries is one event.
The panels only use n_events, because merging codes can put two rows of one event
under the same key.

Missing deaths stay visible. deaths_reported sums the figures EM-DAT has, and
deaths_n_missing counts the rows it has none for, so a year whose deaths are all
unknown is not mistaken for a year with no deaths.
"""

from __future__ import annotations

import pandas as pd

from climate_disasters import countries, emdat, groups

TOTAL = "total"

# The modern-border panel starts after the Soviet Union, Yugoslavia and Czechoslovakia
# had all dissolved, so every unit in it has the same borders in every year.
MODERN_FIRST_YEAR = 1993

GLOBAL_MEASURES = ["n_rows", "n_events", "deaths_reported", "deaths_n_missing"]
PANEL_MEASURES = ["n_events", "deaths_reported", "deaths_n_missing"]


def _aggregate(
    df: pd.DataFrame, keys: list[str], index: pd.Index, measures: list[str]
) -> pd.DataFrame:
    """Measures by group and in total for every entry of index, with zeros where nothing happened.

    Zero is the true count for a year or country-year with no recorded event, so
    filling here does not hide a missing value. Unknown deaths are counted in
    deaths_n_missing instead.
    """
    both = pd.concat([df, df.assign(group=TOTAL)], ignore_index=True)
    both["deaths_missing"] = both["deaths"].isna()
    long = both.groupby([*keys, "group"]).agg(
        n_rows=("event_id", "size"),
        n_events=("event_id", "nunique"),
        deaths_reported=("deaths", "sum"),
        deaths_n_missing=("deaths_missing", "sum"),
    )
    columns = pd.MultiIndex.from_product([measures, [*groups.GROUPS, TOTAL]])
    wide = long[measures].unstack("group").reindex(index=index, columns=columns)
    wide = wide.fillna(0).astype("int64")
    wide.columns = [f"{measure}_{group}" for measure, group in wide.columns]
    return wide.reset_index()


def global_year(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per year from 1900 to 2021 with counts by group.

    Takes the classified events (event_id, year, group, deaths) and returns n_rows, n_events,
    deaths_reported and deaths_n_missing for each group and in total. Years with no recorded event
    appear with zeros. Assumes every year lies in that range, which emdat.validate checks.
    """
    years = pd.RangeIndex(emdat.FIRST_YEAR, emdat.LAST_YEAR + 1, name="year")
    return _aggregate(df, ["year"], years, GLOBAL_MEASURES)


def _panel(df: pd.DataFrame, key: str, first_year: int) -> pd.DataFrame:
    window = df[df["year"] >= first_year]
    units = sorted(window[key].unique())
    years = range(first_year, emdat.LAST_YEAR + 1)
    index = pd.MultiIndex.from_product([units, years], names=[key, "year"])
    return _aggregate(window, [key, "year"], index, PANEL_MEASURES)


def country_year_modern(df: pd.DataFrame) -> pd.DataFrame:
    """Return a balanced panel of iso_modern units by year, 1993 to 2021.

    Takes the classified, harmonised events and returns n_events, deaths_reported and
    deaths_n_missing by group and in total for every unit and year, zero where nothing was recorded.
    The units are the iso_modern codes with at least one event in that window, other than SUN, YUG
    and CSK. A country with no recorded event in the window is absent here, and step 04 widens the
    panel to every country in the covariate data.
    """
    kept = df[~df["iso_modern"].isin(countries.DISSOLVED_CODES)]
    return _panel(kept, "iso_modern", MODERN_FIRST_YEAR)


def country_year_stable(df: pd.DataFrame) -> pd.DataFrame:
    """Return a balanced panel of iso_stable units by year, 1900 to 2021.

    Takes the classified, harmonised events and returns the same measures as country_year_modern for
    every unit and year. The units are the iso_stable codes with at least one event in that window.
    A country with no recorded event is absent here, and step 04 widens the panel to every country
    in the covariate data.
    """
    return _panel(df, "iso_stable", emdat.FIRST_YEAR)


def group_totals(yearly: pd.DataFrame) -> pd.DataFrame:
    """Return each global measure summed over all years.

    Takes the table from global_year and returns one row per group and one for the total.
    """
    names = [*groups.GROUPS, TOTAL]
    return pd.DataFrame(
        {m: [int(yearly[f"{m}_{g}"].sum()) for g in names] for m in GLOBAL_MEASURES},
        index=pd.Index(names, name="group"),
    )


def summarise_panel(panel: pd.DataFrame, key: str) -> dict[str, int | float]:
    """Return the dimensions of a panel and how much of it is empty.

    Takes a panel from country_year_modern or country_year_stable and the name of its unit column,
    and returns the number of units, years and unit-years, and the share of unit-years with no
    recorded event.
    """
    return {
        "units": panel[key].nunique(),
        "years": panel["year"].nunique(),
        "unit_years": len(panel),
        "share_zero_unit_years": float((panel["n_events_total"] == 0).mean()),
    }
