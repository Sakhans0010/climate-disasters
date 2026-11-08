"""Joining disaster counts to temperature and population for the analysis tables.

global_analysis adds the NOAA global anomaly to the yearly counts. country_year_analysis
widens the modern-border panel from step 03, which only holds codes with at least one
recorded event, to every country with both CCKP temperature and World Bank population,
so a country with no recorded disaster appears with zero counts rather than not at all.

The stable panel (iso_stable, 1900-2021) gets no temperature in this step. Its groups
such as G_SUN stand for several modern countries, and combining their temperatures
needs a weighting decision, by area or by population, that has not been made.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from climate_disasters import aggregate, emdat

# The NOAA series starts in 1901, so the global table does too.
GLOBAL_FIRST_YEAR = 1901

PANEL_YEARS = (aggregate.MODERN_FIRST_YEAR, emdat.LAST_YEAR)

FLAGS = ["in_emdat", "has_temperature", "has_population", "in_analysis_sample"]


class AnalysisValidationError(ValueError):
    """Raised when an analysis table or its exclusion list breaks a rule of this step."""


def global_analysis(yearly: pd.DataFrame, noaa: pd.DataFrame) -> pd.DataFrame:
    """The step 03 yearly counts from 1901 to 2021, with the NOAA anomaly as noaa_anomaly."""
    window = yearly[yearly["year"].between(GLOBAL_FIRST_YEAR, emdat.LAST_YEAR)]
    anomaly = noaa.rename(columns={"anomaly": "noaa_anomaly"})
    table = window.merge(anomaly, on="year", how="left", validate="one_to_one")
    missing = table["noaa_anomaly"].isna()
    if missing.any():
        raise AnalysisValidationError(
            f"no NOAA anomaly for years {table.loc[missing, 'year'].tolist()}"
        )
    return table[
        ["year", "noaa_anomaly", *[c for c in table.columns if c not in ("year", "noaa_anomaly")]]
    ]


def _in_window(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["year"].between(*PANEL_YEARS)]


def _codes_with(df: pd.DataFrame, column: str) -> set[str]:
    window = _in_window(df)
    return set(window.loc[window[column].notna(), "iso"])


def panel_units(modern: pd.DataFrame, tas: pd.DataFrame, pop: pd.DataFrame) -> list[str]:
    """Every EM-DAT modern unit plus every country with both temperature and population."""
    both = _codes_with(tas, "tas") & _codes_with(pop, "population")
    return sorted(set(modern["iso_modern"]) | both)


def match_report(
    modern: pd.DataFrame, tas: pd.DataFrame, pop: pd.DataFrame
) -> dict[str, list[str]]:
    """Codes that fail to match, in each direction, over the panel years."""
    emdat_units = set(modern["iso_modern"])
    with_tas = _codes_with(tas, "tas")
    with_pop = _codes_with(pop, "population")
    return {
        "emdat_without_temperature": sorted(emdat_units - with_tas),
        "emdat_without_population": sorted(emdat_units - with_pop),
        "added_with_zero_counts": sorted((with_tas & with_pop) - emdat_units),
        "temperature_only": sorted(with_tas - with_pop - emdat_units),
        "population_only": sorted(with_pop - with_tas - emdat_units),
    }


def read_exclusions(path: Path) -> pd.DataFrame:
    """Read the sample exclusions table and fail early if a column is missing."""
    exclusions = pd.read_csv(path, dtype="string")
    missing = sorted({"iso", "reason"} - set(exclusions.columns))
    if missing:
        raise AnalysisValidationError(f"{path.name} is missing expected columns: {missing}")
    return exclusions


def find_exclusion_problems(exclusions: pd.DataFrame, units: list[str]) -> list[str]:
    """Check the exclusions. A code that is not a panel unit would exclude nothing, silently."""
    problems = []
    duplicated = exclusions["iso"].duplicated(keep=False)
    if duplicated.any():
        problems.append(
            f"repeated exclusions for {sorted(exclusions.loc[duplicated, 'iso'].unique())}"
        )
    blank = exclusions["reason"].fillna("").str.strip() == ""
    if blank.any():
        problems.append(f"exclusions without a reason: {exclusions.loc[blank, 'iso'].tolist()}")
    unknown = sorted(set(exclusions["iso"].dropna()) - set(units))
    if unknown:
        problems.append(f"excluded codes that are not panel units: {unknown}")
    return problems


def validate_exclusions(exclusions: pd.DataFrame, units: list[str]) -> pd.DataFrame:
    """Return the exclusions unchanged if they pass every check, otherwise raise with the list."""
    problems = find_exclusion_problems(exclusions, units)
    if problems:
        raise AnalysisValidationError("Exclusion checks failed:\n  - " + "\n  - ".join(problems))
    return exclusions


def country_year_analysis(
    modern: pd.DataFrame, tas: pd.DataFrame, pop: pd.DataFrame, exclusions: pd.DataFrame
) -> pd.DataFrame:
    """The modern panel, 1993-2021, widened to every country with both covariates.

    Counts for the added countries are filled with zero, which is what EM-DAT records
    for them. in_emdat is true for codes with at least one event in the panel years
    and is information only. has_temperature and has_population are set per
    country-year. in_analysis_sample needs both covariates and the code not listed in
    sample_exclusions.csv; exclusion_reason says why a row is outside the sample.
    """
    units = panel_units(modern, tas, pop)
    index = pd.MultiIndex.from_product(
        [units, range(PANEL_YEARS[0], PANEL_YEARS[1] + 1)], names=["iso_modern", "year"]
    )
    counts = modern.set_index(["iso_modern", "year"])
    df = counts.reindex(index).fillna(0).astype("int64").reset_index()

    covariates = [
        _in_window(tas)[["iso", "year", "tas", "tas_anomaly"]],
        _in_window(pop)[["iso", "year", "population"]],
    ]
    for table in covariates:
        df = df.merge(
            table.rename(columns={"iso": "iso_modern"}),
            on=["iso_modern", "year"],
            how="left",
            validate="one_to_one",
        )

    df["in_emdat"] = df["iso_modern"].isin(set(modern["iso_modern"]))
    df["has_temperature"] = df["tas"].notna()
    df["has_population"] = df["population"].notna()

    reason = pd.Series("", index=df.index, dtype="string")
    reason[~df["has_temperature"] & ~df["has_population"]] = "no temperature or population"
    reason[~df["has_temperature"] & df["has_population"]] = "no temperature"
    reason[df["has_temperature"] & ~df["has_population"]] = "no population"
    listed = df["iso_modern"].map(exclusions.set_index("iso")["reason"])
    df["exclusion_reason"] = reason.mask((reason == "") & listed.notna(), listed)
    df["in_analysis_sample"] = df["exclusion_reason"] == ""

    count_columns = [c for c in modern.columns if c not in ("iso_modern", "year")]
    first = ["iso_modern", "year", *FLAGS, "exclusion_reason", "tas", "tas_anomaly", "population"]
    return df[first + count_columns]


def summarise_sample(table: pd.DataFrame) -> dict[str, int]:
    """Dimensions of the country-year table and of its analysis sample."""
    sample = table[table["in_analysis_sample"]]
    return {
        "units": table["iso_modern"].nunique(),
        "country_years": len(table),
        "sample_units": sample["iso_modern"].nunique(),
        "sample_country_years": len(sample),
        "sample_units_in_emdat": sample.loc[sample["in_emdat"], "iso_modern"].nunique(),
        "sample_units_zero_filled": sample.loc[~sample["in_emdat"], "iso_modern"].nunique(),
        "country_events_outside_sample": int(
            table.loc[~table["in_analysis_sample"], "n_events_total"].sum()
        ),
    }
