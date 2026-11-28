"""Reading and validating World Bank population (WDI indicator SP.POP.TOTL).

The bulk CSV has four lines of notes above the header and one column per year. Its
companion metadata file gives each code a Region, and codes with an empty Region are
aggregates such as WLD or HIC. Some codes in the data file, such as INX ("Not
classified"), are missing from the metadata altogether.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HEADER_ROWS = 4
ISO_FORMAT = r"[A-Z]{3}"


class PopulationValidationError(ValueError):
    """Raised when the population table breaks an assumption later steps rely on."""


def read_raw(data_path: Path, metadata_path: Path) -> pd.DataFrame:
    """Read the population data and metadata into one row per code and year.

    Returns the population as read and the Region the metadata gives each code, missing where it
    gives none or does not list the code. Raises PopulationValidationError if Country Code or Region
    is missing.
    """
    data = pd.read_csv(data_path, skiprows=HEADER_ROWS)
    metadata = pd.read_csv(metadata_path)
    for name, table, needed in [
        (data_path.name, data, {"Country Code"}),
        (metadata_path.name, metadata, {"Country Code", "Region"}),
    ]:
        missing = sorted(needed - set(table.columns))
        if missing:
            raise PopulationValidationError(f"{name} is missing expected columns: {missing}")

    # Every line of the World Bank file ends with a comma, which pandas reads as an extra
    # empty column. Keeping only the year columns leaves it out.
    years = [c for c in data.columns if c.isdigit()]
    long = data.melt(
        id_vars="Country Code", value_vars=years, var_name="year", value_name="population"
    )
    long = long.merge(
        metadata[["Country Code", "Region"]], on="Country Code", how="left", validate="many_to_one"
    )
    return long.rename(columns={"Country Code": "iso", "Region": "region"})


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep only the codes the metadata lists with a Region.

    Takes the table from read_raw and returns iso, year, population as a nullable integer and
    region, sorted by code and year. This drops aggregates such as WLD and unlisted codes such as
    INX. Missing values stay missing.
    """
    df = raw[raw["region"].notna()].copy()
    df["iso"] = df["iso"].astype("string")
    df["region"] = df["region"].astype("string")
    df["year"] = df["year"].astype("int64")
    # The file stores population as floats such as 54922.0, but every value present is a
    # whole number, so the integer type loses nothing and a fractional value would fail here.
    df["population"] = df["population"].astype("Int64")
    return df[["iso", "year", "population", "region"]].sort_values(
        ["iso", "year"], ignore_index=True
    )


def find_problems(df: pd.DataFrame) -> list[str]:
    """Check the tidy population table.

    Returns a list of problems, empty when the table passes: rows without a Region, codes that are
    not ISO3-shaped, repeated country-years and negative population. Every check runs, as in
    emdat.find_problems.
    """
    problems = []

    if df["region"].isna().any():
        codes = sorted(df.loc[df["region"].isna(), "iso"].unique())
        problems.append(f"aggregates or unlisted codes still present: {codes}")

    bad_iso = ~df["iso"].str.fullmatch(ISO_FORMAT)
    if bad_iso.any():
        problems.append(
            f"codes that are not ISO3-shaped: {sorted(df.loc[bad_iso, 'iso'].unique())}"
        )

    if df.duplicated(["iso", "year"]).any():
        problems.append(f"{df.duplicated(['iso', 'year']).sum()} repeated country-years")

    negative = (df["population"] < 0).fillna(False)
    if negative.any():
        problems.append(f"negative population for {sorted(df.loc[negative, 'iso'].unique())}")

    return problems


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Return the table unchanged if find_problems finds nothing.

    Otherwise raise PopulationValidationError listing every problem found.
    """
    problems = find_problems(df)
    if problems:
        raise PopulationValidationError("Population checks failed:\n  - " + "\n  - ".join(problems))
    return df


def summarise(df: pd.DataFrame) -> dict[str, int]:
    """Return the numbers worth logging about the population file.

    Takes the validated table and returns the number of countries, the first and last year with a
    value, and the number of missing country-years.
    """
    with_values = df[df["population"].notna()]
    return {
        "countries": df["iso"].nunique(),
        "first_year": int(with_values["year"].min()),
        "last_year": int(with_values["year"].max()),
        "missing_country_years": int(df["population"].isna().sum()),
    }
