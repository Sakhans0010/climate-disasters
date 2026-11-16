"""Reading, tidying and validating the EM-DAT disaster export.

The file comes from the Kaggle dataset "ALL Natural Disasters 1900-2021 / EOSDIS"
(user brsdincer), which is an export of EM-DAT, the Emergency Events Database
maintained by CRED at UCLouvain. Each row is one country affected by one event,
identified by EM-DAT's DisNo (year-sequence-ISO).

Nothing here decides how countries or disaster types are grouped. That happens in
later steps, so that every analytical choice can be read and tested on its own.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Raw column name -> name used throughout the project.
COLUMNS = {
    "Year": "year",
    "Seq": "seq",
    "ISO": "iso_emdat",
    "Country": "country_emdat",
    "Region": "region",
    "Continent": "continent",
    "Disaster Subgroup": "subgroup",
    "Disaster Type": "disaster_type",
    "Disaster Subtype": "disaster_subtype",
    "Start Year": "start_year",
    "Total Deaths": "deaths",
    "Total Affected": "affected",
}

KNOWN_SUBGROUPS = {
    "Hydrological",
    "Meteorological",
    "Climatological",
    "Geophysical",
    "Biological",
    "Extra-terrestrial",
}

FIRST_YEAR, LAST_YEAR = 1900, 2021

# Types of the columns in the saved step 01 table that pandas would otherwise guess.
# Left to guess, a count column with blanks comes back as float, and 1250000 is then
# written out by the next step as 1250000.0.
EVENT_DTYPES = {
    "disno": "string",
    "event_id": "string",
    "iso_emdat": "string",
    "country_emdat": "string",
    "region": "string",
    "continent": "string",
    "subgroup": "string",
    "disaster_type": "string",
    "disaster_subtype": "string",
    "start_year": "Int64",
    "deaths": "Int64",
    "affected": "Int64",
}


class EmdatValidationError(ValueError):
    """Raised when the export breaks an assumption the rest of the pipeline relies on."""


def read_raw(path: Path) -> pd.DataFrame:
    """Read the raw EM-DAT export and return it with its original column names.

    Raises EmdatValidationError if any column in COLUMNS is missing, so a renamed or dropped column
    fails here rather than later. No values are changed.
    """
    raw = pd.read_csv(path, low_memory=False)
    missing = sorted(set(COLUMNS) - set(raw.columns))
    if missing:
        raise EmdatValidationError(f"{path.name} is missing expected columns: {missing}")
    return raw


def read_events(path: Path) -> pd.DataFrame:
    """Read the table step 01 saved at path, with the types it was written with.

    EVENT_DTYPES makes blank deaths come back as missing integers rather than floats. Assumes the
    file was written by step 01.
    """
    return pd.read_csv(path, dtype=EVENT_DTYPES)


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per country-event with project names, types and identifiers.

    Takes the export as read by read_raw. Keeps the columns in COLUMNS under their project names,
    strips text, stores deaths and affected as nullable integers, and adds disno and event_id as the
    first columns. Missing deaths and affected stay missing. Assumes year and seq are present in
    every row.
    """
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)

    text_cols = [
        "iso_emdat",
        "country_emdat",
        "region",
        "continent",
        "subgroup",
        "disaster_type",
        "disaster_subtype",
    ]
    # The export writes two category names with a trailing space, "Extreme temperature "
    # in all 603 of its cells and "Pyroclastic flow " in both of its cells, so every text
    # column is stripped before any later step matches values by name.
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip()

    df["year"] = df["year"].astype("int64")
    df["seq"] = df["seq"].astype("int64")
    df["start_year"] = pd.to_numeric(df["start_year"], errors="coerce").astype("Int64")

    # Deaths and affected stay as nullable integers. A blank cell means EM-DAT has no
    # figure, which is not the same as zero; the 2025 version of this analysis summed
    # blanks as zeros, and that is exactly what this keeps from happening again.
    df["deaths"] = pd.to_numeric(df["deaths"], errors="coerce").astype("Int64")
    df["affected"] = pd.to_numeric(df["affected"], errors="coerce").astype("Int64")

    seq = df["seq"].astype("string").str.zfill(4)
    df["disno"] = df["year"].astype("string") + "-" + seq + "-" + df["iso_emdat"]

    # One physical event that hits several countries keeps the same year and sequence
    # number across its rows. event_id lets later steps count it once instead of once
    # per country.
    df["event_id"] = df["year"].astype("string") + "-" + seq

    first = ["disno", "event_id", "year", "seq", "iso_emdat", "country_emdat"]
    return df[first + [c for c in df.columns if c not in first]]


def find_problems(df: pd.DataFrame) -> list[str]:
    """Check the tidy table against the assumptions later steps make.

    Returns a list of problem descriptions, empty when the table passes. Every check runs, so a
    broken file reports all of its problems at once rather than one per run.
    """
    problems = []

    out_of_range = ~df["year"].between(FIRST_YEAR, LAST_YEAR)
    if out_of_range.any():
        problems.append(f"{out_of_range.sum()} rows with year outside {FIRST_YEAR}-{LAST_YEAR}")

    if (df["seq"] < 1).any():
        problems.append(f"{(df['seq'] < 1).sum()} rows with a non-positive sequence number")

    bad_iso = ~df["iso_emdat"].fillna("").str.fullmatch(r"[A-Z]{3}")
    if bad_iso.any():
        problems.append(f"{bad_iso.sum()} rows without a three-letter ISO code")

    duplicated = df["disno"].duplicated(keep=False)
    if duplicated.any():
        examples = df.loc[duplicated, "disno"].unique()[:5].tolist()
        problems.append(f"{duplicated.sum()} rows share a DisNo, e.g. {examples}")

    unknown = set(df["subgroup"].dropna()) - KNOWN_SUBGROUPS
    if unknown or df["subgroup"].isna().any():
        problems.append(f"unknown or missing disaster subgroups: {sorted(unknown)}")

    for col in ["deaths", "affected"]:
        negative = (df[col] < 0).fillna(False)
        if negative.any():
            problems.append(f"{negative.sum()} rows with negative {col}")

    return problems


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Return the tidy table unchanged if find_problems finds nothing.

    Otherwise raise EmdatValidationError listing every problem found.
    """
    problems = find_problems(df)
    if problems:
        raise EmdatValidationError("EM-DAT checks failed:\n  - " + "\n  - ".join(problems))
    return df


def summarise(df: pd.DataFrame) -> dict[str, int]:
    """Return the counts worth logging every time step 01 runs.

    Takes the tidy table and returns its number of rows, distinct events, multi-country events,
    country codes, rows without a death count, and rows whose start year differs from the year in
    the DisNo.
    """
    return {
        "country_event_rows": len(df),
        "physical_events": df["event_id"].nunique(),
        "multi_country_events": int((df.groupby("event_id").size() > 1).sum()),
        "countries_and_territories": df["iso_emdat"].nunique(),
        "rows_without_death_count": int(df["deaths"].isna().sum()),
        "rows_where_start_year_differs": int((df["start_year"] != df["year"]).fillna(False).sum()),
    }
