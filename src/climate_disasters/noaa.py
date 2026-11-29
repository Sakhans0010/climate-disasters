"""Reading and validating the NOAA global temperature anomaly series.

The main file is NOAA NCEI's Climate at a Glance export of global land and ocean annual
anomalies, one row per year. The file does not state its baseline period, but NOAA's
Climate at a Glance site gives the anomalies relative to the 1901-2000 average, as
data/README.md records. Step 08 also reads the land-only series, exported in
the current Climate at a Glance layout: lines starting with # (title, units and base
period), then Year and "Departure from Average".
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = {"Year": "year", "Anomaly": "anomaly"}
LAND_COLUMNS = {"Year": "year", "Departure from Average": "anomaly"}


class NoaaValidationError(ValueError):
    """Raised when the anomaly series breaks an assumption later steps rely on."""


def read_raw(path: Path, columns: dict[str, str] = COLUMNS) -> pd.DataFrame:
    """Read a NOAA export and return its year and anomaly columns.

    columns maps the file's column names to year and anomaly. LAND_COLUMNS reads the
    land-only export, whose # header lines are skipped. The anomaly is a nullable float,
    and a value that is not a number becomes missing, which find_problems reports. Raises
    NoaaValidationError if an expected column is missing.
    """
    raw = pd.read_csv(path, comment="#")
    missing = sorted(set(columns) - set(raw.columns))
    if missing:
        raise NoaaValidationError(f"{path.name} is missing expected columns: {missing}")
    df = raw[list(columns)].rename(columns=columns)
    df["anomaly"] = pd.to_numeric(df["anomaly"], errors="coerce").astype("Float64")
    return df


def find_problems(df: pd.DataFrame) -> list[str]:
    """Check the anomaly series.

    Takes the table from read_raw and returns a list of problems, empty when it passes: missing or
    non-numeric anomalies, repeated years, and gaps between the first and last year. Every check
    runs, as in emdat.find_problems.
    """
    problems = []

    if df["anomaly"].isna().any():
        years = df.loc[df["anomaly"].isna(), "year"].tolist()
        problems.append(f"missing or non-numeric anomaly in years {years}")

    if df["year"].duplicated().any():
        problems.append(f"repeated years {sorted(df.loc[df['year'].duplicated(), 'year'])}")

    expected = set(range(df["year"].min(), df["year"].max() + 1))
    if set(df["year"]) != expected:
        problems.append(f"years missing from the series: {sorted(expected - set(df['year']))}")

    return problems


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Return the series unchanged if find_problems finds nothing.

    Otherwise raise NoaaValidationError listing every problem found.
    """
    problems = find_problems(df)
    if problems:
        raise NoaaValidationError("NOAA checks failed:\n  - " + "\n  - ".join(problems))
    return df


def summarise(df: pd.DataFrame) -> dict[str, int | float]:
    """Return the numbers worth logging about the NOAA series.

    Takes the validated series and returns its first and last year, its number of years, and its
    lowest and highest anomaly.
    """
    return {
        "first_year": int(df["year"].min()),
        "last_year": int(df["year"].max()),
        "years": len(df),
        "lowest_anomaly": float(df["anomaly"].min()),
        "highest_anomaly": float(df["anomaly"].max()),
    }
