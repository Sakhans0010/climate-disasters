"""Reading and validating the NOAA global temperature anomaly series.

The file is NOAA NCEI's Climate at a Glance export of global land and ocean annual
anomalies, one row per year. It does not state its baseline period, which data/README.md
records as still to be confirmed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = {"Year": "year", "Anomaly": "anomaly"}


class NoaaValidationError(ValueError):
    """Raised when the anomaly series breaks an assumption later steps rely on."""


def read_raw(path: Path) -> pd.DataFrame:
    """Read the export, give it project column names, and fail early if a column is missing."""
    raw = pd.read_csv(path)
    missing = sorted(set(COLUMNS) - set(raw.columns))
    if missing:
        raise NoaaValidationError(f"{path.name} is missing expected columns: {missing}")
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)
    df["anomaly"] = pd.to_numeric(df["anomaly"], errors="coerce").astype("Float64")
    return df


def find_problems(df: pd.DataFrame) -> list[str]:
    """Check the series. Every check runs, as in emdat.find_problems."""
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
    """Return the series unchanged if it passes every check, otherwise raise with the full list."""
    problems = find_problems(df)
    if problems:
        raise NoaaValidationError("NOAA checks failed:\n  - " + "\n  - ".join(problems))
    return df


def summarise(df: pd.DataFrame) -> dict[str, int | float]:
    """The handful of numbers worth logging every time the step runs."""
    return {
        "first_year": int(df["year"].min()),
        "last_year": int(df["year"].max()),
        "years": len(df),
        "lowest_anomaly": float(df["anomaly"].min()),
        "highest_anomaly": float(df["anomaly"].max()),
    }
