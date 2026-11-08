"""Reading and validating CCKP country temperatures, and computing country anomalies.

The file is the World Bank Climate Change Knowledge Portal's CRU TS 4.10 annual mean
near-surface air temperature (tas) by country, 1901-2025, saved from its API as JSON:
{"metadata": {...}, "data": {"ABW": {"1901-07": 28.22, ...}, ...}}. The label "YYYY-07"
holds the annual value for year YYYY.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# CCKP codes Kosovo as KSV, while the World Bank population data uses XKX. Reading one
# as the other lets Kosovo be matched, and then excluded on purpose in
# data/reference/sample_exclusions.csv rather than dropped by a code mismatch.
CODE_ALIASES = {"KSV": "XKX"}

# Each country's anomaly is measured against its own early-century climate, the
# earliest thirty years the series covers.
BASELINE_YEARS = (1901, 1930)

COVERAGE_YEARS = (1901, 2021)

ISO_FORMAT = r"[A-Z]{3}"
LABEL_FORMAT = r"(\d{4})-07"


class CckpValidationError(ValueError):
    """Raised when the CCKP file breaks an assumption later steps rely on."""


def read_raw(path: Path) -> pd.DataFrame:
    """One row per code and label, with the value exactly as it appears in the file."""
    payload = json.loads(path.read_text())
    if not isinstance(payload.get("data"), dict):
        raise CckpValidationError(f"{path.name} has no 'data' object of countries")
    rows = [
        (code, label, value)
        for code, series in payload["data"].items()
        for label, value in series.items()
    ]
    df = pd.DataFrame(rows, columns=["code", "label", "value"])
    df["code"] = df["code"].astype("string")
    df["label"] = df["label"].astype("string")
    return df


def find_problems(raw: pd.DataFrame) -> list[str]:
    """Check the raw table before any value is converted. Every check runs."""
    problems = []

    bad_code = ~raw["code"].str.fullmatch(ISO_FORMAT)
    if bad_code.any():
        problems.append(
            f"codes that are not ISO3-shaped: {sorted(raw.loc[bad_code, 'code'].unique())}"
        )

    bad_label = ~raw["label"].str.fullmatch(LABEL_FORMAT)
    if bad_label.any():
        examples = raw.loc[bad_label, "label"].unique()[:5].tolist()
        problems.append(f"{bad_label.sum()} labels not of the form YYYY-07, e.g. {examples}")

    # JSON null is a missing value and stays missing; anything else must be a number.
    numeric = raw["value"].map(
        lambda v: v is None or (isinstance(v, int | float) and not isinstance(v, bool))
    )
    if not numeric.all():
        problems.append(
            f"{(~numeric).sum()} non-numeric values, "
            f"e.g. in {raw.loc[~numeric, 'code'].unique()[:5].tolist()}"
        )

    aliased = raw["code"].replace(CODE_ALIASES)
    duplicated = pd.DataFrame({"code": aliased, "label": raw["label"]}).duplicated(keep=False)
    if duplicated.any():
        problems.append(
            f"repeated country-years after aliasing: {sorted(aliased[duplicated].unique())}"
        )

    return problems


def validate(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the raw table unchanged if it passes every check, otherwise raise with the list."""
    problems = find_problems(raw)
    if problems:
        raise CckpValidationError("CCKP checks failed:\n  - " + "\n  - ".join(problems))
    return raw


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per country and year, with tas in degrees Celsius and its anomaly."""
    df = pd.DataFrame(
        {
            "iso": raw["code"].replace(CODE_ALIASES),
            "year": raw["label"].str.extract(LABEL_FORMAT, expand=False).astype("int64"),
            "tas": pd.to_numeric(raw["value"]).astype("Float64"),
        }
    )
    df = df.sort_values(["iso", "year"], ignore_index=True)
    df["tas_anomaly"] = df["tas"] - df["iso"].map(baseline_means(df))
    return df


def baseline_means(df: pd.DataFrame) -> pd.Series:
    """Each country's mean tas over BASELINE_YEARS.

    A country missing any baseline year gets no baseline, and so no anomaly, because a
    mean over fewer years would shift its anomalies by an amount that depends on which
    years happen to be missing. No values are interpolated.
    """
    first, last = BASELINE_YEARS
    in_baseline = df[df["year"].between(first, last)]
    stats = in_baseline.groupby("iso")["tas"].agg(["mean", "count"])
    return stats["mean"].where(stats["count"] == last - first + 1)


def coverage_gaps(df: pd.DataFrame) -> dict[str, int]:
    """Countries missing tas in any year of COVERAGE_YEARS, with how many years they miss.

    These are reported, not dropped, so the panel shows them as country-years without
    temperature.
    """
    first, last = COVERAGE_YEARS
    window = df[df["year"].between(first, last)]
    present = window[window["tas"].notna()].groupby("iso")["year"].nunique()
    present = present.reindex(sorted(df["iso"].unique()), fill_value=0)
    missing = (last - first + 1) - present
    return {str(code): int(n) for code, n in missing[missing > 0].items()}


def summarise(df: pd.DataFrame) -> dict[str, int]:
    """The handful of numbers worth logging every time the step runs."""
    with_values = df[df["tas"].notna()]
    return {
        "countries": df["iso"].nunique(),
        "countries_with_values": with_values["iso"].nunique(),
        "first_year": int(with_values["year"].min()),
        "last_year": int(with_values["year"].max()),
        "countries_with_gaps_1901_2021": len(coverage_gaps(df)),
        "countries_without_baseline": int(
            baseline_means(df).reindex(df["iso"].unique()).isna().sum()
        ),
    }
