"""Assigning each EM-DAT event to an analysis group.

The groups follow EM-DAT's own subgroups rather than disaster types, so the choice
can be cited against the EM-DAT classification. Climate-related events are the ones
whose hazards temperature can plausibly affect. Geophysical events are the negative
control: they are subject to the same improvements in reporting, but warming cannot
cause them.
"""

from __future__ import annotations

import pandas as pd

SUBGROUP_GROUPS = {
    "Hydrological": "climate_related",
    "Meteorological": "climate_related",
    "Climatological": "climate_related",
    "Geophysical": "geophysical",
    "Biological": "biological",
    "Extra-terrestrial": "other",
}

GROUPS = ["climate_related", "geophysical", "biological", "other"]


class GroupValidationError(ValueError):
    """Raised when an event cannot be placed in exactly one analysis group."""


def classify(df: pd.DataFrame) -> pd.DataFrame:
    """Add the analysis group of each row, next to its EM-DAT subgroup."""
    df = df.copy()
    group = df["subgroup"].map(SUBGROUP_GROUPS).astype("string")
    df.insert(df.columns.get_loc("subgroup") + 1, "group", group)
    return df


def find_problems(df: pd.DataFrame) -> list[str]:
    """Check the classified table. Every check runs, as in emdat.find_problems."""
    problems = []

    unmapped = df["group"].isna()
    if unmapped.any():
        subgroups = sorted(df.loc[unmapped, "subgroup"].fillna("<missing>").unique())
        problems.append(f"{unmapped.sum()} rows with a subgroup outside the mapping: {subgroups}")

    # Counting an event once per group only works if all its rows agree on the subgroup.
    per_event = df.groupby("event_id")["subgroup"].nunique()
    mixed = per_event[per_event > 1]
    if not mixed.empty:
        problems.append(
            f"{len(mixed)} events with more than one subgroup, e.g. {mixed.index[:5].tolist()}"
        )

    return problems


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Return the table unchanged if it passes every check, otherwise raise with the full list."""
    problems = find_problems(df)
    if problems:
        raise GroupValidationError("Group checks failed:\n  - " + "\n  - ".join(problems))
    return df
