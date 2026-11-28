"""Assigning each EM-DAT event to an analysis group.

The groups follow EM-DAT's own subgroups rather than disaster types, so the choice
can be cited against the EM-DAT classification. Climate-related events are the ones
whose hazards temperature can plausibly affect. Geophysical events are the negative
control, because they are subject to the same improvements in reporting but warming
cannot cause them.
"""

from __future__ import annotations

import pandas as pd

# Biological and extra-terrestrial events keep groups of their own rather than being
# dropped, so totals still match the 2025 counts, which included them. The research
# questions use only the climate-related and geophysical groups.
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
    """Add the analysis group of each row next to its EM-DAT subgroup.

    Takes a table with a subgroup column and returns a copy with a group column inserted after it,
    mapped through SUBGROUP_GROUPS. A subgroup outside the mapping gets a missing group, which
    find_problems reports.
    """
    df = df.copy()
    group = df["subgroup"].map(SUBGROUP_GROUPS).astype("string")
    df.insert(df.columns.get_loc("subgroup") + 1, "group", group)
    return df


def find_problems(df: pd.DataFrame) -> list[str]:
    """Check the classified table.

    Takes a table with event_id, subgroup and group, and returns a list of problems, empty when it
    passes: rows whose subgroup is outside the mapping, and events whose rows disagree on the
    subgroup. Every check runs, as in emdat.find_problems.
    """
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
    """Return the classified table unchanged if find_problems finds nothing.

    Otherwise raise GroupValidationError listing every problem found.
    """
    problems = find_problems(df)
    if problems:
        raise GroupValidationError("Group checks failed:\n  - " + "\n  - ".join(problems))
    return df
