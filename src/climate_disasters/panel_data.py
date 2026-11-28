"""The country-year table for the step 09 panel models.

The sample is step 04's analysis sample on the modern key, 1993-2021. This module adds
what the models need beyond step 04's columns: log population, last year's temperature
and log precipitation from CCKP, and counts of floods and storms from the step 02 events
file. Every added value must be present for every sample country-year, and build raises
listing every gap rather than dropping rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

YEARS = (1993, 2021)

GROUP_OUTCOMES = {
    "climate_related": "n_events_climate_related",
    "geophysical": "n_events_geophysical",
}

# Floods and storms are the two most frequent climate-related types. They are modelled
# separately as an exploratory check, counted as distinct events like the groups.
TYPE_OUTCOMES = {"flood": "Flood", "storm": "Storm"}

# The robustness check leaves out the units with the most climate-related events, so that
# no single heavily recorded country drives the estimate.
TOP_UNITS = 5


# CRU TS falls back on climatology where no station is near, which freezes a value from
# one year to the next. Values are stored to 0.01, so one repeat can be chance. Three or
# more identical years in a row are treated as a long run, which chance cannot explain.
LONG_RUN = 3


class PanelDataError(ValueError):
    """Raised when the panel table breaks an assumption the models rely on."""


def read_sample(analysis: pd.DataFrame) -> pd.DataFrame:
    """Return step 04's analysis sample with the columns the models use.

    Takes country_year_analysis.csv and returns iso, year, in_emdat (false for units
    step 04 added with zero counts), tas, population, log_population and one count per
    group in GROUP_OUTCOMES, for the rows in the analysis sample.
    """
    sample = analysis[analysis["in_analysis_sample"]]
    return pd.DataFrame(
        {
            "iso": sample["iso_modern"],
            "year": sample["year"],
            "in_emdat": sample["in_emdat"].astype(bool),
            "tas": sample["tas"],
            "population": sample["population"],
            "log_population": np.log(sample["population"]),
            **{f"n_{group}": sample[column] for group, column in GROUP_OUTCOMES.items()},
        }
    ).reset_index(drop=True)


def lagged(values: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return iso, year and column_lag1, the value of column in the previous calendar year.

    Takes a table with iso, year and column. The lag comes from the full series, so the
    first sample year still has one. A missing previous year gives a missing lag.
    """
    shifted = values[["iso", "year", column]].assign(year=values["year"] + 1)
    return shifted.rename(columns={column: f"{column}_lag1"})


def type_counts(events: pd.DataFrame, types: dict[str, str]) -> pd.DataFrame:
    """Return distinct events of each disaster type per modern country and year.

    Takes the step 02 harmonised events (event_id, year, iso_modern, disaster_type) and a
    map from a short name to an EM-DAT disaster type. Returns iso, year and n_<name> for
    every country-year with at least one such event. An event whose rows disagree on its
    type would be counted twice, so that raises.
    """
    per_event = events.groupby("event_id")["disaster_type"].nunique()
    if (per_event > 1).any():
        raise PanelDataError(
            f"events with more than one disaster type: {sorted(per_event.index[per_event > 1])}"
        )
    counts = []
    for name, disaster_type in types.items():
        chosen = events[events["disaster_type"] == disaster_type]
        counts.append(
            chosen.groupby(["iso_modern", "year"])["event_id"].nunique().rename(f"n_{name}")
        )
    table = pd.concat(counts, axis=1).reset_index().rename(columns={"iso_modern": "iso"})
    return table


def build(
    sample: pd.DataFrame,
    tas: pd.DataFrame,
    precipitation: pd.DataFrame,
    types: pd.DataFrame,
) -> pd.DataFrame:
    """Return the panel: the sample with lagged temperature, log precipitation and type counts.

    Takes read_sample's table, CCKP temperature and precipitation (iso, year, tas or pr)
    and type_counts' table. A sample country-year without a flood or storm has none
    recorded, so its count is 0, as step 04 counts it for the groups. Raises
    PanelDataError listing every problem: CCKP temperature that disagrees with step 04's,
    missing lags or precipitation, and precipitation that is not positive.
    """
    panel = sample.merge(
        tas.rename(columns={"tas": "tas_cckp"}), on=["iso", "year"], how="left", validate="1:1"
    )
    panel = panel.merge(lagged(tas, "tas"), on=["iso", "year"], how="left", validate="1:1")
    panel = panel.merge(precipitation, on=["iso", "year"], how="left", validate="1:1")
    panel = panel.merge(types, on=["iso", "year"], how="left", validate="1:1")
    count_columns = [f"n_{name}" for name in TYPE_OUTCOMES]
    panel[count_columns] = panel[count_columns].fillna(0).astype("int64")

    problems = []
    disagree = (panel["tas_cckp"] - panel["tas"]).abs() > 1e-9
    if disagree.any():
        problems.append(f"{disagree.sum()} country-years where CCKP tas differs from step 04")
    for column in ["tas_lag1", "pr"]:
        missing = panel[column].isna()
        if missing.any():
            problems.append(
                f"{missing.sum()} country-years without {column}: "
                f"{sorted(panel.loc[missing, 'iso'].unique())}"
            )
    if (panel["pr"] <= 0).any():
        problems.append(
            f"precipitation not positive in {sorted(panel.loc[panel['pr'] <= 0, 'iso'].unique())}"
        )
    if problems:
        raise PanelDataError("Panel checks failed:\n  - " + "\n  - ".join(problems))

    panel = panel.drop(columns="tas_cckp")
    panel["tas_lag1"] = panel["tas_lag1"].astype(float)
    panel["log_pr"] = np.log(panel["pr"].astype(float))
    return panel.sort_values(["year", "iso"], ignore_index=True)


def top_units(panel: pd.DataFrame, n: int = TOP_UNITS) -> list[str]:
    """Return the n units with the most climate-related events over the panel years."""
    totals = panel.groupby("iso")["n_climate_related"].sum()
    return list(totals.sort_values(ascending=False, kind="stable").index[:n])


def within_sd(panel: pd.DataFrame, column: str = "tas", two_way: bool = True) -> float:
    """Return the standard deviation of column after removing country means, and year means.

    With two_way, the residual from regressing column on country and year dummies, which
    is the variation the fixed-effects models use. Without it, deviations from each
    country's mean only.
    """
    values = panel[column].astype(float)
    if not two_way:
        return float((values - values.groupby(panel["iso"]).transform("mean")).std())
    return float(two_way_residual(panel, column).std())


def two_way_residual(panel: pd.DataFrame, column: str) -> pd.Series:
    """Return column minus its fit on country and year dummies."""
    values = panel[column].astype(float)
    dummies = pd.get_dummies(panel[["iso", "year"]].astype(str), drop_first=True, dtype=float)
    design = np.column_stack([np.ones(len(panel)), dummies.to_numpy()])
    coefs, *_ = np.linalg.lstsq(design, values.to_numpy(), rcond=None)
    return pd.Series(values.to_numpy() - design @ coefs, index=panel.index)


def within_correlation(panel: pd.DataFrame, first: str, second: str) -> float:
    """Return the correlation of two columns after country and year means are removed."""
    return float(two_way_residual(panel, first).corr(two_way_residual(panel, second)))


def repeats(values: pd.DataFrame, column: str, units: set[str]) -> pd.DataFrame:
    """Return, per unit, how often column repeats the previous year's value exactly in YEARS.

    Takes a CCKP table (iso, year, column) and the sample units. The first sample year is
    compared with the year before it. Returns iso, n_repeats, longest (the longest run of
    identical consecutive years) and run (its first and last year), for units with at
    least one repeat, longest runs first.
    """
    table = values[values["iso"].isin(units)].sort_values(["iso", "year"])
    same = table[column].eq(table.groupby("iso")[column].shift()).fillna(False).astype(bool)
    table = table.assign(same=same)
    table = table[table["year"].between(*YEARS)]
    table = table.assign(run_id=(~table["same"]).groupby(table["iso"]).cumsum())
    runs = table.groupby(["iso", "run_id"])["year"].agg(["min", "max", "size"]).reset_index()
    longest = runs.sort_values(["iso", "size", "min"], ascending=[True, False, True])
    longest = longest.groupby("iso").head(1).set_index("iso")
    counts = table.groupby("iso")["same"].sum()
    summary = pd.DataFrame(
        {
            "n_repeats": counts,
            "longest": longest["size"],
            "run": longest["min"].astype(str) + "-" + longest["max"].astype(str),
        }
    )
    summary = summary[summary["n_repeats"] > 0].reset_index()
    return summary.sort_values(["longest", "n_repeats", "iso"], ascending=[False, False, True])


def typical_change(values: pd.DataFrame, column: str, units: set[str]) -> float:
    """Return the median absolute change in column from one year to the next in YEARS."""
    table = values[values["iso"].isin(units)].sort_values(["iso", "year"])
    change = table[column].astype(float).groupby(table["iso"]).diff().abs()
    return float(change[table["year"].between(*YEARS)].median())
