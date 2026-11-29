"""Tables and text for the data report (reports/data_report.md) and Chapter 3.

Every table is built from the outputs of steps 01 to 04 with the readers and summaries
those steps already provide. The only new counts are the ones no earlier step makes:
events by EM-DAT subgroup, and the share of events with no death figure in any row.

Missing death counts are counted per country-event, because EM-DAT records deaths for
each affected country rather than for the event as a whole.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from climate_disasters import countries, emdat, groups

# 2000 starts the period CRED recommends for trend analyses. The split at 1960 is
# descriptive only and has no role in any model.
PERIODS = [(1900, 1959), (1960, 1999), (2000, 2021)]

# "other" holds a single country-event (a 2013 meteorite impact in Russia), so a share
# for it would be 0% or 100% and would only distract in tables of shares.
SHARE_GROUPS = ["climate_related", "geophysical", "biological"]

GROUP_LABELS = {
    "climate_related": "Climate-related",
    "geophysical": "Geophysical",
    "biological": "Biological",
    "other": "Other",
    "total": "All groups",
}

# The 2025 thesis regressed yearly country-event counts on the NOAA anomaly, 1901-2021.
# These are the values its notebook printed, kept here so the report can compare.
EXPECTED_2025 = {"slope": 384.74, "intercept": 83.45, "r_squared": 0.7915, "durbin_watson": 0.424}

# The two-sided 95% quantile of the standard normal, written out so the intervals need
# numpy only.
Z_95 = 1.959963984540054


def fmt_count(value) -> str:
    """Return a count as a whole number with thousands separators, as in 16,126."""
    return f"{int(value):,}"


def fmt_share(value) -> str:
    """Return a share between 0 and 1 as a percentage, as in 29.2%, or n/a if missing."""
    return "n/a" if pd.isna(value) else f"{100 * value:.1f}%"


def fmt_years(first, last) -> str:
    """Return a year range such as 1993-2021, without thousands separators."""
    return f"{int(first)}-{int(last)}"


def markdown_table(df: pd.DataFrame, right: list[str] | None = None) -> str:
    """Return a DataFrame of formatted values as a markdown table.

    Columns named in right are right-aligned. Values are written as they are, so numbers must be
    formatted before they are passed in.
    """
    right = set(right or [])
    header = "| " + " | ".join(df.columns) + " |"
    rule = "| " + " | ".join("---:" if c in right else "---" for c in df.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def source_coverage(
    events: pd.DataFrame, noaa_summary: dict, cckp_summary: dict, population_summary: dict
) -> dict[str, dict[str, str]]:
    """Return the years covered and the size of each input, as text.

    Takes the harmonised events and the summaries from noaa, cckp and population, and returns a dict
    keyed by the source names used in data/reference/sources.csv.
    """
    return {
        "emdat": {
            "years": fmt_years(events["year"].min(), events["year"].max()),
            "size": f"{fmt_count(emdat.summarise(events)['country_event_rows'])} country-events",
        },
        "noaa": {
            "years": fmt_years(noaa_summary["first_year"], noaa_summary["last_year"]),
            "size": f"{noaa_summary['years']} years",
        },
        "cckp": {
            "years": fmt_years(cckp_summary["first_year"], cckp_summary["last_year"]),
            "size": f"{cckp_summary['countries_with_values']} countries",
        },
        "population": {
            "years": fmt_years(population_summary["first_year"], population_summary["last_year"]),
            "size": f"{population_summary['countries']} countries",
        },
    }


def sources_table(sources: pd.DataFrame, coverage: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Return one display row per input for the sources table.

    Takes data/reference/sources.csv and the dict from source_coverage, and returns provider,
    version, years, size, licence and download date for the sources in coverage. Sources
    used only by later steps, such as the Natural Earth boundaries, are left out, because
    this table describes the inputs of steps 01 to 04.
    """
    sources = sources[sources["source"].isin(coverage)].reset_index(drop=True)
    return pd.DataFrame(
        {
            "Source": sources["provider"],
            "Version": sources["version"],
            "Years": sources["source"].map(lambda s: coverage[s]["years"]),
            "Size": sources["source"].map(lambda s: coverage[s]["size"]),
            "Licence": sources["licence"],
            "Downloaded": sources["download_date"],
        }
    )


def _counts(df: pd.DataFrame) -> dict:
    return {
        "country_events": len(df),
        "events": df["event_id"].nunique(),
        "share_without_deaths": df["deaths"].isna().mean(),
    }


def subgroup_table(events: pd.DataFrame) -> pd.DataFrame:
    """Return event counts and missing-death shares by group and subgroup.

    Takes the classified events and returns country-events, distinct events and the share of
    country-events without a death count, one row per EM-DAT subgroup. A group with several
    subgroups also gets a row for all of them together, and the last row covers every group.
    """
    rows = []
    for group in groups.GROUPS:
        subgroups = [s for s, g in groups.SUBGROUP_GROUPS.items() if g == group]
        for subgroup in subgroups:
            rows.append(
                {
                    "group": group,
                    "subgroup": subgroup,
                    **_counts(events[events["subgroup"] == subgroup]),
                }
            )
        if len(subgroups) > 1:
            rows.append(
                {"group": group, "subgroup": "all", **_counts(events[events["group"] == group])}
            )
    rows.append({"group": "total", "subgroup": "all", **_counts(events)})
    return pd.DataFrame(rows)


def missing_death_overall(events: pd.DataFrame) -> dict[str, float]:
    """Return the overall shares without a death count.

    Takes the classified events and returns the share of country-events without a death count and
    the share of events with no death figure in any of their rows.
    """
    no_figure = events["deaths"].isna().groupby(events["event_id"]).all()
    return {
        "country_events": float(events["deaths"].isna().mean()),
        "events": float(no_figure.mean()),
    }


def _decade_label(start: int) -> str:
    return f"{start}-{str(min(start + 9, emdat.LAST_YEAR))[2:]}"


def decade_table(yearly: pd.DataFrame) -> pd.DataFrame:
    """Return distinct events per decade by group, from step 03's yearly counts.

    Takes the step 03 yearly table and returns one row per decade, labelled as in 1900-09, with a
    last row for 2020-21. Summing yearly distinct counts is exact because an event_id contains its
    year, so no event is counted in two years.
    """
    columns = [f"n_events_{g}" for g in [*groups.GROUPS, "total"]]
    sums = yearly.groupby(yearly["year"] // 10 * 10)[columns].sum()
    table = sums.rename(columns=lambda c: c.removeprefix("n_events_")).reset_index(
        names="decade_start"
    )
    table.insert(0, "decade", table["decade_start"].map(_decade_label))
    return table


def _missing_share(sums: pd.DataFrame, group: str) -> pd.Series:
    rows = sums[f"n_rows_{group}"]
    return (sums[f"deaths_n_missing_{group}"] / rows).where(rows > 0)


def wilson_interval(k, n, z: float = Z_95) -> tuple[np.ndarray, np.ndarray]:
    """Return the Wilson score interval for k successes in n trials.

    Takes counts as numbers or arrays and returns the lower and upper bounds, NaN where n is 0.
    Wilson rather than the normal approximation because the early decades have few country-events
    and some shares near zero, where the normal interval can run below 0 and is too narrow.
    """
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denominator = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denominator
        half = z / denominator * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    # At a share of 0 or 1, rounding can leave a bound a hair on the wrong side of the
    # share, and matplotlib rejects the resulting negative error bar length.
    return np.fmin(centre - half, p), np.fmax(centre + half, p)


def _decade_tick(start: int) -> str:
    last = min(start + 9, emdat.LAST_YEAR)
    return f"{start}s" if last == start + 9 else f"{start}-{str(last)[2:]}"


def missing_share_by_decade(yearly: pd.DataFrame) -> pd.DataFrame:
    """Return the share without a death count by decade, with 95% intervals.

    Takes the step 03 yearly table and returns one row per decade with its label, tick label and
    starting year. For each group in SHARE_GROUPS and the total it gives the share, the number of
    country-events it rests on (<group>_n) and the Wilson interval (<group>_low, <group>_high).
    """
    sums = yearly.groupby(yearly["year"] // 10 * 10).sum(numeric_only=True)
    columns = {}
    for g in [*SHARE_GROUPS, "total"]:
        low, high = wilson_interval(sums[f"deaths_n_missing_{g}"], sums[f"n_rows_{g}"])
        columns[g] = _missing_share(sums, g)
        columns[f"{g}_n"] = sums[f"n_rows_{g}"]
        columns[f"{g}_low"] = low
        columns[f"{g}_high"] = high
    table = pd.DataFrame(columns, index=sums.index).reset_index(names="decade_start")
    table.insert(0, "decade", table["decade_start"].map(_decade_label))
    table.insert(1, "decade_tick", table["decade_start"].map(_decade_tick))
    return table


def missing_by_period(yearly: pd.DataFrame) -> pd.DataFrame:
    """Return the share without a death count for each of PERIODS.

    Takes the step 03 yearly table and returns, per period, the number of country-events and the
    share without a death count for each group in SHARE_GROUPS and in total.
    """
    rows = []
    for first, last in PERIODS:
        sums = yearly[yearly["year"].between(first, last)].sum(numeric_only=True).to_frame().T
        shares = {g: _missing_share(sums, g).iloc[0] for g in [*SHARE_GROUPS, "total"]}
        rows.append(
            {
                "period": fmt_years(first, last),
                "country_events": int(sums["n_rows_total"].iloc[0]),
                **shares,
            }
        )
    return pd.DataFrame(rows)


def harmonisation_table(harmonised: pd.DataFrame) -> pd.DataFrame:
    """Return the step 02 mappings that change a code in at least one key.

    Takes the harmonised events and returns countries.mapping_summary of them.
    """
    return countries.mapping_summary(harmonised)


MATCH_LABELS = {
    "emdat_without_temperature": "EM-DAT units without temperature",
    "emdat_without_population": "EM-DAT units without population",
    "added_with_zero_counts": "Countries added with zero counts",
    "temperature_only": "Temperature only, not in the table",
    "population_only": "Population only, not in the table",
}


def match_table(report: dict[str, list[str]]) -> pd.DataFrame:
    """Return the step 04 match report as a table, one row per direction.

    Takes the dict from analysis.match_report and returns each direction's label, the number of
    codes and the codes themselves.
    """
    return pd.DataFrame(
        {
            "match": [MATCH_LABELS[k] for k in report],
            "codes": [len(v) for v in report.values()],
            "list": [" ".join(v) for v in report.values()],
        }
    )


def outside_sample_table(table: pd.DataFrame) -> pd.DataFrame:
    """Return the units outside the analysis sample, by reason.

    Takes the step 04 country-year table and returns, per exclusion reason, the number of units,
    their codes and the country-events they hold.
    """
    outside = table[~table["in_analysis_sample"]]
    grouped = outside.groupby("exclusion_reason")
    return pd.DataFrame(
        {
            "units": grouped["iso_modern"].nunique(),
            "codes": grouped["iso_modern"].unique().map(lambda c: " ".join(sorted(c))),
            "country_events": grouped["n_events_total"].sum(),
        }
    ).reset_index(names="reason")


def ols(x: np.ndarray, y: np.ndarray) -> dict:
    """Return an ordinary least squares fit of y on x with an intercept.

    Takes a predictor and an outcome of the same length and returns the slope, intercept, R² and
    residuals, computed with numpy only.
    """
    design = np.column_stack([np.ones(len(x)), np.asarray(x, dtype=float)])
    y = np.asarray(y, dtype=float)
    (intercept, slope), *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - design @ np.array([intercept, slope])
    r_squared = 1 - (residuals @ residuals) / ((y - y.mean()) @ (y - y.mean()))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "residuals": residuals,
    }


def durbin_watson(residuals: np.ndarray) -> float:
    """Return the Durbin-Watson statistic of residuals in time order.

    It is near 2 for uncorrelated residuals and near 0 for strong positive autocorrelation.
    """
    return float(np.sum(np.diff(residuals) ** 2) / (residuals @ residuals))


def replication(global_analysis: pd.DataFrame, original: pd.DataFrame | None) -> dict:
    """Return the 2025 regression and the check of the yearly counts.

    Takes the step 04 global table and the 2025 DISASTERS_PER_YEAR table, or None where it is not
    present. Returns the OLS of yearly country-events on the NOAA anomaly (slope, intercept, R²,
    Durbin-Watson, years and n) and, when the 2025 table is given, how many years were compared and
    whether every yearly count matches.
    """
    fit = ols(global_analysis["noaa_anomaly"], global_analysis["n_rows_total"])
    result = {
        "years": fmt_years(global_analysis["year"].min(), global_analysis["year"].max()),
        "n": len(global_analysis),
        "slope": fit["slope"],
        "intercept": fit["intercept"],
        "r_squared": fit["r_squared"],
        "durbin_watson": durbin_watson(fit["residuals"]),
        "years_compared": None,
        "years_identical": None,
    }
    if original is not None:
        ours = global_analysis.set_index("year")["n_rows_total"]
        theirs = original.set_index("Year")["Total_Disasters"].reindex(ours.index)
        result["years_compared"] = int(theirs.notna().sum())
        result["years_identical"] = bool((ours == theirs).all())
    return result


def _group_label(group: str) -> str:
    return GROUP_LABELS.get(group, group)


def render(parts: dict) -> str:
    """Return the data report as markdown.

    Takes the dict of tables and numbers the script computed. Every number in the text comes from
    parts, so the report changes only when the data do.
    """
    events_summary = parts["events_summary"]
    overall = parts["missing_overall"]
    decades = parts["decades"]
    periods = parts["periods"]
    sample = parts["sample_summary"]
    rep = parts["replication"]

    subgroups = parts["subgroups"].assign(
        Group=lambda t: t["group"].map(_group_label),
        Subgroup=lambda t: t["subgroup"].map(lambda s: "All subgroups" if s == "all" else s),
        **{
            "Country-events": lambda t: t["country_events"].map(fmt_count),
            "Events": lambda t: t["events"].map(fmt_count),
            "Without a death count": lambda t: t["share_without_deaths"].map(fmt_share),
        },
    )[["Group", "Subgroup", "Country-events", "Events", "Without a death count"]]

    decade_columns = [*groups.GROUPS, "total"]
    decade_shown = decades[["decade", *decade_columns]].copy()
    for c in decade_columns:
        decade_shown[c] = decade_shown[c].map(fmt_count)
    decade_shown.columns = ["Decade", *[_group_label(c) for c in decade_columns]]

    period_shown = periods.copy()
    period_shown["country_events"] = period_shown["country_events"].map(fmt_count)
    for c in [*SHARE_GROUPS, "total"]:
        period_shown[c] = period_shown[c].map(fmt_share)
    period_shown.columns = [
        "Period",
        "Country-events",
        *[_group_label(c) for c in [*SHARE_GROUPS, "total"]],
    ]

    shares = parts["missing_decades"]
    early = shares[shares["decade_start"] < 1950]
    early_max_rows = fmt_count(early[["climate_related_n", "geophysical_n"]].to_numpy().max())

    mappings = parts["mappings"]
    mappings_shown = pd.DataFrame(
        {
            "EM-DAT code": mappings["iso_emdat"],
            "Modern key": mappings["iso_modern"],
            "Stable key": mappings["iso_stable"],
            "Unit type": mappings["unit_type"].str.replace("_", " "),
            "Country-events": mappings["rows"].map(fmt_count),
            "Years": [
                fmt_years(a, b)
                for a, b in zip(mappings["first_year"], mappings["last_year"], strict=True)
            ],
        }
    )

    match = parts["match"].rename(columns={"match": "Match", "codes": "Codes", "list": "List"})
    outside = parts["outside"].assign(
        units=lambda t: t["units"].map(fmt_count),
        country_events=lambda t: t["country_events"].map(fmt_count),
    )
    outside.columns = ["Reason", "Units", "Codes", "Country-events"]

    first_decade, last_full_decade = (
        decades.iloc[0],
        decades[decades["decade_start"] == 2000].iloc[0],
    )
    first_period, last_period = periods.iloc[0], periods.iloc[-1]

    estimates = pd.DataFrame(
        {
            "Statistic": ["Slope", "Intercept", "R²", "Durbin-Watson"],
            "2025 thesis": [
                f"{EXPECTED_2025['slope']:.2f}",
                f"{EXPECTED_2025['intercept']:.2f}",
                f"{EXPECTED_2025['r_squared']:.4f}",
                f"{EXPECTED_2025['durbin_watson']:.3f}",
            ],
            "This pipeline": [
                f"{rep['slope']:.2f}",
                f"{rep['intercept']:.2f}",
                f"{rep['r_squared']:.4f}",
                f"{rep['durbin_watson']:.3f}",
            ],
        }
    )
    if rep["years_identical"] is None:
        yearly_check = (
            "The 2025 yearly table is git-ignored with the rest of the archive's data files and "
            "was not present when this report was generated, so the yearly comparison was skipped."
        )
    else:
        verdict = "identical to" if rep["years_identical"] else "different from"
        yearly_check = (
            f"The yearly country-event counts are {verdict} the Total_Disasters column of the 2025 "
            f"table in all {rep['years_compared']} years compared."
        )

    lines = [
        "# Data report",
        "",
        "This report is generated by `scripts/05_data_report.py` from the outputs of steps 01 to "
        "04. Change the code rather than editing this file, which is overwritten on every run.",
        "",
        "## Sources",
        "",
        "Provider, version, licence and download date come from `data/reference/sources.csv`, "
        'and years and size come from the files themselves. Entries marked "not recorded" were '
        "not noted when the file was downloaded and cannot be recovered from the file itself.",
        "",
        markdown_table(parts["sources"]),
        "",
        "## Disaster events by group",
        "",
        f"EM-DAT records {fmt_count(events_summary['country_event_rows'])} country-events for "
        f"{parts['emdat_years']}. They belong to {fmt_count(events_summary['physical_events'])} "
        "distinct "
        f"events, because {fmt_count(events_summary['multi_country_events'])} events affected "
        "more than "
        f"one country. Of the country-events, {fmt_share(overall['country_events'])} have no "
        "death count. "
        f"Counted per event, {fmt_share(overall['events'])} of events have no death figure in any "
        "of "
        "their rows. Tables in this report count missing deaths per country-event, because EM-DAT "
        "records deaths for each affected country.",
        "",
        "**Table 3.3.** Country-events, distinct events and the share of country-events "
        "without "
        "a death count, by analysis group and EM-DAT subgroup, 1900-2021.",
        "",
        markdown_table(subgroups, right=["Country-events", "Events", "Without a death count"]),
        "",
        "## Events per decade",
        "",
        f"Distinct climate-related events rise from {fmt_count(first_decade['climate_related'])} "
        "in "
        f"{first_decade['decade']} to {fmt_count(last_full_decade['climate_related'])} in "
        f"{last_full_decade['decade']}, and geophysical events from "
        f"{fmt_count(first_decade['geophysical'])} to "
        f"{fmt_count(last_full_decade['geophysical'])}. "
        "The last row covers only 2020 and 2021.",
        "",
        markdown_table(decade_shown, right=list(decade_shown.columns[1:])),
        "",
        "## Missing death counts",
        "",
        "The share of geophysical country-events without a death count is "
        f"{fmt_share(first_period['geophysical'])} in {first_period['period']} and "
        f"{fmt_share(last_period['geophysical'])} in {last_period['period']}. For climate-related "
        f"events the shares are {fmt_share(first_period['climate_related'])} and "
        f"{fmt_share(last_period['climate_related'])}. Deaths are therefore not equally complete "
        "across groups or periods, which matters for any analysis that uses them as an outcome.",
        "",
        markdown_table(period_shown, right=list(period_shown.columns[1:])),
        "",
        "![Figure 3.1](figures/fig3_2_missing_deaths.png)",
        "",
        "*Figure 3.1.* Share of country-events without a recorded death count by decade, for "
        "climate-related and geophysical disasters, with 95% Wilson score confidence intervals. "
        "The last point covers 2020 and 2021 only. Before 1950 neither group has more than "
        f"{early_max_rows} country-events in a decade, so the early shares rest on few events.",
        "",
        "## Global series",
        "",
        "Figure 3.2 sets distinct events per year by group against the NOAA global temperature "
        f"anomaly over {rep['years']}, the years both series cover.",
        "",
        "![Figure 3.2](figures/fig3_3_global_series.png)",
        "",
        "*Figure 3.2.* (a) Distinct disaster events recorded per year by group and (b) the NOAA "
        f"global land and ocean temperature anomaly, {rep['years']}, relative to the "
        "1901-2000 average.",
        "",
        "## Country harmonisation",
        "",
        f"Step 02 maps {len(mappings)} EM-DAT codes that change in at least one of the two country "
        "keys. The modern key places each event on today's borders for the panel that starts in "
        "1993. The stable key groups each dissolved state with its successors, so a unit means the "
        "same territory across the whole record. `data/reference/iso_policy.csv` gives the reason "
        "for each mapping.",
        "",
        markdown_table(mappings_shown, right=["Country-events", "Years"]),
        "",
        "## Sample construction",
        "",
        f"The country-year table covers {fmt_count(sample['units'])} units over "
        f"{fmt_years(*parts['panel_years'])}: every EM-DAT unit on modern borders, and every "
        "country "
        "with both CCKP temperature and World Bank population, which enters with zero counts if "
        "EM-DAT records no event for it. The analysis sample keeps "
        f"{fmt_count(sample['sample_units'])} "
        f"units and {fmt_count(sample['sample_country_years'])} country-years, of which "
        f"{fmt_count(sample['sample_units_zero_filled'])} units have no recorded event. The units "
        f"outside the sample hold {fmt_count(sample['country_events_outside_sample'])} "
        "country-events.",
        "",
        "**Table 3.2.** Matching EM-DAT units to the covariate data, 1993-2021.",
        "",
        markdown_table(match, right=["Codes"]),
        "",
        "Units kept in the table but outside the analysis sample, with the reason for each:",
        "",
        markdown_table(outside, right=["Units", "Country-events"]),
        "",
        "## Replication of the 2025 thesis",
        "",
        "This section reproduces the headline regression of the 2025 thesis. It is a replication "
        "of "
        "a naive model, not a result of this analysis: an ordinary least squares regression of "
        "yearly "
        "country-event counts on the global temperature anomaly, which takes no account of the "
        "growth "
        "of reporting over time or of the autocorrelation of both series.",
        "",
        f"{yearly_check} The regression of country-events on the NOAA anomaly over {rep['years']} "
        f"({rep['n']} years) gives the estimates below.",
        "",
        markdown_table(estimates, right=["2025 thesis", "This pipeline"]),
        "",
        f"The Durbin-Watson statistic of {rep['durbin_watson']:.3f} is far below 2, which "
        "indicates "
        "strong positive autocorrelation in the residuals, so the conventional standard errors of "
        "this model overstate the evidence for the association. The 2025 notebook already printed "
        f"Durbin-Watson {EXPECTED_2025['durbin_watson']:.3f} in its statsmodels output, so the "
        "autocorrelation was visible in the original results.",
        "",
    ]
    return "\n".join(lines)
