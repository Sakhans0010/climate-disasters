"""How much each country has warmed relative to its own early climate (RQ3, first half).

The main measure is the difference between two 30-year normals of CRU TS mean
temperature from CCKP: 1992-2021 minus 1901-1930. It replaces the 2025 map, which
summed absolute temperatures and so ranked hot countries rather than warming ones. A
linear trend over 1901-2021 is the sensitivity check.

CRU TS fills grid cells far from any station with climatology, so in data-sparse
regions the early normal can sit flatter and offset from its neighbours, which shows
up as warming that is too large or too small. sharp_outliers finds the countries
where that is most likely.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from climate_disasters import diagnostics

# The two normals are fixed before any result is seen: the first thirty years of the
# record and the last thirty years of the disaster record.
EARLY_NORMAL = (1901, 1930)
LATE_NORMAL = (1992, 2021)
NORMAL_YEARS = 30

TREND_YEARS = (1901, 2021)

# A country is flagged when its warming lies more than this far above the highest, or
# below the lowest, of its nearest neighbours: different from all of them, not just
# from most. The rule was set before the list it produces was seen.
OUTLIER_MARGIN = 0.3


def normals_warming(tas: pd.DataFrame) -> pd.DataFrame:
    """Return each country's two normals and their difference, the main warming measure.

    Takes the tidy CCKP table (iso, year, tas). Returns one row per country with the
    mean tas over EARLY_NORMAL and LATE_NORMAL, the number of years present in each,
    complete (true only when both normals have all NORMAL_YEARS values) and warming,
    which is missing unless complete. Nothing is interpolated.
    """
    rows = []
    for iso, series in tas.groupby("iso"):
        values = series.set_index("year")["tas"].astype(float)
        early = values.loc[EARLY_NORMAL[0] : EARLY_NORMAL[1]].dropna()
        late = values.loc[LATE_NORMAL[0] : LATE_NORMAL[1]].dropna()
        complete = len(early) == NORMAL_YEARS and len(late) == NORMAL_YEARS
        rows.append(
            {
                "iso": iso,
                "tas_early": early.mean() if len(early) else np.nan,
                "tas_late": late.mean() if len(late) else np.nan,
                "years_early": len(early),
                "years_late": len(late),
                "complete": complete,
                "warming": late.mean() - early.mean() if complete else np.nan,
            }
        )
    return pd.DataFrame(rows)


def warming_trend(tas: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    """Return each country's linear trend over TREND_YEARS in °C per decade, with a 95% CI.

    Takes the tidy CCKP table and the codes to fit. The interval uses Newey-West errors
    with diagnostics.newey_west_lags lags, because yearly temperatures are
    autocorrelated around any straight line.
    """
    rows = []
    window = tas[tas["year"].between(*TREND_YEARS)]
    for iso in codes:
        series = window[window["iso"] == iso].dropna(subset=["tas"])
        decades = (series["year"] - TREND_YEARS[0]) / 10
        lags = diagnostics.newey_west_lags(len(series))
        fit = sm.OLS(series["tas"].astype(float), sm.add_constant(decades.rename("decades"))).fit(
            cov_type="HAC", cov_kwds={"maxlags": lags}
        )
        low, high = fit.conf_int().loc["decades"]
        rows.append(
            {
                "iso": iso,
                "trend_per_decade": float(fit.params["decades"]),
                "trend_ci_low": float(low),
                "trend_ci_high": float(high),
                "trend_years": int(fit.nobs),
            }
        )
    return pd.DataFrame(rows)


def country_warming(tas: pd.DataFrame, sample_codes: set[str]) -> tuple[pd.DataFrame, list[str]]:
    """Return the warming table for every country with complete normals, and the dropped codes.

    Takes the tidy CCKP table and the codes in the step 04 analysis sample. Each row
    has both normals, the warming, the trend with its interval and in_step04_sample.
    The dropped codes are those without complete normals.
    """
    normals = normals_warming(tas)
    dropped = sorted(normals.loc[~normals["complete"], "iso"])
    kept = normals[normals["complete"]].drop(columns="complete")
    trends = warming_trend(tas, list(kept["iso"]))
    table = kept.merge(trends, on="iso", validate="one_to_one")
    table["in_step04_sample"] = table["iso"].isin(sample_codes)
    return table.sort_values("iso", ignore_index=True), dropped


def area_weighted_mean(table: pd.DataFrame) -> float:
    """Return the mean of warming weighted by each unit's land area (area_km2).

    Weighting by area makes the mean comparable with a global land series, in which a
    large country counts in proportion to its size.
    """
    return float((table["warming"] * table["area_km2"]).sum() / table["area_km2"].sum())


def series_warming(series: pd.DataFrame) -> float:
    """Return the mean of a year and anomaly series over LATE_NORMAL minus EARLY_NORMAL.

    A series' baseline cancels in the difference, so anomalies measured against any
    base period give the same result. Raises ValueError, naming the years, if either
    normal is incomplete.
    """
    values = series.set_index("year")["anomaly"].astype(float)
    normals = []
    for first, last in (EARLY_NORMAL, LATE_NORMAL):
        years = range(first, last + 1)
        missing = [y for y in years if y not in values.index or pd.isna(values.get(y))]
        if missing:
            raise ValueError(f"series lacks normal years {missing}")
        normals.append(values.loc[first:last].mean())
    return float(normals[1] - normals[0])


def agreement(table: pd.DataFrame) -> dict[str, float]:
    """Return the Pearson and Spearman correlations between the two warming measures."""
    return {
        "pearson": float(table["warming"].corr(table["trend_per_decade"])),
        "spearman": float(table["warming"].corr(table["trend_per_decade"], method="spearman")),
    }


def sharp_outliers(table: pd.DataFrame, neighbours: dict[str, list[str]]) -> pd.DataFrame:
    """Return the countries whose warming differs sharply from all of their neighbours.

    Takes the warming table and each country's nearest neighbours by code. A country is
    flagged when its warming is more than OUTLIER_MARGIN above the highest neighbour or
    below the lowest. Returns the flagged countries with their warming, the neighbours'
    range and how far outside it they lie.
    """
    warming = table.set_index("iso")["warming"]
    rows = []
    for iso, others in neighbours.items():
        values = warming.reindex(others).dropna()
        if values.empty or iso not in warming.index:
            continue
        own = warming[iso]
        excess = max(own - values.max(), values.min() - own)
        if excess > OUTLIER_MARGIN:
            rows.append(
                {
                    "iso": iso,
                    "warming": own,
                    "neighbour_low": values.min(),
                    "neighbour_high": values.max(),
                    "outside_by": excess,
                    "neighbours": " ".join(values.index),
                }
            )
    columns = ["iso", "warming", "neighbour_low", "neighbour_high", "outside_by", "neighbours"]
    return pd.DataFrame(rows, columns=columns).sort_values("outside_by", ascending=False)


# The Caribbean subregion of the UN M49 standard, used to report whether leaving out the
# Dominican Republic changes the Caribbean LISA clusters.
CARIBBEAN = [
    "ABW", "AIA", "ATG", "BES", "BHS", "BLM", "BRB", "CUB", "CUW", "CYM", "DMA", "DOM",
    "GLP", "GRD", "HTI", "JAM", "KNA", "LCA", "MAF", "MSR", "MTQ", "PRI", "SXM", "TCA",
    "TTO", "VCT", "VGB", "VIR",
]  # fmt: skip

GAP_PERIODS = [(1901, 1930), (1931, 1960), (1961, 1990), (1992, 2021)]


def pair_gap(tas: pd.DataFrame, first: str, second: str) -> pd.DataFrame:
    """Return the mean and spread of first's tas minus second's in each of GAP_PERIODS.

    For neighbours on one island the gap between their temperatures should stay roughly
    constant; a gap that shifts between periods points to a change in station coverage
    rather than in climate.
    """
    wide = tas.pivot(index="year", columns="iso", values="tas").astype(float)
    gap = wide[first] - wide[second]
    return pd.DataFrame(
        [
            {
                "period": f"{a}-{b}",
                "mean_gap": float(gap.loc[a:b].mean()),
                "sd_gap": float(gap.loc[a:b].std()),
            }
            for a, b in GAP_PERIODS
        ]
    )
