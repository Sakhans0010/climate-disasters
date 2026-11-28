"""Tests for the step 04 joins.

The unit tests use a three-country modern panel and small covariate tables built by
hand. The integration tests need the step 03 outputs and all three raw covariate files.
"""

from __future__ import annotations

import pandas as pd
import pytest

from climate_disasters import aggregate, analysis, cckp, noaa, paths, population

YEARS = list(range(*analysis.PANEL_YEARS)) + [analysis.PANEL_YEARS[1]]


def fake_modern() -> pd.DataFrame:
    """ESP and HTI have events, and TWN has events but no population."""
    rows = []
    for code in ["ESP", "HTI", "TWN"]:
        for year in YEARS:
            n = 2 if (code, year) == ("ESP", 2004) else int(year == 2010)
            rows.append(
                {
                    "iso_modern": code,
                    "year": year,
                    "n_events_total": n,
                    "deaths_reported_total": 5 * n,
                }
            )
    df = pd.DataFrame(rows)
    df["iso_modern"] = df["iso_modern"].astype("string")
    return df


def covariate(codes, column, value) -> pd.DataFrame:
    df = pd.DataFrame(
        [(c, y, value) for c in codes for y in YEARS], columns=["iso", "year", column]
    )
    df["iso"] = df["iso"].astype("string")
    return df


# AND and XKX have both covariates but no events, so they are added with zero counts.
# TWN has temperature but no population, ATF only temperature and CHI only population,
# so every direction of the match report has something to find.
def fake_tas() -> pd.DataFrame:
    df = covariate(["ESP", "HTI", "TWN", "AND", "XKX", "ATF"], "tas", 15.0)
    df["tas_anomaly"] = 0.5
    return df


def fake_pop() -> pd.DataFrame:
    return covariate(["ESP", "HTI", "AND", "XKX", "CHI"], "population", 1_000_000)


def fake_exclusions(**rows) -> pd.DataFrame:
    rows = rows or {"XKX": "events recorded under SRB"}
    return pd.DataFrame({"iso": list(rows), "reason": list(rows.values())}, dtype="string")


def build(exclusions=None) -> pd.DataFrame:
    return analysis.country_year_analysis(
        fake_modern(),
        fake_tas(),
        fake_pop(),
        fake_exclusions() if exclusions is None else exclusions,
    )


def unit(table, code) -> pd.DataFrame:
    return table[table["iso_modern"] == code]


def test_countries_with_both_covariates_are_added_with_zero_counts():
    table = build()
    assert sorted(table["iso_modern"].unique()) == ["AND", "ESP", "HTI", "TWN", "XKX"]
    andorra = unit(table, "AND")
    assert (andorra["n_events_total"] == 0).all()
    assert (andorra["deaths_reported_total"] == 0).all()
    assert not andorra["in_emdat"].any()
    assert andorra["in_analysis_sample"].all()


def test_panel_is_balanced_over_1993_2021():
    table = build()
    assert len(table) == table["iso_modern"].nunique() * len(YEARS)
    assert table["year"].min() == aggregate.MODERN_FIRST_YEAR


def test_event_counts_unchanged_for_matched_units():
    modern, table = fake_modern(), build()
    merged = modern.merge(table, on=["iso_modern", "year"], suffixes=("_before", "_after"))
    assert len(merged) == len(modern)
    assert (merged["n_events_total_before"] == merged["n_events_total_after"]).all()
    assert (merged["deaths_reported_total_before"] == merged["deaths_reported_total_after"]).all()


def test_flags_and_reasons():
    table = build()
    first = table.drop_duplicates("iso_modern").set_index("iso_modern")
    assert (
        first.loc[
            "ESP", ["in_emdat", "has_temperature", "has_population", "in_analysis_sample"]
        ].tolist()
        == [True] * 4
    )
    assert first.loc["ESP", "exclusion_reason"] == ""
    assert first.loc["TWN", "exclusion_reason"] == "no population"
    assert first.loc["XKX", "exclusion_reason"] == "events recorded under SRB"
    assert first.loc[
        "XKX", ["has_temperature", "has_population", "in_analysis_sample"]
    ].tolist() == [True, True, False]


@pytest.mark.parametrize(
    "drop_tas, drop_pop, reason",
    [
        (True, False, "no temperature"),
        (False, True, "no population"),
        (True, True, "no temperature or population"),
    ],
)
def test_missing_covariate_reasons(drop_tas, drop_pop, reason):
    tas, pop = fake_tas(), fake_pop()
    if drop_tas:
        tas = tas[tas["iso"] != "HTI"]
    if drop_pop:
        pop = pop[pop["iso"] != "HTI"]
    table = analysis.country_year_analysis(fake_modern(), tas, pop, fake_exclusions())
    assert set(unit(table, "HTI")["exclusion_reason"]) == {reason}


def test_missing_covariate_reason_wins_over_exclusion():
    table = build(fake_exclusions(TWN="some reason"))
    assert set(unit(table, "TWN")["exclusion_reason"]) == {"no population"}


def test_covariate_gap_in_one_year_flags_only_that_year():
    pop = fake_pop()
    pop.loc[(pop["iso"] == "HTI") & (pop["year"] == 2000), "population"] = pd.NA
    pop["population"] = pop["population"].astype("Int64")
    table = analysis.country_year_analysis(fake_modern(), fake_tas(), pop, fake_exclusions())
    haiti = unit(table, "HTI").set_index("year")
    assert not haiti.loc[2000, "in_analysis_sample"]
    assert haiti.drop(index=2000)["in_analysis_sample"].all()
    assert pd.isna(haiti.loc[2000, "population"])


def test_match_report_in_both_directions():
    report = analysis.match_report(fake_modern(), fake_tas(), fake_pop())
    assert report == {
        "emdat_without_temperature": [],
        "emdat_without_population": ["TWN"],
        "added_with_zero_counts": ["AND", "XKX"],
        "temperature_only": ["ATF"],
        "population_only": ["CHI"],
    }


@pytest.mark.parametrize(
    "exclusions, expected",
    [
        (
            pd.DataFrame({"iso": ["XKX", "XKX"], "reason": ["a", "b"]}, dtype="string"),
            "repeated exclusions",
        ),
        (pd.DataFrame({"iso": ["XKX"], "reason": [" "]}, dtype="string"), "without a reason"),
        (pd.DataFrame({"iso": ["KSV"], "reason": ["a"]}, dtype="string"), "not panel units"),
    ],
)
def test_exclusion_validation(exclusions, expected):
    units = analysis.panel_units(fake_modern(), fake_tas(), fake_pop())
    with pytest.raises(analysis.AnalysisValidationError, match=expected):
        analysis.validate_exclusions(exclusions, units)


def test_global_analysis_runs_1901_2021_with_noaa():
    yearly = pd.DataFrame({"year": range(1900, 2022), "n_events_total": 1})
    anomalies = pd.DataFrame({"year": range(1901, 2023), "anomaly": 0.1})
    table = analysis.global_analysis(yearly, anomalies)
    assert (table["year"].min(), table["year"].max(), len(table)) == (1901, 2021, 121)
    assert table.columns.tolist()[:2] == ["year", "noaa_anomaly"]


def test_global_analysis_fails_on_a_missing_noaa_year():
    yearly = pd.DataFrame({"year": range(1900, 2022), "n_events_total": 1})
    anomalies = pd.DataFrame({"year": [y for y in range(1901, 2023) if y != 1950], "anomaly": 0.1})
    with pytest.raises(analysis.AnalysisValidationError, match="1950"):
        analysis.global_analysis(yearly, anomalies)


REAL_INPUTS = [
    paths.GLOBAL_YEAR,
    paths.COUNTRY_YEAR_MODERN,
    paths.NOAA_RAW,
    paths.CCKP_RAW,
    paths.POPULATION_RAW,
    paths.POPULATION_METADATA,
]


@pytest.fixture(scope="module")
def real():
    if not all(p.exists() for p in REAL_INPUTS):
        pytest.skip("step 03 outputs or raw covariate files not present locally")
    modern = pd.read_csv(paths.COUNTRY_YEAR_MODERN, dtype={"iso_modern": "string"})
    tas = cckp.tidy(cckp.validate(cckp.read_raw(paths.CCKP_RAW)))
    pop = population.validate(
        population.tidy(population.read_raw(paths.POPULATION_RAW, paths.POPULATION_METADATA))
    )
    exclusions = analysis.validate_exclusions(
        analysis.read_exclusions(paths.SAMPLE_EXCLUSIONS), analysis.panel_units(modern, tas, pop)
    )
    table = analysis.country_year_analysis(modern, tas, pop, exclusions)
    yearly = pd.read_csv(paths.GLOBAL_YEAR)
    anomalies = noaa.validate(noaa.read_raw(paths.NOAA_RAW))
    return {"modern": modern, "table": table, "global": analysis.global_analysis(yearly, anomalies)}


def test_real_table_dimensions(real):
    summary = analysis.summarise_sample(real["table"])
    assert (summary["units"], summary["country_years"]) == (230, 230 * 29)
    assert (summary["sample_units"], summary["sample_country_years"]) == (214, 214 * 29)
    assert summary["country_events_outside_sample"] == 125


def test_real_event_totals_unchanged_for_sample_units(real):
    table, modern = real["table"], real["modern"]
    sample_units = set(table.loc[table["in_analysis_sample"], "iso_modern"])
    count_columns = [c for c in modern.columns if c not in ("iso_modern", "year")]
    before = modern[modern["iso_modern"].isin(sample_units)][count_columns].sum()
    after = table[table["in_analysis_sample"]][count_columns].sum()
    assert (before == after).all()


def test_real_excluded_codes_are_kept_but_out_of_sample(real):
    table = real["table"]
    for code in ["XKX", "CUW"]:
        rows = unit(table, code)
        assert len(rows) == 29
        assert rows["has_temperature"].all() and rows["has_population"].all()
        assert not rows["in_analysis_sample"].any()


def test_real_global_table(real):
    table = real["global"]
    assert (table["year"].min(), table["year"].max(), len(table)) == (1901, 2021, 121)
    assert table["noaa_anomaly"].notna().all()
