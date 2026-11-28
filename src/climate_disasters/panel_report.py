"""The panel report (reports/panel_report.md) for step 09.

Every number comes from the results the script passes in. The main model is described
before any result, as it was fixed before any was seen. The interpretive sentences were
written after the results were seen, so each depends on a fact that expected_pattern
checks. If a later run breaks one, the report says the interpretation needs revising.
"""

from __future__ import annotations

import pandas as pd

from climate_disasters import diagnostics, panel_data, panel_specs, report

# Agreement needed between the dummy-variable fit and the conditional likelihood, in the
# log rate ratio. Both are exact maximum-likelihood estimates, so only rounding separates them.
CHECK_TOLERANCE = 1e-6


def ratio(row) -> str:
    """Return a rate ratio with its interval, such as 0.908 (0.826 to 0.997).

    Three decimals, because at two an upper limit of 0.997 would print as 1.00.
    """
    return f"{row['irr']:.3f} ({row['ci_low']:.3f} to {row['ci_high']:.3f})"


def ratio_per_sd(row) -> str:
    """Return the per-SD rate ratio with its interval."""
    return f"{row['irr_per_sd']:.3f} ({row['ci_low_per_sd']:.3f} to {row['ci_high_per_sd']:.3f})"


def pick(estimates: pd.DataFrame, spec: str, outcome: str, term: str = "tas", cov=None):
    """Return the one estimate row for a specification, outcome and term."""
    rows = estimates[
        (estimates["spec"] == spec)
        & (estimates["outcome"] == outcome)
        & (estimates["term"] == term)
    ]
    if cov:
        rows = rows[rows["covariance"] == cov]
    return rows.iloc[0]


def expected_pattern(parts: dict) -> dict[str, bool]:
    """Return the facts the report's interpretive sentences rely on, each true or false."""
    e = parts["estimates"]
    climate = e[(e["outcome"] == "n_climate_related") & (e["term"] == "tas")]
    main_c = pick(e, "main", "n_climate_related")
    main_g = pick(e, "main", "n_geophysical")
    stacked = e[e["spec"] == "stacked"]
    flood = pick(e, "floods", "n_flood")
    precipitation = pick(e, "precipitation", "n_climate_related")
    return {
        "main climate-related interval just below 1": 0.99 < main_c["ci_high"] < 1,
        "no climate-related check above 1": bool((climate["irr"] < 1).all()),
        "geophysical main interval includes 1": main_g["ci_low"] < 1 < main_g["ci_high"],
        "stacked intervals include 1": bool(
            ((stacked["ci_low"] < 1) & (stacked["ci_high"] > 1)).all()
        ),
        "flood interval below 1": flood["ci_high"] < 1,
        "precipitation interval includes 1": precipitation["ci_low"] < 1 < precipitation["ci_high"],
        "hotter years drier within countries": parts["tas_pr_correlation"] < 0,
        "conditional likelihood agrees": abs(parts["conditional_difference"]) < CHECK_TOLERANCE,
    }


def render(parts: dict) -> str:
    """Return the panel report as markdown.

    Takes the dict the script computed: the estimates table, the fits and top units from
    panel_specs.estimate, the panel, both within-country standard deviations, the
    within-country correlation of temperature and log precipitation, and the difference
    between the main fit and the conditional likelihood.
    """
    e = parts["estimates"]
    fits = parts["fits"]
    panel = parts["panel"]
    names = parts["names"]
    sd, sd_one_way = parts["sd"], parts["sd_one_way"]
    pattern = expected_pattern(parts)
    holds = all(pattern.values())
    revise = (
        "The results no longer show the pattern this interpretation was written for, so it "
        "has been left out and needs revising. The checks that failed: "
        + "; ".join(k for k, v in pattern.items() if not v)
        + "."
    )

    def label(code: str) -> str:
        return f"{names[code]} ({code})" if code in names else code

    def named(codes) -> str:
        labels = [label(c) for c in codes]
        return ", ".join(labels[:-1]) + " and " + labels[-1] if len(labels) > 1 else labels[0]

    main_c = pick(e, "main", "n_climate_related")
    main_g = pick(e, "main", "n_geophysical")
    dk_c = pick(e, "driscoll_kraay", "n_climate_related")
    stacked_cl = pick(e, "stacked", "climate_vs_geophysical", panel_specs.STACKED_TERM, "cluster")
    stacked_dk = pick(e, "stacked", "climate_vs_geophysical", panel_specs.STACKED_TERM, "dk")
    precipitation = pick(e, "precipitation", "n_climate_related")
    lag_current = pick(e, "lagged", "n_climate_related")
    lag = pick(e, "lagged", "n_climate_related", "tas_lag1")
    trends = pick(e, "country_trends", "n_climate_related")
    no_pop = pick(e, "no_population", "n_climate_related")
    without_top = pick(e, "without_top", "n_climate_related")
    flood = pick(e, "floods", "n_flood")
    storm = pick(e, "storms", "n_storm")

    climate_drops = fits[("main", "n_climate_related")].dropped
    geo_drops = fits[("main", "n_geophysical")].dropped
    trend_extra = sorted(
        set(fits[("country_trends", "n_climate_related")].dropped) - set(climate_drops)
    )
    never_recorded = sorted(set(climate_drops) & set(panel.loc[~panel["in_emdat"], "iso"]))
    n_units, n_rows = panel["iso"].nunique(), len(panel)
    first, last = panel_data.YEARS

    frozen = parts["frozen"]
    long_runs = {
        name: found["repeats"][found["repeats"]["longest"] >= panel_data.LONG_RUN]
        for name, found in frozen.items()
    }

    def runs_text(table) -> str:
        items = [f"{label(r.iso)}, {r.longest} years in {r.run}" for r in table.itertuples()]
        return "; ".join(items) if items else "none"

    in_both = sorted(set(long_runs["tas"]["iso"]) & set(long_runs["pr"]["iso"]))
    frozen_units = set(long_runs["tas"]["iso"]) | set(long_runs["pr"]["iso"])
    frozen_events = int(panel.loc[panel["iso"].isin(frozen_units), "n_climate_related"].sum())
    frozen_text = (
        "CRU TS fills a grid cell from climatology where no station is near, which can freeze "
        "a country's value from one year to the next, as in Aruba's temperature for 1901-1910. "
        f"Over {first}-{last}, {int(frozen['tas']['repeats']['n_repeats'].sum())} of the "
        f"{n_rows:,} sample country-years repeat the previous year's temperature exactly, in "
        f"{len(frozen['tas']['repeats'])} units, and "
        f"{int(frozen['pr']['repeats']['n_repeats'].sum())} repeat the previous year's "
        f"precipitation, in {len(frozen['pr']['repeats'])} units. Both are stored to 0.01. "
        "Temperature changes by a median of "
        f"{frozen['tas']['typical_change']:.2f} °C from one year to the next, so a single "
        "repeated temperature can be chance. Precipitation changes by a median of "
        f"{frozen['pr']['typical_change']:.0f} mm, so a repeat there is almost certainly fill. "
        f"Runs of at least {panel_data.LONG_RUN} identical years, which chance cannot "
        f"explain, occur in temperature for {runs_text(long_runs['tas'])}; and in "
        f"precipitation for {runs_text(long_runs['pr'])}."
        + (
            f" {named(in_both)} {'has' if len(in_both) == 1 else 'have'} long runs in both."
            if in_both
            else ""
        )
        + " These country-years are kept. A frozen value records no real change from one "
        "year to the next, so it adds noise rather than signal to the temperature or "
        f"precipitation term. The units with long runs hold {frozen_events:,} of the "
        f"{int(panel['n_climate_related'].sum()):,} climate-related events in the sample."
    )

    checks = [s for s in panel_specs.SPECS if not s.exploratory]
    check_table = pd.DataFrame(
        {
            "Check": [s.label for s in checks],
            "Climate-related, rate ratio per °C (95% CI)": [
                ratio(pick(e, s.key, "n_climate_related")) for s in checks
            ],
            "Geophysical, rate ratio per °C (95% CI)": [
                ratio(pick(e, s.key, "n_geophysical")) for s in checks
            ],
            "Units (climate-related / geophysical)": [
                f"{pick(e, s.key, 'n_climate_related')['n_units']} / "
                f"{pick(e, s.key, 'n_geophysical')['n_units']}"
                for s in checks
            ],
        }
    )

    if holds:
        main_text = (
            "Hotter years do not go with more recorded climate-related disasters within a "
            "country. The estimate points the other way, to slightly fewer, and its interval "
            "only just excludes 1."
        )
        control_text = (
            "The two point estimates are almost equal, and their ratio is close to 1 with an "
            "interval that includes 1 under both kinds of errors. Whatever lowers "
            "climate-related counts in hotter years appears in geophysical counts too, or is "
            "chance, so the small negative association is not specific to the hazards that "
            "temperature can affect. The panel gives no evidence that, within a "
            "country, a hotter year brings more recorded climate-related disasters."
        )
        check_text = (
            "No check gives a climate-related rate ratio above 1. Holding precipitation fixed "
            "moves the estimate towards 1 and its interval then includes 1. Within countries, "
            f"hotter years tend to be drier (correlation {parts['tas_pr_correlation']:.2f} "
            "after country and year means are removed), so part of the negative association "
            "runs through dry years."
        )
        type_text = (
            "Floods carry the negative association and storms show none. That fits the "
            "precipitation check, since a hotter year is often a drier one, with fewer floods. "
            "This split was chosen after the main model was fixed and has no negative control "
            "of its own, so it describes where the association sits rather than testing it."
        )
    else:
        main_text = control_text = check_text = type_text = revise

    lines = [
        "# Country-year panel models",
        "",
        "This report is generated by `scripts/09_panel_models.py`. Change the code rather "
        "than editing this file, which is overwritten on every run. The estimates are in "
        "`data/processed/panel_estimates.csv`.",
        "",
        "This is the second half of RQ3. It asks whether, within a country, a warmer year is "
        "associated with more recorded climate-related disasters, once permanent differences "
        "between countries and shocks common to all countries in a year are removed. The "
        "same model on geophysical disasters, which temperature cannot cause but which share "
        "the same reporting, is the negative control.",
        "",
        "## The main model",
        "",
        "The main model was fixed before any result was seen. It is a Poisson regression of "
        "distinct climate-related events per country-year on the country's mean temperature "
        "in °C and the log of its population, with country and year fixed effects (Poisson "
        "pseudo-maximum likelihood, PPML). Country effects remove every difference between "
        "countries that does not change over time, including how thoroughly each country's "
        "disasters are reported on average. Year effects remove anything that moves all "
        "countries together in a year, including the global growth in reporting. Errors are "
        "clustered by country, with the small-sample factor G/(G-1) for the number of "
        "clusters only. Poisson is used rather than negative binomial because the "
        "fixed-effects negative binomial does not remove country effects properly (Allison "
        "and Waterman 2002), while Poisson with fixed effects stays consistent when the "
        "variance is not equal to the mean.",
        "",
        f"The sample is step 04's analysis sample on the modern country key, {first}-{last}: "
        f"{n_units} units and {n_rows:,} country-years. The temperature effect is reported as "
        "an incidence rate ratio per 1 °C, and per one within-country standard deviation of "
        f"temperature, {sd:.2f} °C, the variation left after country and year means are "
        f"removed, which is the variation the model uses. Removing country means only gives "
        f"{sd_one_way:.2f} °C. Year-to-year swings of this size are much smaller than the "
        "warming since 1901 measured in step 08, and the model measures the effect of those "
        "swings, not of sustained warming.",
        "",
        "## Units the estimator drops",
        "",
        f"A unit whose count is 0 in every year has no variation within the country, so its "
        f"country effect has no finite estimate and it carries no information about "
        f"temperature. The fixed-effects Poisson estimator therefore drops it, so the drop "
        f"is a property of the estimator and not a sample choice. The climate-related model drops "
        f"{len(climate_drops)} units: {named(sorted(climate_drops))}"
        + (
            f". Of these, {len(never_recorded)} have no EM-DAT event of any kind and were "
            "added with zero counts in step 04"
            if never_recorded
            else ""
        )
        + f". The geophysical model drops {len(geo_drops)} units, more than half, because "
        f"most countries recorded no earthquake, volcanic eruption or dry mass movement in "
        f"{first}-{last}, so it rests on {fits[('main', 'n_geophysical')].n_units} units. The "
        "dropped units of every model are listed in the estimates file.",
        "",
        "## Frozen climate values",
        "",
        frozen_text,
        "",
        "## Main result",
        "",
        f"In the main model, a year 1 °C warmer than usual for a country goes with a rate "
        f"ratio of {ratio(main_c)} in recorded climate-related events, p = "
        f"{diagnostics.fmt_p(main_c['p'])}. Per within-country standard deviation of "
        f"{sd:.2f} °C the rate ratio is {ratio_per_sd(main_c)}. " + main_text,
        "",
        "The estimate was checked by a second calculation. The conditional likelihood, which "
        "removes the country effects by conditioning on each country's total, gives the same "
        f"temperature coefficient to within {abs(parts['conditional_difference']):.0e}.",
        "",
        "## Negative control",
        "",
        f"The same model on geophysical events gives {ratio(main_g)}, p = "
        f"{diagnostics.fmt_p(main_g['p'])}. The stacked model fits both groups at once, with "
        "country-by-group and year-by-group fixed effects and every regressor interacted with "
        "group, so its interaction is the climate-related temperature coefficient minus the "
        "geophysical one, with errors that allow for the two groups sharing countries. As a "
        f"ratio of rate ratios it is {ratio(stacked_cl)} with errors clustered by country, p = "
        f"{diagnostics.fmt_p(stacked_cl['p'])}, and {ratio(stacked_dk)} with Driscoll-Kraay "
        f"errors, p = {diagnostics.fmt_p(stacked_dk['p'])}. " + control_text,
        "",
        "## Sensitivity checks",
        "",
        "Each check changes one thing about the main model. Driscoll-Kraay errors allow "
        "errors to be correlated across countries within a year, which step 08's spatial "
        f"clustering of warming makes plausible. They give {ratio(dk_c)} for climate-related "
        "events. Log annual precipitation is CRU TS from the same CCKP source as the "
        f"temperature, and with it the climate-related rate ratio is {ratio(precipitation)}. With "
        f"last year's temperature alongside this year's, the current-year ratio is "
        f"{ratio(lag_current)} and the lagged one {ratio(lag)}. Country-specific linear "
        f"trends give {ratio(trends)}"
        + (
            f". They also drop {named(trend_extra)}, whose only events fall at one end of the "
            "period, which a trend can fit exactly"
            if trend_extra
            else ""
        )
        + f". Without log population the ratio is {ratio(no_pop)}. Without the five units "
        f"with the most climate-related events, {named(parts['top'])}, it is "
        f"{ratio(without_top)}.",
        "",
        report.markdown_table(check_table, right=["Units (climate-related / geophysical)"]),
        "",
        check_text,
        "",
        "## Floods and storms (exploratory)",
        "",
        "Floods and storms, the two most frequent climate-related types, were modelled "
        "separately with the main specification, counted as distinct events from the step 02 "
        f"events file. Floods give {ratio(flood)} on {flood['n_units']} units and storms "
        f"{ratio(storm)} on {storm['n_units']} units. " + type_text,
        "",
        "![Figure 5.5](figures/fig5_5_panel_effects.png)",
        "",
        "*Figure 5.5.* Rate ratio of recorded disasters per 1 °C of a country's temperature, "
        f"within countries, {first}-{last}, with 95% intervals, for the main Poisson model with "
        "country and year fixed effects and each check (log scale). Climate-related events "
        "are blue and geophysical vermilion. Floods and storms are climate-related types and "
        "exploratory. Black is the negative control, the ratio of the climate-related to the "
        "geophysical rate ratio, with errors clustered by country and with Driscoll-Kraay "
        "errors. Errors are clustered by country unless the row says otherwise.",
        "",
        "## What the panel does not show",
        "",
        "The estimates are associations within countries, not causal effects. Year effects "
        "remove growth in reporting that is common to all countries, but not growth that "
        "differs between countries, though country trends remove the linear part of that. The "
        "model measures the effect of a year being warmer than usual for a country, which says "
        "little about how decades of warming change disaster risk. Several checks were run, "
        "so the main model, fixed in advance, is the result to read, and the others show how "
        "much it depends on the choices made.",
        "",
    ]
    return "\n".join(lines)
