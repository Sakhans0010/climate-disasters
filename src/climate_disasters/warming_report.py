"""The country warming report (reports/country_warming_report.md) for step 08.

Every number in the text comes from the results the script passes in. The interpretive
sentences were written after the results were seen, so each depends on a fact that
expected_pattern checks. If a later run breaks one, the report says the interpretation
needs revising instead of printing text that no longer fits.
"""

from __future__ import annotations

import pandas as pd

from climate_disasters import boundaries, diagnostics, plotting, report, spatial, warming

# The likely cause of each neighbour outlier, judged after the list was seen. The report
# prints these groupings only while the flagged units are exactly these.
OUTLIER_CAUSES = {
    "SJM": "Real local extreme",
    "DOM": "Probable data artefact",
    "AUS": "Unusual neighbourhood",
    "BRA": "Unusual neighbourhood",
    "BMU": "Unusual neighbourhood",
    "TLS": "Unusual neighbourhood",
}
NEIGHBOURHOOD_NOTES = {
    "AUS": "a continent whose nearest centroids are small tropical islands and Timor-Leste",
    "BRA": "a country spanning many climates whose nearest centroids are Bolivia, Paraguay "
    "and the three Guianas",
    "BMU": "an isolated mid-Atlantic island whose five nearest neighbours are all Caribbean "
    "islands well to the south",
    "TLS": "half of a small island whose neighbours are large countries with centroids far "
    "from it, and whose value below 0 the climatology caveat also covers",
}


def fmt_c(value: float) -> str:
    """Return a temperature difference in °C with sign, such as +0.94 °C."""
    return f"{value:+.2f} °C"


def expected_pattern(parts: dict) -> dict[str, bool]:
    """Return the facts the report's interpretive sentences rely on, each true or false."""
    checks = parts["moran_checks"]
    main = checks[checks["check"] == "Main"].iloc[0]
    small = checks[checks["check"] == "Without small units"].iloc[0]
    lisa = parts["lisa"]
    gap = parts["pair_gap"].set_index("period")["mean_gap"]
    return {
        "every Moran check positive with p < 0.05": bool(
            ((checks["moran_i"] > 0) & (checks["p_sim"] < spatial.ALPHA)).all()
        ),
        "dropping small units moves Moran's I by less than 0.1": abs(
            small["moran_i"] - main["moran_i"]
        )
        < 0.1,
        "no High-Low or Low-High clusters": not lisa["cluster"]
        .isin(["High-Low", "Low-High"])
        .any(),
        "some countries survive Benjamini-Hochberg": bool(lisa["significant_fdr"].any()),
        "warming and absolute latitude correlate above 0.5": parts["latitude"]["pearson"] > 0.5,
        "Dominican Republic gap with Haiti shifts by more than 0.4 °C after 1930": bool(
            (gap.iloc[1:] - gap.iloc[0] > 0.4).all()
        ),
        "High-High includes Russia, Germany and Kazakhstan": {"RUS", "DEU", "KAZ"}
        <= set(lisa.loc[lisa["cluster"] == "High-High", "iso"]),
        "Low-Low includes Brazil, Australia, Indonesia and Nigeria": {"BRA", "AUS", "IDN", "NGA"}
        <= set(lisa.loc[lisa["cluster"] == "Low-Low", "iso"]),
        "neighbour outliers are the units OUTLIER_CAUSES was written for": set(
            parts["outliers"]["iso"]
        )
        == set(OUTLIER_CAUSES),
    }


def render(parts: dict) -> str:
    """Return the country warming report as markdown.

    Takes the dict the script computed: the warming table (with geometry measures and
    LISA columns), the dropped codes, the match report, the split table, the Moran
    checks, the LISA table, the latitude and agreement correlations, the neighbour
    outliers and the Dominican Republic-Haiti gap.
    """
    table = parts["table"]
    checks = parts["moran_checks"]
    lisa = parts["lisa"]
    outliers = parts["outliers"]
    gap = parts["pair_gap"]
    match = parts["match"]
    split = parts["split"]
    pattern = expected_pattern(parts)
    holds = all(pattern.values())
    revise = (
        "The results no longer show the pattern this interpretation was written for, so it "
        "has been left out and needs revising. The checks that failed: "
        + "; ".join(k for k, v in pattern.items() if not v)
        + "."
    )

    n = len(table)
    w = table["warming"]
    above_one = int((w > 1).sum())
    negative = table.loc[w < 0, "iso"]
    trend_positive = int((table["trend_ci_low"] > 0).sum())
    agreement = parts["agreement"]
    latitude = parts["latitude"]
    main = checks[checks["check"] == "Main"].iloc[0]
    small_row = checks[checks["check"] == "Without small units"].iloc[0]
    n_small = int(table["small"].sum())
    significant = lisa[lisa["p_sim"] < spatial.ALPHA]
    expected_by_chance = spatial.ALPHA * len(lisa)
    fdr = lisa[lisa["significant_fdr"]]
    names = parts["names"]

    def label(code: str) -> str:
        name = names.get(code, code)
        return code if name == code else f"{name} ({code})"

    def named(codes) -> str:
        labels = [label(c) for c in sorted(codes)]
        if len(labels) < 2:
            return labels[0] if labels else "none"
        return ", ".join(labels[:-1]) + " and " + labels[-1]

    ranked = table.sort_values("warming")
    extremes = pd.concat([ranked.tail(10).iloc[::-1], ranked.head(10)])
    extremes_table = pd.DataFrame(
        {
            "Country": [label(r.iso) for r in extremes.itertuples()],
            "1901-1930 (°C)": extremes["tas_early"].map(lambda v: f"{v:.2f}"),
            "1992-2021 (°C)": extremes["tas_late"].map(lambda v: f"{v:.2f}"),
            "Warming (°C)": extremes["warming"].map(lambda v: f"{v:+.2f}"),
            "Trend, °C per decade (95% CI)": [
                f"{r.trend_per_decade:+.3f} ({r.trend_ci_low:+.3f} to {r.trend_ci_high:+.3f})"
                for r in extremes.itertuples()
            ],
        }
    )

    split_units = (
        split.groupby("cckp_iso", sort=True)
        .agg(name=("name", "first"), parent=("parent_adm0", "first"))
        .reset_index()
    )
    split_table = pd.DataFrame(
        {
            "Unit": [f"{r.name} ({r.cckp_iso})" for r in split_units.itertuples()],
            "Drawn inside": [label(c) for c in split_units["parent"]],
        }
    )

    moran_table = pd.DataFrame(
        {
            "Check": checks["check"],
            "Weights": checks["weights"],
            "Units": checks["n"].astype(int).astype(str),
            "Moran's I": checks["moran_i"].map(lambda v: f"{v:.3f}"),
            "Expected under no clustering": checks["expected_i"].map(lambda v: f"{v:.4f}"),
            "p (999 permutations)": checks["p_sim"].map(diagnostics.fmt_p),
        }
    )

    outlier_table = pd.DataFrame(
        {
            "Country": [label(r.iso) for r in outliers.itertuples()],
            "Warming (°C)": outliers["warming"].map(lambda v: f"{v:+.2f}"),
            "Neighbours' range (°C)": [
                f"{r.neighbour_low:+.2f} to {r.neighbour_high:+.2f}" for r in outliers.itertuples()
            ],
            "Outside by (°C)": outliers["outside_by"].map(lambda v: f"{v:.2f}"),
            "Five nearest neighbours": outliers["neighbours"],
            "Likely cause": outliers["iso"].map(OUTLIER_CAUSES).fillna("Not yet judged"),
        }
    )

    gap_table = pd.DataFrame(
        {
            "Period": gap["period"],
            "Dominican Republic minus Haiti (°C)": gap["mean_gap"].map(lambda v: f"{v:+.2f}"),
            "Year-to-year spread (sd, °C)": gap["sd_gap"].map(lambda v: f"{v:.2f}"),
        }
    )

    negative_text = (
        f"The values below 0 ({named(negative)}) should be read with this in mind and not as "
        "evidence of cooling. "
        if len(negative)
        else ""
    )
    without_polygon = ", ".join(match["value_without_polygon"]) or "none"
    no_data = [
        p
        for p in match["polygon_without_value"]
        if not any(p.endswith(f"({code})") for code in boundaries.OFF_MAP)
    ]
    ranks = table["warming"].rank(ascending=False, method="min")
    dominican_rank = int(ranks[table["iso"] == "DOM"].iloc[0])
    by_iso = table.set_index("iso")["warming"]
    islands = str(checks.loc[checks["check"] == "Queen contiguity", "islands"].iloc[0]).split()
    island_examples = named([c for c in ["JPN", "NZL", "ISL", "AUS"] if c in islands])
    floor = 1 / (spatial.PERMUTATIONS + 1)
    floor_text = (
        " Every p-value is the smallest that 999 permutations can give, so the evidence is "
        "stronger than the p-values can show."
        if bool((checks["p_sim"] <= floor + 1e-12).all())
        else ""
    )

    def mid(cluster: str) -> str:
        return cluster.lower() if cluster == spatial.NOT_SIGNIFICANT else cluster

    neighbourhood = [c for c, cause in OUTLIER_CAUSES.items() if cause == "Unusual neighbourhood"]
    neighbourhood_notes = ". ".join(
        f"{label(c)} is {NEIGHBOURHOOD_NOTES[c]}" for c in neighbourhood
    )
    residual = parts["latitude_residual"]
    without = parts["lisa_without_dom"]
    caribbean_hh = without[
        without["iso"].isin(warming.CARIBBEAN) & (without["cluster_before"] == "High-High")
    ]
    caribbean_lost = caribbean_hh[caribbean_hh["changed"]]
    venezuela = without.set_index("iso").loc["VEN"]
    elsewhere = without[without["changed"] & ~without["iso"].isin([*warming.CARIBBEAN, "VEN"])]
    elsewhere_text = "".join(
        f". Elsewhere {label(r.iso)} moves from {mid(r.cluster_before)} to {mid(r.cluster_after)} "
        f"(p {r.p_before:.4f} to {r.p_after:.4f})"
        for r in elsewhere.itertuples()
    )
    dominican_lisa_text = (
        f"Without the Dominican Republic, {len(caribbean_hh) - len(caribbean_lost)} of the "
        f"{len(caribbean_hh)} Caribbean High-High units (UN M49 Caribbean) keep their class"
        + (
            f" and {named(caribbean_lost['iso'])} become{'s' if len(caribbean_lost) == 1 else ''} "
            "not significant"
            if len(caribbean_lost)
            else ""
        )
        + (
            f", while Venezuela (VEN) moves from {venezuela['cluster_before']} to "
            f"{venezuela['cluster_after']}"
            if venezuela["changed"]
            else f", while Venezuela (VEN) stays {venezuela['cluster_before']}"
        )
        + elsewhere_text
        + "."
    )

    counts = lisa["cluster"].value_counts()
    cluster_lines = [
        f"{cluster}: {int(counts.get(cluster, 0))}"
        for cluster in [*spatial.QUADRANTS.values(), spatial.NOT_SIGNIFICANT]
    ]
    fdr_by = fdr["cluster"].value_counts()

    v = parts["validation"]
    gap = v["weighted_mean"] - v["noaa_land"]
    validation_text = (
        "Weighting each unit's warming by its land area, measured on the Equal Earth "
        "polygons so that large countries count in proportion to their size, gives a mean of "
        f"{fmt_c(v['weighted_mean'])}, against the unweighted median of {fmt_c(w.median())}. "
        "NOAA's global land-only temperature series (Climate at a Glance), an independent "
        "record, gives "
        f"{fmt_c(v['noaa_land'])} over the same two normals, so the area-weighted mean is "
        f"{abs(gap):.2f} °C {'above' if gap > 0 else 'below'} it "
        f"({abs(gap) / v['noaa_land']:.0%} of NOAA's value). The two are not expected to "
        "match exactly. CRU TS and NOAA's analysis start from overlapping station archives "
        "but differ in station selection, quality control and how they fill gaps between "
        "stations. A country's CRU TS mean averages the grid cells inside its border, so a "
        "mean of country means weights coasts and small islands differently from a mean "
        f"over grid cells. Land with no value here, {v['area_without_value'] / v['area_all']:.0%} "
        "of the area of all polygons and almost all of it Antarctica "
        f"({v['area_antarctica'] / v['area_all']:.0%}), is left out of the country mean but "
        "may be partly covered by NOAA's. Published warming figures for single places, such "
        "as Svalbard's, are usually quoted for other periods or as trends since a recent "
        "start year, so they cannot be set directly against the 1901-1930 to 1992-2021 "
        "difference used here."
    )
    quadratic = parts["latitude_residual_quadratic"]

    def p_text(p: float) -> str:
        shown = diagnostics.fmt_p(p)
        return shown if shown.startswith("<") else f"= {shown}"

    residual_text = (
        "A linear regression of warming on absolute latitude gives "
        f"{10 * residual['slope_per_degree']:+.2f} °C per 10° of latitude "
        f"(R² {residual['r_squared']:.3f}), and a quadratic in absolute latitude, which lets the "
        f"gradient curve, gives R² {quadratic['r_squared']:.3f}. Moran's I of the residuals, "
        f"with the main weights and {spatial.RESIDUAL_PERMUTATIONS:,} permutations, is "
        f"{residual['moran_i']:.3f} (p {p_text(residual['p_sim'])}) for the straight line "
        f"and {quadratic['moran_i']:.3f} (p {p_text(quadratic['p_sim'])}) for the quadratic, "
        f"against {main['moran_i']:.3f} for warming itself"
        + (
            ". Clustering remains under both, so neighbouring countries share warming beyond what "
            "either a straight or a curved latitude gradient predicts."
            if quadratic["p_sim"] < spatial.ALPHA
            else ". Once a curved latitude gradient is accounted for, no clustering is detectable."
        )
    )

    if holds:
        moran_text = (
            "Warming is strongly clustered in space. Countries tend to have warmed by similar "
            "amounts to their neighbours. The result holds under every check: other numbers of "
            "neighbours, contiguity instead of distance, without the small units and on the "
            f"step 04 sample alone.{floor_text}"
        )
        lisa_text = (
            "All significant countries are in clusters of like with like, and there are no "
            "High-Low or Low-High outliers. The High-High clusters cover Europe, Russia and "
            "Central Asia, parts of the Middle East and several Caribbean islands. The Low-Low "
            "clusters cover much of South America, central Africa, maritime South-East Asia, "
            "Australia and the Pacific islands."
        )
        latitude_text = (
            "Arctic amplification explains part of the clustering, because warming rises with "
            "distance from the equator and countries at similar latitudes are neighbours."
        )
        outlier_text = (
            f"The {len(outliers)} flagged units fall into three groups by likely cause. "
            "Svalbard and Jan Mayen (SJM) is a real local extreme. Svalbard lies at the edge of "
            "the Barents Sea, where the retreat of sea ice has made warming among the fastest "
            "measured anywhere, a standard example of Arctic amplification, and none of its "
            "five nearest neighbours shares that setting. The Dominican Republic (DOM) is a "
            "probable station-coverage artefact, for the reasons given above. The other "
            f"{len(neighbourhood)} are explained by unusual neighbourhoods. "
            f"{neighbourhood_notes}."
        )
        small_text = (
            f"Without the {n_small} units smaller than one 0.5° grid cell, Moran's I is "
            f"{small_row['moran_i']:.3f} against {main['moran_i']:.3f} with them, so the result "
            "does not depend on them."
        )
        dominican_text = (
            "The Dominican Republic's warming of "
            f"{fmt_c(by_iso['DOM'])} ranks {dominican_rank} of {n} units and is implausible "
            f"next to Haiti's {fmt_c(by_iso['HTI'])} on the same island. The temperature "
            "gap between the two shifts after 1930 and is then stable, while in 1901-1930 it is "
            "larger and varies little from year to year. That is what climatology fill produces "
            "where early stations were few: a flat, offset early normal. The value is kept but "
            "should not be read as real warming."
        )
    else:
        moran_text = lisa_text = latitude_text = small_text = dominican_text = revise
        outlier_text = revise

    lines = [
        "# Country warming and spatial clustering",
        "",
        "This report is generated by `scripts/08_country_warming.py`. Change the code rather "
        "than editing this file, which is overwritten on every run. The values are in "
        "`data/processed/country_warming.csv`.",
        "",
        "This is the first half of RQ3: how much each country has warmed relative to its own "
        "early climate, and whether warming clusters in space. It replaces the map of the 2025 "
        "thesis, which summed absolute temperatures and so ranked hot countries rather than "
        "warming ones.",
        "",
        "## The warming measure",
        "",
        "The main measure was fixed before any result was seen: each country's mean CRU TS "
        "temperature over 1992-2021 minus its mean over 1901-1930, two 30-year normals, from "
        "the CCKP data used in step 04 on the modern country key. The sensitivity check is the "
        "linear trend over 1901-2021 in °C per decade, with a Newey-West interval.",
        "",
        f"Of the {parts['n_cckp']} CCKP units, {n} have all 30 years in both normals. "
        f"{named(parts['dropped'])} have no values and are dropped. Warming ranges from "
        f"{fmt_c(w.min())} to {fmt_c(w.max())}, with a median of {fmt_c(w.median())}. In all, "
        f"{above_one} units warmed by more than 1 °C, and {len(negative)} have a value below "
        f"0: {named(negative)}. The trend's interval lies above 0 for {trend_positive} of "
        f"{n} units. The two measures agree closely (Pearson {agreement['pearson']:.3f}, "
        f"Spearman {agreement['spearman']:.3f}), so the choice between them does not matter "
        "for what follows.",
        "",
        "The ten units that warmed most and the ten that warmed least:",
        "",
        report.markdown_table(
            extremes_table,
            right=["1901-1930 (°C)", "1992-2021 (°C)", "Warming (°C)"],
        ),
        "",
        "## Validation against NOAA",
        "",
        validation_text,
        "",
        "## How good the data are",
        "",
        "CRU TS fills grid cells with no nearby station from climatology, the long-term "
        "average for the cell. Where stations were few, particularly early in the record and "
        "on small islands, the early normal is partly climatology and varies less than the "
        "real climate did, so warming there may be understated or overstated. "
        f"{negative_text}These figures are not precise to the second "
        "decimal place, whatever the tables print.",
        "",
        dominican_text,
        "",
        report.markdown_table(
            gap_table, right=["Dominican Republic minus Haiti (°C)", "Year-to-year spread (sd, °C)"]
        ),
        "",
        "The same check is applied to every country. A unit is flagged when its warming lies "
        "more than "
        f"{warming.OUTLIER_MARGIN} °C above the highest, or below the lowest, of its "
        f"{spatial.MAIN_K} nearest neighbours by great-circle distance, a rule fixed before "
        f"its results were seen. This flags {len(outliers)} units. The list is a guide to "
        "where the data deserve a closer look, not a list of errors.",
        "",
        report.markdown_table(outlier_table, right=["Warming (°C)", "Outside by (°C)"]),
        "",
        outlier_text,
        "",
        "## Matching countries to the map",
        "",
        "Boundaries are Natural Earth 1:10m Admin 0 Countries, version 5.1.1, in the Equal "
        "Earth projection, which preserves area. They are matched on ADM0_A3, which is "
        "complete and unique. ISO_A3 is missing for France, Norway and others, and ISO_A3_EH "
        "repeats codes across rows. Five Natural Earth codes are translated to ISO: "
        + ", ".join(f"{k} to {v}" for k, v in boundaries.ADM0_ALIASES.items())
        + ". Ten units that Natural Earth draws inside a parent are split out by the boxes in "
        "`data/reference/ne_split_parts.csv`, so that, for example, French Guiana is coloured "
        "by its own warming rather than mainland France's:",
        "",
        report.markdown_table(split_table),
        "",
        f"After the split, units with a value but no polygon: {without_polygon}. "
        f"There are {len(no_data)} polygons with no value, drawn as no data: "
        + "; ".join(no_data)
        + ". Antarctica has no value either and is left off the maps.",
        "",
        "![Figure 5.5](figures/fig5_3_country_warming.png)",
        "",
        "*Figure 5.5.* Warming by country: mean temperature over 1992-2021 minus 1901-1930 "
        f"(CRU TS via CCKP), in {plotting.WARMING_STEP:g} °C bands of equal width on "
        "both sides of 0. Hatched grey marks areas without a value. Antarctica is not shown. "
        "The smallest countries are too small to see at this scale.",
        "",
        "## Spatial clustering",
        "",
        "Global Moran's I measures whether neighbouring countries have similar warming. The "
        f"main weights link each country to its {spatial.MAIN_K} nearest neighbours by "
        "great-circle distance between centroids (each country's largest polygon), "
        "row-standardised. Inference is by 999 random permutations with a fixed seed. Queen "
        "contiguity links countries that share a border or corner. Units with no land "
        f"neighbour, {len(islands)} of them including {island_examples}, are left out of "
        "that check rather than given made-up neighbours.",
        "",
        report.markdown_table(
            moran_table,
            right=["Units", "Moran's I", "Expected under no clustering", "p (999 permutations)"],
        ),
        "",
        moran_text,
        "",
        small_text,
        "",
        "## Local clusters",
        "",
        "Local Moran's I (LISA) tests each country against its neighbours, with the main "
        "weights. Each significant country is High-High (high warming among high-warming "
        "neighbours), Low-Low, High-Low or Low-High. The p-values are two-sided and come from "
        f"{spatial.LISA_PERMUTATIONS:,} conditional permutations, because with only 999 no "
        "p-value could fall below 0.001, while a false discovery rate correction across all "
        f"countries needs p-values below 0.05 / {len(lisa)}, so nothing could ever pass it.",
        "",
        "At p < 0.05: " + "; ".join(cluster_lines) + ".",
        "",
        f"These are {len(lisa)} tests at once, so about {expected_by_chance:.0f} countries "
        "would be significant by chance even with no local clustering. The tests also overlap, "
        "because neighbouring countries share neighbours. "
        f"Of the {len(lisa)}, {len(significant)} are significant at p < 0.05. After a "
        f"Benjamini-Hochberg false discovery rate correction, {len(fdr)} remain"
        + (
            f" ({int(fdr_by.get('High-High', 0))} High-High, "
            f"{int(fdr_by.get('Low-Low', 0))} Low-Low): {named(fdr['iso'])}."
            if len(fdr)
            else "."
        ),
        "",
        lisa_text,
        "",
        dominican_lisa_text,
        "",
        "![Figure 5.6](figures/fig5_4_warming_clusters.png)",
        "",
        "*Figure 5.6.* Local Moran (LISA) clusters of warming (two-sided, "
        f"{spatial.LISA_PERMUTATIONS:,} permutations, {spatial.MAIN_K} nearest neighbours by "
        "great-circle distance), with the number of countries in each class. Colours show "
        "p < 0.05 before any correction for multiple testing, so some coloured countries are "
        f"expected by chance. Thick black outlines mark the {len(fdr)} that remain significant "
        "after a Benjamini-Hochberg false discovery rate correction, though several of them "
        "are too small to see at this scale. Hatched grey marks areas without a value. "
        "Antarctica is not shown.",
        "",
        "## Warming and latitude",
        "",
        f"Warming correlates with absolute latitude (Pearson {latitude['pearson']:.2f}, "
        f"Spearman {latitude['spearman']:.2f}, using each country's centroid). " + latitude_text,
        "",
        residual_text,
        "",
    ]
    return "\n".join(lines)
