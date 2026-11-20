"""Step 08: measure country warming, map it and test whether it clusters in space.

Input:  data/raw/cckp_tas/cru_ts4.10_tas_annual_1901-2025_countries.json
        data/raw/natural_earth/ne_10m_admin_0_countries.zip
        data/reference/ne_split_parts.csv
        data/raw/noaa_global_land_anomaly_1850_2025.csv  (for the validation)
        data/processed/country_year_analysis.csv  (for the step 04 sample flag)
Output: data/processed/country_warming.csv
        reports/country_warming_report.md
        reports/figures/fig5_3_country_warming.{pdf,png}
        reports/figures/fig5_4_warming_clusters.{pdf,png}

Run from the repository root:
    python scripts/08_country_warming.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from climate_disasters import (
    boundaries,
    cckp,
    noaa,
    paths,
    plotting,
    spatial,
    warming,
    warming_report,
)

log = logging.getLogger("08_country_warming")


def shown(path: Path) -> Path:
    """Return path relative to the repository root when it lies inside it.

    Paths outside the repository are returned unchanged. Logging relative paths keeps the
    log readable.
    """
    return path.relative_to(paths.ROOT) if path.is_relative_to(paths.ROOT) else path


def main(table_path: Path, report_path: Path, figures: Path) -> None:
    """Compute country warming and its spatial statistics, and write the table, maps and report.

    Logs the counts, the match, the Moran's I checks, the LISA counts, the latitude
    correlation and the neighbour outliers, and warns if the results no longer show the
    pattern the report's interpretation was written for.
    """
    log.info("Reading %s and %s", shown(paths.CCKP_RAW), shown(paths.NATURAL_EARTH))
    raw = cckp.read_raw(paths.CCKP_RAW)
    tas = cckp.tidy(cckp.validate(raw))
    land = noaa.validate(noaa.read_raw(paths.NOAA_LAND_RAW, noaa.LAND_COLUMNS))
    country_year = pd.read_csv(paths.COUNTRY_YEAR_ANALYSIS)
    sample = set(country_year.loc[country_year["in_analysis_sample"], "iso_modern"])

    countries = boundaries.read_countries(paths.NATURAL_EARTH)
    split = boundaries.read_split_parts(paths.NE_SPLIT_PARTS)
    units = boundaries.split_units(countries, split)
    measures = boundaries.geometry_measures(units).set_index("iso")

    table, dropped = warming.country_warming(tas, sample)
    match = boundaries.match_report(units, set(table["iso"]))
    table = table[table["iso"].isin(measures.index)]
    table = table.merge(units[["iso", "name"]], on="iso").merge(
        measures.reset_index(), on="iso", validate="one_to_one"
    )

    values = table.set_index("iso")["warming"]
    lonlat = measures.loc[values.index, ["centroid_lon", "centroid_lat"]].rename(
        columns={"centroid_lon": "lon", "centroid_lat": "lat"}
    )
    small = set(measures.index[measures["small"]])
    checks = spatial.moran_checks(values, lonlat, units, small, sample)
    main_weights, _ = spatial.knn_weights(lonlat.to_numpy(), list(values.index), spatial.MAIN_K)
    lisa = spatial.local_moran(values, main_weights)
    outliers = warming.sharp_outliers(
        table, {iso: list(main_weights.neighbors[iso]) for iso in values.index}
    )
    table = table.merge(
        lisa.rename(columns={"p_sim": "lisa_p"}), on="iso", how="left", validate="one_to_one"
    )
    table["neighbour_outlier"] = table["iso"].isin(outliers["iso"])

    parts = {
        "table": table,
        "n_cckp": raw["code"].replace(cckp.CODE_ALIASES).nunique(),
        "dropped": dropped,
        "match": match,
        "split": split,
        "moran_checks": checks,
        "lisa": lisa,
        "latitude": spatial.latitude_correlation(values, lonlat["lat"]),
        "agreement": warming.agreement(table),
        "outliers": outliers,
        "pair_gap": warming.pair_gap(tas, "DOM", "HTI"),
        "latitude_residual": spatial.latitude_residual_moran(values, lonlat),
        "latitude_residual_quadratic": spatial.latitude_residual_moran(values, lonlat, degree=2),
        "validation": {
            "weighted_mean": warming.area_weighted_mean(table),
            "noaa_land": warming.series_warming(land),
            "area_without_value": float(
                measures.loc[~measures.index.isin(table["iso"]), "area_km2"].sum()
            ),
            "area_antarctica": float(measures.loc["ATA", "area_km2"]),
            "area_all": float(measures["area_km2"].sum()),
        },
        "lisa_without_dom": spatial.lisa_without(values, lonlat, ["DOM"], lisa),
        # Parents split out completely, such as Indian Ocean Territories, are no longer
        # units, so their names come from the boundaries before the split. Bouvet Island
        # has no Natural Earth polygon, so its name is given here, and Timor-Leste takes
        # its ISO name over Natural Earth's "East Timor".
        "names": {
            "BVT": "Bouvet Island",
            **dict(zip(countries["iso"], countries["name"], strict=True)),
            **dict(zip(units["iso"], units["name"], strict=True)),
            "TLS": "Timor-Leste",
        },
    }

    log.info(
        "%d units with warming; dropped %s; %d small",
        len(table),
        dropped,
        len(small & set(values.index)),
    )
    log.info("value without polygon: %s", match["value_without_polygon"] or "none")
    log.info("%d polygons without value", len(match["polygon_without_value"]))
    for row in checks.itertuples():
        log.info(
            "Moran %-20s %-6s n %3d  I %.3f  p %.3f",
            row.check,
            row.weights,
            row.n,
            row.moran_i,
            row.p_sim,
        )
    log.info("LISA clusters: %s", lisa["cluster"].value_counts().to_dict())
    log.info("LISA significant after Benjamini-Hochberg: %d", int(lisa["significant_fdr"].sum()))
    log.info("latitude correlation: %s", {k: round(v, 3) for k, v in parts["latitude"].items()})
    log.info(
        "agreement of the two measures: %s", {k: round(v, 3) for k, v in parts["agreement"].items()}
    )
    log.info("neighbour outliers: %s", list(outliers["iso"]))
    for key in ["latitude_residual", "latitude_residual_quadratic"]:
        residual = parts[key]
        log.info(
            "latitude residuals, degree %d: R2 %.3f, Moran I %.3f, p %.4f",
            residual["degree"],
            residual["r_squared"],
            residual["moran_i"],
            residual["p_sim"],
        )
    log.info(
        "area-weighted warming %.3f against NOAA land %.3f",
        parts["validation"]["weighted_mean"],
        parts["validation"]["noaa_land"],
    )
    changed = parts["lisa_without_dom"]
    log.info("LISA without DOM changes: %s", list(changed.loc[changed["changed"], "iso"]))
    failed = [k for k, v in warming_report.expected_pattern(parts).items() if not v]
    if failed:
        log.warning("interpretation left out of the report; pattern checks failed: %s", failed)

    table_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)

    mapped = units[~units["iso"].isin(boundaries.OFF_MAP)].merge(
        table[["iso", "warming", "cluster", "significant_fdr"]], on="iso", how="left"
    )
    written = [table_path]
    written += plotting.save(plotting.warming_map(mapped), figures, "fig5_3_country_warming")
    written += plotting.save(plotting.clusters_map(mapped), figures, "fig5_4_warming_clusters")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(warming_report.render(parts))
    written.append(report_path)
    for path in written:
        log.info("Wrote %s", shown(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", type=Path, default=paths.COUNTRY_WARMING)
    parser.add_argument("--report", type=Path, default=paths.COUNTRY_WARMING_REPORT)
    parser.add_argument("--figures", type=Path, default=paths.FIGURES)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    # Matplotlib subsets fonts for the PDFs through fontTools, which logs every step at INFO.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    main(args.table, args.report, args.figures)
