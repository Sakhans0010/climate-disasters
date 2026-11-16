"""Step 05: write the data report and the Chapter 3 figures.

Input:  outputs of steps 01-04, the raw covariate files, data/reference/sources.csv,
        and the 2025 yearly table if present (it is git-ignored)
Output: reports/data_report.md
        reports/figures/fig3_2_missing_deaths.{pdf,png}
        reports/figures/fig3_3_global_series.{pdf,png}

Run from the repository root:
    python scripts/05_data_report.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from climate_disasters import (
    aggregate,
    analysis,
    cckp,
    emdat,
    groups,
    noaa,
    paths,
    plotting,
    population,
    report,
)

log = logging.getLogger("05_data_report")


def shown(path: Path) -> Path:
    """Return path relative to the repository root when it lies inside it.

    Paths outside the repository are returned unchanged. Logging relative paths keeps the log
    readable.
    """
    return path.relative_to(paths.ROOT) if path.is_relative_to(paths.ROOT) else path


def main(report_path: Path, figures: Path) -> None:
    """Write the data report and Figures 3.2 and 3.3 from the outputs of steps 01-04.

    The report goes to report_path and the figures to figures. The yearly comparison with the 2025
    thesis is skipped, and the log says so, when the git-ignored 2025 table is absent.
    """
    events = groups.validate(groups.classify(emdat.read_events(paths.EMDAT_HARMONISED)))
    yearly = pd.read_csv(paths.GLOBAL_YEAR)
    global_analysis = pd.read_csv(paths.GLOBAL_ANALYSIS)
    modern = pd.read_csv(paths.COUNTRY_YEAR_MODERN, dtype={"iso_modern": "string"})
    country_year = pd.read_csv(
        paths.COUNTRY_YEAR_ANALYSIS, dtype={"iso_modern": "string", "exclusion_reason": "string"}
    )
    anomalies = noaa.validate(noaa.read_raw(paths.NOAA_RAW))
    tas = cckp.tidy(cckp.validate(cckp.read_raw(paths.CCKP_RAW)))
    pop = population.validate(
        population.tidy(population.read_raw(paths.POPULATION_RAW, paths.POPULATION_METADATA))
    )
    original = pd.read_csv(paths.ARCHIVE_PER_YEAR) if paths.ARCHIVE_PER_YEAR.exists() else None
    if original is None:
        log.info("2025 yearly table not present, so the yearly comparison is skipped")

    coverage = report.source_coverage(
        events, noaa.summarise(anomalies), cckp.summarise(tas), population.summarise(pop)
    )
    shares = report.missing_share_by_decade(yearly)
    rep = report.replication(global_analysis, original)
    parts = {
        "sources": report.sources_table(pd.read_csv(paths.SOURCES, dtype="string"), coverage),
        "events_summary": emdat.summarise(events),
        "emdat_years": coverage["emdat"]["years"],
        "missing_overall": report.missing_death_overall(events),
        "subgroups": report.subgroup_table(events),
        "decades": report.decade_table(yearly),
        "missing_decades": shares,
        "periods": report.missing_by_period(yearly),
        "mappings": report.harmonisation_table(events),
        "match": report.match_table(analysis.match_report(modern, tas, pop)),
        "outside": report.outside_sample_table(country_year),
        "sample_summary": analysis.summarise_sample(country_year),
        "panel_years": (aggregate.MODERN_FIRST_YEAR, emdat.LAST_YEAR),
        "replication": rep,
    }

    written = []
    written += plotting.save(
        plotting.missing_deaths_figure(shares), figures, "fig3_2_missing_deaths"
    )
    written += plotting.save(
        plotting.global_series_figure(global_analysis), figures, "fig3_3_global_series"
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.render(parts))
    written.append(report_path)

    log.info(
        "replication %s, n=%d: slope %.2f, intercept %.2f, R2 %.4f, Durbin-Watson %.3f",
        rep["years"],
        rep["n"],
        rep["slope"],
        rep["intercept"],
        rep["r_squared"],
        rep["durbin_watson"],
    )
    if rep["years_identical"] is not None:
        log.info(
            "yearly counts identical to the 2025 table in all %d years: %s",
            rep["years_compared"],
            rep["years_identical"],
        )
    overall = parts["missing_overall"]
    log.info(
        "without a death count: %s of country-events, %s of events",
        report.fmt_share(overall["country_events"]),
        report.fmt_share(overall["events"]),
    )
    for path in written:
        log.info("Wrote %s", shown(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=paths.DATA_REPORT)
    parser.add_argument("--figures", type=Path, default=paths.FIGURES)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    # Matplotlib subsets fonts for the PDFs through fontTools, which logs every step at INFO.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    main(args.report, args.figures)
