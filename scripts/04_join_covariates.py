"""Step 04: join disaster counts to temperature and population, and save the analysis tables.

Input:  data/processed/global_year.csv, data/processed/country_year_modern.csv
        data/raw/noaa_global_anomaly_1901_2022.csv
        data/raw/cckp_tas/cru_ts4.10_tas_annual_1901-2025_countries.json
        data/raw/worldbank_population/ (data and country metadata CSVs)
        data/reference/sample_exclusions.csv
Output: data/processed/global_analysis.csv        (one row per year, 1901-2021)
        data/processed/country_year_analysis.csv  (iso_modern by year, 1993-2021)

Run from the repository root:
    python scripts/04_join_covariates.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from climate_disasters import analysis, cckp, noaa, paths, population

log = logging.getLogger("04_join_covariates")


def shown(path: Path) -> Path:
    """Return path relative to the repository root when it lies inside it.

    Paths outside the repository are returned unchanged. Logging relative paths keeps the log
    readable.
    """
    return path.relative_to(paths.ROOT) if path.is_relative_to(paths.ROOT) else path


def log_summary(title: str, summary: dict) -> None:
    """Log a title, then each entry of summary with years shown plainly."""
    log.info("%s", title)
    for name, value in summary.items():
        if isinstance(value, float):
            shown_value = f"{value:.4g}"
        elif name.endswith("_year"):
            shown_value = str(value)
        else:
            shown_value = f"{value:,}"
        log.info("  %-34s %8s", name.replace("_", " "), shown_value)


def main(args: argparse.Namespace) -> None:
    """Join the counts to temperature and population and write both analysis tables.

    Takes the parsed command-line arguments. Reads and validates the NOAA, CCKP and population
    files, logs their summaries and the match report, then builds and writes the global and country-
    year tables. Nothing is written if a check fails.
    """
    for path in [args.noaa, args.cckp, args.population, args.metadata]:
        log.info("Reading %s", shown(path))
    anomalies = noaa.validate(noaa.read_raw(args.noaa))
    tas = cckp.tidy(cckp.validate(cckp.read_raw(args.cckp)))
    pop = population.validate(population.tidy(population.read_raw(args.population, args.metadata)))
    yearly = pd.read_csv(args.global_year)
    modern = pd.read_csv(args.modern, dtype={"iso_modern": "string"})

    log_summary("NOAA", noaa.summarise(anomalies))
    log_summary("CCKP", cckp.summarise(tas))
    for code, n_missing in cckp.coverage_gaps(tas).items():
        log.info("  CCKP has no tas for %s in %d of the years 1901-2021", code, n_missing)
    log_summary("Population", population.summarise(pop))

    log.info("Match report, %d-%d", *analysis.PANEL_YEARS)
    for name, codes in analysis.match_report(modern, tas, pop).items():
        log.info("  %-28s %3d  %s", name.replace("_", " "), len(codes), " ".join(codes))

    units = analysis.panel_units(modern, tas, pop)
    exclusions = analysis.validate_exclusions(analysis.read_exclusions(args.exclusions), units)
    country_year = analysis.country_year_analysis(modern, tas, pop, exclusions)
    global_table = analysis.global_analysis(yearly, anomalies)

    log_summary("Country-year analysis table", analysis.summarise_sample(country_year))
    reasons = (
        country_year.loc[~country_year["in_analysis_sample"]]
        .groupby("exclusion_reason")["iso_modern"]
        .unique()
    )
    for reason, codes in reasons.items():
        log.info("  outside sample, %s: %s", reason, " ".join(sorted(codes)))

    for table, target in [(global_table, args.global_target), (country_year, args.country_target)]:
        target.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(target, index=False)
        log.info("Wrote %s (%s rows)", shown(target), f"{len(table):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--global-year", type=Path, default=paths.GLOBAL_YEAR)
    parser.add_argument("--modern", type=Path, default=paths.COUNTRY_YEAR_MODERN)
    parser.add_argument("--noaa", type=Path, default=paths.NOAA_RAW)
    parser.add_argument("--cckp", type=Path, default=paths.CCKP_RAW)
    parser.add_argument("--population", type=Path, default=paths.POPULATION_RAW)
    parser.add_argument("--metadata", type=Path, default=paths.POPULATION_METADATA)
    parser.add_argument("--exclusions", type=Path, default=paths.SAMPLE_EXCLUSIONS)
    parser.add_argument("--global-target", type=Path, default=paths.GLOBAL_ANALYSIS)
    parser.add_argument("--country-target", type=Path, default=paths.COUNTRY_YEAR_ANALYSIS)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    main(parser.parse_args())
