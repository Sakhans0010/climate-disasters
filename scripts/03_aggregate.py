"""Step 03: classify the harmonised events into analysis groups and count them.

Input:  data/interim/emdat_events_harmonised.csv
Output: data/processed/global_year.csv          (one row per year)
        data/processed/country_year_modern.csv  (iso_modern by year, 1993-2021)
        data/processed/country_year_stable.csv  (iso_stable by year, 1900-2021)

Run from the repository root:
    python scripts/03_aggregate.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from climate_disasters import aggregate, emdat, groups, paths

log = logging.getLogger("03_aggregate")


def shown(path: Path) -> Path:
    """Return path relative to the repository root when it lies inside it.

    Paths outside the repository are returned unchanged. Logging relative paths keeps the log
    readable.
    """
    return path.relative_to(paths.ROOT) if path.is_relative_to(paths.ROOT) else path


def main(source: Path, global_target: Path, modern_target: Path, stable_target: Path) -> None:
    """Classify the harmonised events and write the yearly and country-year tables.

    Logs totals by group and the dimensions of both panels. Nothing is written if a check fails.
    """
    log.info("Reading %s", shown(source))
    events = groups.validate(groups.classify(emdat.read_events(source)))

    yearly = aggregate.global_year(events)
    modern = aggregate.country_year_modern(events)
    stable = aggregate.country_year_stable(events)

    log.info(
        "%-16s %8s %8s %16s %16s", "group", "rows", "events", "deaths reported", "deaths missing"
    )
    for group, row in aggregate.group_totals(yearly).iterrows():
        log.info(
            "%-16s %8s %8s %16s %16s",
            group,
            f"{row.n_rows:,}",
            f"{row.n_events:,}",
            f"{row.deaths_reported:,}",
            f"{row.deaths_n_missing:,}",
        )

    for name, panel, key in [("modern", modern, "iso_modern"), ("stable", stable, "iso_stable")]:
        s = aggregate.summarise_panel(panel, key)
        log.info(
            "%s panel: %d units x %d years = %s unit-years, %.1f%% with no recorded event",
            name,
            s["units"],
            s["years"],
            f"{s['unit_years']:,}",
            100 * s["share_zero_unit_years"],
        )

    for table, target in [
        (yearly, global_target),
        (modern, modern_target),
        (stable, stable_target),
    ]:
        target.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(target, index=False)
        log.info("Wrote %s", shown(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=paths.EMDAT_HARMONISED)
    parser.add_argument("--global-target", type=Path, default=paths.GLOBAL_YEAR)
    parser.add_argument("--modern-target", type=Path, default=paths.COUNTRY_YEAR_MODERN)
    parser.add_argument("--stable-target", type=Path, default=paths.COUNTRY_YEAR_STABLE)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    main(args.source, args.global_target, args.modern_target, args.stable_target)
