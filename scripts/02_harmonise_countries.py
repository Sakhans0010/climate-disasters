"""Step 02: add consistent country keys to the EM-DAT events and save them.

Input:  data/interim/emdat_events.csv, data/reference/iso_policy.csv
Output: data/interim/emdat_events_harmonised.csv  (one row per country-event)

Run from the repository root:
    python scripts/02_harmonise_countries.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from climate_disasters import countries, emdat, paths

log = logging.getLogger("02_harmonise_countries")


def shown(path: Path) -> Path:
    """Return path relative to the repository root when it lies inside it.

    Paths outside the repository are returned unchanged. Logging relative paths keeps the log
    readable.
    """
    return path.relative_to(paths.ROOT) if path.is_relative_to(paths.ROOT) else path


def main(source: Path, policy_path: Path, target: Path) -> None:
    """Harmonise the country codes of the step 01 table and write the result.

    Validates the policy against the codes in the data and the harmonised table against the step's
    rules, then writes it to target and logs the mappings and a summary. Nothing is written if a
    check fails.
    """
    log.info("Reading %s", shown(source))
    events = emdat.validate(emdat.read_events(source))
    log.info("Reading %s", shown(policy_path))
    policy = countries.validate_policy(countries.read_policy(policy_path), events["iso_emdat"])

    harmonised = countries.validate(countries.harmonise(events, policy))

    target.parent.mkdir(parents=True, exist_ok=True)
    harmonised.to_csv(target, index=False)

    log.info(
        "%-18s %-5s %-6s %-6s %5s  %s", "unit type", "code", "modern", "stable", "rows", "years"
    )
    for row in countries.mapping_summary(harmonised).itertuples():
        log.info(
            "%-18s %-5s %-6s %-6s %5d  %d-%d",
            row.unit_type,
            row.iso_emdat,
            row.iso_modern,
            row.iso_stable,
            row.rows,
            row.first_year,
            row.last_year,
        )
    for name, value in countries.summarise(harmonised).items():
        log.info("%-36s %8s", name.replace("_", " "), f"{value:,}")
    log.info("Wrote %s", shown(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=paths.EMDAT_EVENTS)
    parser.add_argument("--policy", type=Path, default=paths.ISO_POLICY)
    parser.add_argument("--target", type=Path, default=paths.EMDAT_HARMONISED)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    main(args.source, args.policy, args.target)
