"""Step 01: load the raw EM-DAT export, tidy it, check it and save it.

Input:  data/raw/emdat_1900_2021.csv
Output: data/interim/emdat_events.csv  (one row per country-event)

Run from the repository root:
    python scripts/01_load_emdat.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from climate_disasters import emdat, paths

log = logging.getLogger("01_load_emdat")


def shown(path: Path) -> Path:
    """Return path relative to the repository root when it lies inside it.

    Paths outside the repository are returned unchanged. Logging relative paths keeps the log
    readable.
    """
    return path.relative_to(paths.ROOT) if path.is_relative_to(paths.ROOT) else path


def main(source: Path, target: Path) -> None:
    """Load, tidy and validate the export at source, write it to target and log a summary.

    Raises EmdatValidationError before anything is written if the export fails a check.
    """
    log.info("Reading %s", shown(source))
    events = emdat.validate(emdat.tidy(emdat.read_raw(source)))

    target.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(target, index=False)

    for name, value in emdat.summarise(events).items():
        log.info("%-32s %8s", name.replace("_", " "), f"{value:,}")
    log.info("Wrote %s", shown(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=paths.EMDAT_RAW)
    parser.add_argument("--target", type=Path, default=paths.EMDAT_EVENTS)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    main(args.source, args.target)
