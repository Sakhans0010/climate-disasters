"""Where everything lives on disk.

All scripts import their locations from here, so the folder layout can change
in one place without touching the analysis code.
"""

from pathlib import Path

# src/climate_disasters/paths.py -> repository root is two levels above the package
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"  # files exactly as downloaded; never edited
INTERIM = DATA / "interim"  # cleaned single-source tables
PROCESSED = DATA / "processed"  # joined, analysis-ready tables
REFERENCE = DATA / "reference"  # hand-maintained lookup tables (country codes etc.)
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

EMDAT_RAW = RAW / "emdat_1900_2021.csv"
EMDAT_EVENTS = INTERIM / "emdat_events.csv"
EMDAT_HARMONISED = INTERIM / "emdat_events_harmonised.csv"
ISO_POLICY = REFERENCE / "iso_policy.csv"

GLOBAL_YEAR = PROCESSED / "global_year.csv"
COUNTRY_YEAR_MODERN = PROCESSED / "country_year_modern.csv"
COUNTRY_YEAR_STABLE = PROCESSED / "country_year_stable.csv"
