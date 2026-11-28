"""Where everything lives on disk.

All scripts import their locations from here, so the folder layout can change
in one place without touching the analysis code.
"""

from pathlib import Path

# src/climate_disasters/paths.py -> repository root is two levels above the package
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"  # files exactly as downloaded, never edited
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

NOAA_RAW = RAW / "noaa_global_anomaly_1901_2022.csv"
NOAA_LAND_RAW = RAW / "noaa_global_land_anomaly_1850_2025.csv"
CCKP_RAW = RAW / "cckp_tas" / "cru_ts4.10_tas_annual_1901-2025_countries.json"
CCKP_PR_RAW = RAW / "cckp_pr" / "cru_ts4.10_pr_annual_1901-2025_countries.json"
# The World Bank names its bulk files with a download-specific suffix (v2_5254), so a
# fresh download needs these two names updated to match.
POPULATION_RAW = RAW / "worldbank_population" / "API_SP.POP.TOTL_DS2_en_csv_v2_5254.csv"
NATURAL_EARTH = RAW / "natural_earth" / "ne_10m_admin_0_countries.zip"
POPULATION_METADATA = (
    RAW / "worldbank_population" / "Metadata_Country_API_SP.POP.TOTL_DS2_en_csv_v2_5254.csv"
)
SAMPLE_EXCLUSIONS = REFERENCE / "sample_exclusions.csv"
NE_SPLIT_PARTS = REFERENCE / "ne_split_parts.csv"
SOURCES = REFERENCE / "sources.csv"

GLOBAL_ANALYSIS = PROCESSED / "global_analysis.csv"
COUNTRY_YEAR_ANALYSIS = PROCESSED / "country_year_analysis.csv"
GLOBAL_MODEL_ESTIMATES = PROCESSED / "global_model_estimates.csv"
COUNTRY_WARMING = PROCESSED / "country_warming.csv"

DATA_REPORT = REPORTS / "data_report.md"
DIAGNOSTICS_REPORT = REPORTS / "diagnostics_report.md"
GLOBAL_MODELS_REPORT = REPORTS / "global_models_report.md"
COUNTRY_WARMING_REPORT = REPORTS / "country_warming_report.md"
PANEL_ESTIMATES = PROCESSED / "panel_estimates.csv"
PANEL_REPORT = REPORTS / "panel_report.md"

# The 2025 yearly table, kept for the replication check. It is git-ignored with the rest
# of the archive's data files, so it exists only where the original data were kept.
ARCHIVE_PER_YEAR = ROOT / "archive/original_2025/Data_Analysis/Datasets/DISASTERS_PER_YEAR.csv"
