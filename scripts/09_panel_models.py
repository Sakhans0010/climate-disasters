"""Step 09: country-year Poisson models with country and year fixed effects (RQ3, part 2).

Input:  data/processed/country_year_analysis.csv
        data/raw/cckp_tas/cru_ts4.10_tas_annual_1901-2025_countries.json
        data/raw/cckp_pr/cru_ts4.10_pr_annual_1901-2025_countries.json
        data/interim/emdat_events_harmonised.csv  (for flood and storm counts)
        data/processed/country_warming.csv  (for country names)
Output: data/processed/panel_estimates.csv
        reports/panel_report.md
        reports/figures/fig5_5_panel_effects.{pdf,png}

Run from the repository root:
    python scripts/09_panel_models.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from climate_disasters import (
    cckp,
    panel_data,
    panel_models,
    panel_report,
    panel_specs,
    paths,
    plotting,
)

log = logging.getLogger("09_panel_models")


def shown(path: Path) -> Path:
    """Return path relative to the repository root when it lies inside it.

    Paths outside the repository are returned unchanged. Logging relative paths keeps the
    log readable.
    """
    return path.relative_to(paths.ROOT) if path.is_relative_to(paths.ROOT) else path


def main(table_path: Path, report_path: Path, figures: Path) -> None:
    """Build the panel, fit every model, and write the estimates, the figure and the report.

    Logs the sample, the dropped units, the main and negative-control estimates and the
    conditional-likelihood check, and warns if the results no longer show the pattern
    the report's interpretation was written for.
    """
    log.info("Reading the step 04 panel, CCKP temperature and precipitation, step 02 events")
    sample = panel_data.read_sample(pd.read_csv(paths.COUNTRY_YEAR_ANALYSIS))
    tas = cckp.tidy(cckp.validate(cckp.read_raw(paths.CCKP_RAW)))[["iso", "year", "tas"]]
    precipitation = cckp.annual_values(cckp.validate(cckp.read_raw(paths.CCKP_PR_RAW)), "pr")
    events = pd.read_csv(paths.EMDAT_HARMONISED)
    types = panel_data.type_counts(events, panel_data.TYPE_OUTCOMES)
    panel = panel_data.build(sample, tas, precipitation, types)

    sd = panel_data.within_sd(panel)
    estimates, extra = panel_specs.estimate(panel, sd)
    main_fit = extra["fits"][("main", "n_climate_related")]
    conditional = panel_models.conditional_check(
        panel, "n_climate_related", panel_specs.MAIN_REGRESSORS
    )
    warming = pd.read_csv(paths.COUNTRY_WARMING)
    units = set(panel["iso"])
    frozen = {
        name: {
            "repeats": panel_data.repeats(values, name, units),
            "typical_change": panel_data.typical_change(values, name, units),
        }
        for name, values in [("tas", tas), ("pr", precipitation)]
    }

    parts = {
        "estimates": estimates,
        "fits": extra["fits"],
        "top": extra["top"],
        "panel": panel,
        "sd": sd,
        "sd_one_way": panel_data.within_sd(panel, two_way=False),
        "tas_pr_correlation": panel_data.within_correlation(panel, "tas", "log_pr"),
        "conditional_difference": float(conditional["tas"] - main_fit.params["tas"]),
        "frozen": frozen,
        # Timor-Leste takes its ISO name over Natural Earth's "East Timor", as in step 08.
        "names": dict(zip(warming["iso"], warming["name"], strict=True)) | {"TLS": "Timor-Leste"},
    }

    log.info(
        "%d units, %d country-years; within-country sd %.3f °C",
        panel["iso"].nunique(),
        len(panel),
        sd,
    )
    for row in estimates.itertuples():
        log.info(
            "%-15s %-24s %-22s %-7s units %3d  IRR %.3f (%.3f to %.3f)",
            row.spec,
            row.outcome,
            row.term,
            row.covariance,
            row.n_units,
            row.irr,
            row.ci_low,
            row.ci_high,
        )
    log.info("conditional likelihood minus main fit: %.2e", parts["conditional_difference"])
    for name, found in frozen.items():
        table = found["repeats"]
        long_runs = table[table["longest"] >= panel_data.LONG_RUN]
        log.info(
            "%s repeats the previous year in %d country-years, %d units; long runs: %s",
            name,
            int(table["n_repeats"].sum()),
            len(table),
            dict(zip(long_runs["iso"], long_runs["run"], strict=True)),
        )
    failed = [k for k, v in panel_report.expected_pattern(parts).items() if not v]
    if failed:
        log.warning("interpretation left out of the report; pattern checks failed: %s", failed)

    table_path.parent.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(table_path, index=False)
    written = [table_path]
    written += plotting.save(
        plotting.panel_effects_figure(estimates), figures, "fig5_5_panel_effects"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(panel_report.render(parts))
    written.append(report_path)
    for path in written:
        log.info("Wrote %s", shown(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", type=Path, default=paths.PANEL_ESTIMATES)
    parser.add_argument("--report", type=Path, default=paths.PANEL_REPORT)
    parser.add_argument("--figures", type=Path, default=paths.FIGURES)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    # Matplotlib subsets fonts for the PDFs through fontTools, which logs every step at INFO.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    main(args.table, args.report, args.figures)
