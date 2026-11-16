"""Step 06: diagnose the 2025 baseline regression and write the diagnostics report.

Input:  data/processed/global_analysis.csv
Output: reports/diagnostics_report.md
        reports/figures/fig4_1_baseline_residuals.{pdf,png}
        reports/figures/fig4_2_residual_acf.{pdf,png}

Run from the repository root:
    python scripts/06_diagnostics.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from climate_disasters import diagnostics, paths, plotting, report

log = logging.getLogger("06_diagnostics")


def shown(path: Path) -> Path:
    """Return path relative to the repository root when it lies inside it.

    Paths outside the repository are returned unchanged. Logging relative paths keeps the log
    readable.
    """
    return path.relative_to(paths.ROOT) if path.is_relative_to(paths.ROOT) else path


def main(report_path: Path, figures: Path) -> None:
    """Diagnose the 2025 regression and write the report and Figures 4.1 and 4.2.

    Reads the step 04 global table, runs every diagnostic and logs the key results. The report goes
    to report_path and the figures to figures.
    """
    log.info("Reading %s", shown(paths.GLOBAL_ANALYSIS))
    global_analysis = pd.read_csv(paths.GLOBAL_ANALYSIS)

    fits = diagnostics.fit_baselines(global_analysis)
    stationarity = diagnostics.stationarity(global_analysis)
    parts = {
        "fits": fits,
        "summary": diagnostics.fit_summary(fits),
        "autocorrelation": diagnostics.autocorrelation(fits),
        "heteroskedasticity": diagnostics.heteroskedasticity(fits),
        "normality": diagnostics.normality(fits),
        "specification": diagnostics.specification(fits),
        "influence": diagnostics.influence(fits),
        "slopes": diagnostics.slope_inference(fits),
        "stationarity": stationarity,
        "verdicts": diagnostics.stationarity_verdicts(stationarity),
    }

    baseline = fits[diagnostics.BASELINE]
    check = report.ols(global_analysis[diagnostics.PREDICTOR], global_analysis["n_rows_total"])
    log.info(
        "2025 model: slope %.2f, intercept %.2f, R2 %.4f (step 05's numpy fit: %.2f, %.2f, %.4f)",
        baseline.params[diagnostics.PREDICTOR],
        baseline.params["const"],
        baseline.rsquared,
        check["slope"],
        check["intercept"],
        check["r_squared"],
    )

    tests = parts["autocorrelation"].set_index(["outcome", "window", "test"])
    slopes = parts["slopes"].set_index(["outcome", "window"])
    for outcome, window in fits:
        dw = tests.loc[(outcome, window, "Durbin-Watson"), "statistic"]
        bg = tests.loc[(outcome, window, "Breusch-Godfrey, lag 1"), "p_value"]
        s = slopes.loc[(outcome, window)]
        log.info(
            "%-26s %s  DW %.3f  BG(1) p %s  slope %8.2f  SE plain %6.2f  SE Newey-West %6.2f",
            outcome,
            window,
            dw,
            diagnostics.fmt_p(bg),
            s["slope"],
            s["se_ols"],
            s["se_hac"],
        )
    for row in parts["verdicts"].itertuples():
        log.info("stationarity %-26s %-18s %s", row.series, row.form, row.verdict)

    acf_table = diagnostics.residual_acf(baseline)
    written = []
    written += plotting.save(
        plotting.residuals_figure(baseline.years, baseline.resid),
        figures,
        "fig4_1_baseline_residuals",
    )
    written += plotting.save(plotting.acf_figure(acf_table), figures, "fig4_2_residual_acf")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(diagnostics.render(parts))
    written.append(report_path)
    for path in written:
        log.info("Wrote %s", shown(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=paths.DIAGNOSTICS_REPORT)
    parser.add_argument("--figures", type=Path, default=paths.FIGURES)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    # Matplotlib subsets fonts for the PDFs through fontTools, which logs every step at INFO.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    main(args.report, args.figures)
