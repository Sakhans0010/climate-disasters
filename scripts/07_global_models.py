"""Step 07: fit the corrected global models and write their estimates and report.

Input:  data/processed/global_analysis.csv
Output: data/processed/global_model_estimates.csv
        reports/global_models_report.md
        reports/figures/fig5_1_anomaly_effects.{pdf,png}
        reports/figures/fig5_2_out_of_sample.{pdf,png}

Run from the repository root:
    python scripts/07_global_models.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from climate_disasters import (
    diagnostics,
    global_models,
    global_models_report,
    global_out_of_sample,
    global_trends,
    paths,
    plotting,
)

log = logging.getLogger("07_global_models")


def shown(path: Path) -> Path:
    """Return path relative to the repository root when it lies inside it.

    Paths outside the repository are returned unchanged. Logging relative paths keeps the
    log readable.
    """
    return path.relative_to(paths.ROOT) if path.is_relative_to(paths.ROOT) else path


def main(estimates_path: Path, report_path: Path, figures: Path) -> None:
    """Fit every global model, write the estimates, figures and report, and log the results.

    Reads the step 04 global table. Logs the year-anomaly correlation, the main and
    negative-control estimates, the out-of-sample errors and any fit that did not
    converge, and warns if the estimates no longer show the pattern the report's
    interpretation was written for.
    """
    log.info("Reading %s", shown(paths.GLOBAL_ANALYSIS))
    global_analysis = pd.read_csv(paths.GLOBAL_ANALYSIS)

    correlation = global_models.year_anomaly_correlation(global_analysis)
    estimates = global_models.estimates(global_analysis)
    predictions = global_out_of_sample.out_of_sample_predictions(global_analysis)
    errors = global_out_of_sample.out_of_sample_errors(predictions)

    for row in correlation.itertuples():
        log.info("correlation of year and anomaly, %s: %.3f", row.window, row.correlation)
    primary = estimates[estimates["outcome"] == global_trends.PRIMARY_OUTCOME]
    shown_models = [
        "nb_prespecified",
        "nb_main",
        "stacked_main",
        "first_differences",
        "arima_errors",
    ]
    for row in primary[primary["model"].isin(shown_models)].itertuples():
        detail = row.trend if isinstance(row.trend, str) else row.arima_order
        log.info(
            "%-17s %-22s %s  %-9s %s  p %s",
            row.model,
            row.group,
            row.window,
            detail if isinstance(detail, str) else "",
            global_models_report.ci(row),
            diagnostics.fmt_p(row.p_value),
        )
    for row in errors.itertuples():
        log.info(
            "out of sample %-16s %-17s MAE %7.1f  RMSE %7.1f",
            row.group,
            row.model,
            row.mae,
            row.rmse,
        )
    not_converged = estimates[~estimates["converged"].astype(bool)]
    for row in not_converged.drop_duplicates(["outcome", "group", "window", "trend"]).itertuples():
        log.info("did not converge: %s %s %s %s", row.outcome, row.group, row.window, row.trend)
    failed = [
        name
        for name, holds in global_models_report.expected_pattern(estimates).items()
        if not holds
    ]
    if failed:
        log.warning("interpretation left out of the report; pattern checks failed: %s", failed)

    estimates_path.parent.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(estimates_path, index=False)

    written = [estimates_path]
    written += plotting.save(
        plotting.anomaly_effects_figure(primary), figures, "fig5_1_anomaly_effects"
    )
    written += plotting.save(
        plotting.out_of_sample_figure(predictions), figures, "fig5_2_out_of_sample"
    )

    parts = {
        "global_analysis": global_analysis,
        "estimates": estimates,
        "correlation": correlation,
        "oos_predictions": predictions,
        "oos_errors": errors,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(global_models_report.render(parts))
    written.append(report_path)
    for path in written:
        log.info("Wrote %s", shown(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--estimates", type=Path, default=paths.GLOBAL_MODEL_ESTIMATES)
    parser.add_argument("--report", type=Path, default=paths.GLOBAL_MODELS_REPORT)
    parser.add_argument("--figures", type=Path, default=paths.FIGURES)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    # Matplotlib subsets fonts for the PDFs through fontTools, which logs every step at INFO.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    main(args.estimates, args.report, args.figures)
