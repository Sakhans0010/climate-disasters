"""The global models report (reports/global_models_report.md) for step 07.

Every number comes from the estimates table. The interpretive sentences depend on facts
that expected_pattern checks. If a later run breaks one, the report says the
interpretation needs revising instead of printing text that no longer fits.
"""

from __future__ import annotations

import pandas as pd

from climate_disasters import diagnostics, report
from climate_disasters.global_count_models import ALPHA
from climate_disasters.global_time_series import ARIMA_D, ARIMA_MAX_ORDER
from climate_disasters.global_trends import (
    EXTENDED_SPLINES,
    EXTENDED_WINDOW,
    GROUP_LABELS,
    GROUPS,
    PREDICTOR,
    PRESPECIFIED_TREND,
    PRIMARY_OUTCOME,
    TREND_CANDIDATES,
    WINDOWS,
    outcome_column,
    window_data,
)

TREND_LABELS = {
    "linear": "Linear",
    "quadratic": "Quadratic",
    **{f"spline_{k}": f"Spline, {k} df" for k in range(3, 11)},
}


MODEL_LABELS = {
    "linear_2025": "2025 linear model",
    "trend_only_nb": "Trend only (NB, linear trend)",
    "trend_anomaly_nb": "Trend + anomaly (NB, linear trend)",
    "naive": "Naive (2000 value repeated)",
}


def fmt_interval(effect: float, low: float, high: float, digits: int = 2) -> str:
    """Return an estimate with its 95% interval, such as 1.11 (0.67 to 1.82)."""
    return f"{effect:,.{digits}f} ({low:,.{digits}f} to {high:,.{digits}f})"


def fmt_percent(row) -> str:
    """Return a per cent change with its 95% interval, such as +127% (+40% to +268%)."""
    return f"{row.effect:+.0f}% ({row.ci_low:+.0f}% to {row.ci_high:+.0f}%)"


def ci(row, digits: int = 2) -> str:
    """Return a row's effect with its 95% interval, as fmt_interval does."""
    return fmt_interval(row.effect, row.ci_low, row.ci_high, digits)


def _excludes(row, null: float) -> bool:
    return row.ci_low > null or row.ci_high < null


def _pick(table: pd.DataFrame, **where) -> pd.DataFrame:
    for column, value in where.items():
        table = table[table[column] == value]
    return table


def _one(table: pd.DataFrame, **where):
    rows = _pick(table, **where)
    assert len(rows) == 1, where
    return next(rows.itertuples())


def expected_pattern(estimates: pd.DataFrame) -> dict[str, bool]:
    """Return the facts the report's interpretive paragraphs rely on, each true or false.

    The interpretation was written after seeing the final estimates. render prints it
    only when every fact still holds, so a change in the data cannot leave the report
    asserting a pattern the numbers no longer show.
    """
    events = _pick(estimates, outcome=PRIMARY_OUTCOME)
    sens = _pick(events, model="nb_trend_sensitivity")
    climate_full = _pick(sens, group="climate_related", window="1901-2021")
    splines = climate_full[climate_full["trend"].str.startswith("spline")]
    rigid = climate_full[climate_full["trend"].isin(["linear", "quadratic"])]
    climate_recent = _pick(sens, group="climate_related", window="2000-2021")
    changes = events[events["model"].isin(["first_differences", "arima_errors"])]
    stacked_recent = _pick(events, model="stacked_sensitivity", window="2000-2021")
    rows = _pick(estimates, outcome="rows")
    rows_sens = _pick(rows, model="nb_trend_sensitivity")
    log_events = _pick(events, model="log_first_differences")
    stacked_log = _pick(events, model="stacked_log_first_differences")
    return {
        "climate full window: main interval includes 1": not _excludes(
            _one(events, model="nb_main", group="climate_related", window="1901-2021"), 1
        ),
        "climate full window: every spline interval includes 1": not any(
            _excludes(r, 1) for r in splines.itertuples()
        ),
        "climate full window: linear and quadratic below 1": bool((rigid["ci_high"] < 1).all()),
        "climate 2000-2021: every trend above 1": bool((climate_recent["ci_low"] > 1).all()),
        "geophysical: main interval includes 1 in both windows": not any(
            _excludes(r, 1)
            for r in _pick(events, model="nb_main", group="geophysical").itertuples()
        ),
        "negative control: main ratio includes 1 in both windows": not any(
            _excludes(r, 1) for r in _pick(events, model="stacked_main").itertuples()
        ),
        "change models: climate above 0 in both windows": bool(
            (_pick(changes, group="climate_related")["ci_low"] > 0).all()
        ),
        "change models: geophysical includes 0 in both windows": not any(
            _excludes(r, 0) for r in _pick(changes, group="geophysical").itertuples()
        ),
        "geophysical: some trend gives an interval excluding 1": any(
            _excludes(r, 1) for r in _pick(sens, group="geophysical").itertuples()
        ),
        "negative control 2000-2021: only the three most flexible splines exclude 1, none "
        "favoured by AIC": set(stacked_recent.loc[stacked_recent["ci_low"] > 1, "trend"])
        == set(TREND_CANDIDATES[-3:])
        and not (stacked_recent["ci_high"] < 1).any()
        and bool(
            (
                stacked_recent.loc[
                    stacked_recent["trend"].isin(TREND_CANDIDATES[-3:]), "aic_trend_only"
                ]
                > stacked_recent["aic_trend_only"].min()
            ).all()
        ),
        "rows: geophysical 2000-2021 NB never converges": not _pick(
            rows_sens, group="geophysical", window="2000-2021"
        )["converged"]
        .astype(bool)
        .any(),
        "rows: geophysical 2000-2021 first differences below 0": _one(
            rows, model="first_differences", group="geophysical", window="2000-2021"
        ).ci_high
        < 0,
        "rows: climate ARIMA intervals include 0 in both windows": not any(
            _excludes(r, 0)
            for r in _pick(rows, model="arima_errors", group="climate_related").itertuples()
        ),
        "log changes 1901-2021: both groups include 0": not any(
            _excludes(r, 0) for r in _pick(log_events, window="1901-2021").itertuples()
        ),
        "log changes 2000-2021: climate above 0, geophysical includes 0": (
            _one(log_events, group="climate_related", window="2000-2021").ci_low > 0
            and not _excludes(_one(log_events, group="geophysical", window="2000-2021"), 0)
        ),
        "log changes 2000-2021: geophysical estimate below 0": _one(
            log_events, group="geophysical", window="2000-2021"
        ).effect
        < 0,
        "year-to-year negative control: above 0 over 2000-2021, includes 0 over 1901-2021": (
            _one(stacked_log, window="2000-2021").ci_low > 0
            and not _excludes(_one(stacked_log, window="1901-2021"), 0)
        ),
        "rows: geophysical log change 2000-2021 below 0": _one(
            _pick(rows, model="log_first_differences"), group="geophysical", window="2000-2021"
        ).ci_high
        < 0,
    }


def render(parts: dict) -> str:
    """Return the global models report as markdown.

    Takes the dict the script computed: the estimates table, the year-anomaly
    correlations, and the out-of-sample predictions and errors. Every number in the text
    comes from parts. The interpretive paragraphs appear only while expected_pattern
    holds. Otherwise the report says the interpretation needs revising.
    """
    est = parts["estimates"]
    events = _pick(est, outcome=PRIMARY_OUTCOME)
    rows_outcome = _pick(est, outcome="rows")
    correlation = parts["correlation"].set_index("window")["correlation"]
    errors, predictions = parts["oos_errors"], parts["oos_predictions"]
    pattern = expected_pattern(est)
    pattern_holds = all(pattern.values())

    r_full, r_recent = correlation["1901-2021"], correlation["2000-2021"]

    pre = _pick(events, model="nb_prespecified")
    main = _pick(events, model="nb_main")
    check_rows = []
    for row in pre.itertuples():
        chosen = _one(main, group=row.group, window=row.window)
        check_rows.append(
            {
                "Group": GROUP_LABELS[row.group],
                "Window": row.window,
                "IRR per °C, linear trend": ci(row),
                "AIC with anomaly, linear trend": f"{row.aic:.1f}",
                "AIC with anomaly, selected trend": (
                    f"{chosen.aic:.1f} ({TREND_LABELS[chosen.trend]})"
                ),
                "Pearson ACF lag 1": f"{row.acf_lag1:.2f}",
                "Ljung-Box p, lag 10": diagnostics.fmt_p(row.ljung_box_p_lag10),
            }
        )
    linear_table = pd.DataFrame(check_rows)

    main_table = pd.DataFrame(
        [
            {
                "Group": GROUP_LABELS[r.group],
                "Window": r.window,
                "Selected trend": TREND_LABELS[r.trend],
                "IRR per °C (95% CI)": ci(r),
                "p": diagnostics.fmt_p(r.p_value),
                "α": f"{r.alpha:.3f}",
                "Pearson ACF lag 1": f"{r.acf_lag1:.2f}",
                "Ljung-Box p, lag 10": diagnostics.fmt_p(r.ljung_box_p_lag10),
            }
            for r in main.itertuples()
        ]
    )

    sens = _pick(events, model="nb_trend_sensitivity")
    sensitivity_table = pd.DataFrame(
        [
            {
                "Group": GROUP_LABELS[r.group],
                "Window": r.window,
                "Trend": TREND_LABELS[r.trend]
                + (" (selected)" if r.trend == r.selected_trend else ""),
                "AIC, trend only": f"{r.aic_trend_only:.1f}"
                + ("" if r.trend_only_converged else "*"),
                "IRR per °C (95% CI)": ci(r) + ("" if r.converged else "*"),
                "p": diagnostics.fmt_p(r.p_value),
            }
            for r in sens.itertuples()
        ]
    )

    def summary(group, window):
        rows = _pick(sens, group=group, window=window)
        above = int((rows["ci_low"] > 1).sum())
        below = int((rows["ci_high"] < 1).sum())
        return rows["effect"].min(), rows["effect"].max(), above, below, len(rows)

    lines_sensitivity = []
    for group in GROUPS:
        for window in WINDOWS:
            low, high, above, below, total = summary(group, window)
            lines_sensitivity.append(
                f"{GROUP_LABELS[group]} events, {window}: IRR from {low:.2f} to {high:.2f}; "
                f"interval above 1 under {above} of {total} trends, below 1 under {below}."
            )

    stacked = _pick(events, model="stacked_sensitivity")
    stacked_table = pd.DataFrame(
        [
            {
                "Window": r.window,
                "Trend": TREND_LABELS[r.trend]
                + (" (selected)" if r.trend == r.selected_trend else ""),
                "AIC, trend only": f"{r.aic_trend_only:.1f}"
                + ("" if r.trend_only_converged else "*"),
                "Ratio of IRRs (95% CI)": ci(r) + ("" if r.converged else "*"),
                "p": diagnostics.fmt_p(r.p_value),
            }
            for r in stacked.itertuples()
        ]
    )
    stacked_main = _pick(events, model="stacked_main")

    changes = events[events["model"].isin(["first_differences", "arima_errors"])]
    change_table = pd.DataFrame(
        [
            {
                "Model": "First differences" if r.model == "first_differences" else "ARIMA errors",
                "Group": GROUP_LABELS[r.group],
                "Window": r.window,
                "Order": r.arima_order if isinstance(r.arima_order, str) else "",
                "Events per °C (95% CI)": ci(r, 1),
                "p": diagnostics.fmt_p(r.p_value),
                "Ljung-Box p, lag 10": diagnostics.fmt_p(r.ljung_box_p_lag10),
            }
            for r in changes.itertuples()
        ]
    )

    error_table = pd.DataFrame(
        [
            {
                "Group": GROUP_LABELS[r.group],
                "Model": MODEL_LABELS[r.model],
                "MAE": f"{r.mae:.1f}",
                "RMSE": f"{r.rmse:.1f}",
            }
            for r in errors.itertuples()
        ]
    )
    climate_errors = _pick(errors, group="climate_related").set_index("model")
    best_climate = climate_errors["mae"].idxmin()
    trend_only_2021 = _one(predictions, group="climate_related", model="trend_only_nb", year=2021)
    observed_recent = _pick(predictions, group="climate_related", model="naive")["observed"]

    rows_order = [
        "nb_main",
        "first_differences",
        "arima_errors",
        "log_first_differences",
        "stacked_main",
        "stacked_log_first_differences",
    ]
    sensitivity_rows = (
        rows_outcome[rows_outcome["model"].isin(rows_order)]
        .assign(order=lambda t: t["model"].map(rows_order.index))
        .sort_values("order", kind="stable")
    )
    rows_table = pd.DataFrame(
        [
            {
                "Model": {
                    "nb_main": "NB, selected trend (IRR)",
                    "first_differences": "First differences (per °C)",
                    "arima_errors": "ARIMA errors (per °C)",
                    "stacked_main": "Negative control (ratio of IRRs)",
                    "log_first_differences": "Log first differences (% per °C)",
                    "stacked_log_first_differences": "Negative control, year to year (%)",
                }[r.model],
                "Group": GROUP_LABELS[r.group],
                "Window": r.window,
                "Estimate (95% CI)": (
                    fmt_percent(r)
                    if r.scale.startswith("percent")
                    else fmt_interval(
                        r.effect, r.ci_low, r.ci_high, 2 if r.scale != "events per °C" else 1
                    )
                )
                + ("" if r.converged else "*"),
                "p": diagnostics.fmt_p(r.p_value),
            }
            for r in sensitivity_rows.itertuples()
        ]
    )

    failed_fits = est[
        ~est["converged"].astype(bool)
        & est["model"].isin(
            ["nb_trend_sensitivity", "stacked_sensitivity", "first_differences", "arima_errors"]
        )
    ]
    failed_where = sorted({(r.group, r.window) for r in failed_fits.itertuples()})
    where_text = " and ".join(f"{GROUP_LABELS[g].lower()} events over {w}" for g, w in failed_where)
    events_sens_failed = sorted(
        {(r.group, r.window) for r in _pick(sens, converged=False).itertuples()}
    )
    main_failed = _pick(events, converged=False)
    main_failed = main_failed[main_failed["model"].isin(["nb_main", "stacked_main"])]
    if failed_fits.empty:
        convergence_text = "Every fit converged."
    else:
        at_bound = bool((failed_fits["alpha"].dropna() < 1e-3).all())
        convergence_text = (
            f"{len(failed_fits)} fits did not converge, all of them for {where_text}"
            + (
                ", where the negative binomial's dispersion is at its lower bound of 0"
                if at_bound
                else ""
            )
            + ". They are marked in the tables. "
            + (
                "None of them is a main specification for distinct events."
                if main_failed.empty
                else "Some are main specifications for distinct events, so those estimates "
                "need care."
            )
        )
    sensitivity_intro_failed = (
        ", which happens for "
        + " and ".join(f"{GROUP_LABELS[g].lower()} events over {w}" for g, w in events_sens_failed)
        if events_sens_failed
        else ""
    )

    def ljung(row):
        return diagnostics.fmt_p(row.ljung_box_p_lag10)

    recent_linear = []
    for group in GROUPS:
        linear_row = _one(pre, group=group, window="2000-2021")
        chosen_row = _one(main, group=group, window="2000-2021")
        if chosen_row.trend == PRESPECIFIED_TREND:
            recent_linear.append(
                f"for {GROUP_LABELS[group].lower()} events it is the selected trend"
            )
        else:
            recent_linear.append(
                f"for {GROUP_LABELS[group].lower()} events its AIC is only "
                f"{linear_row.aic - chosen_row.aic:.1f} higher than the selected trend's"
            )
    recent_joined = ", and ".join(recent_linear)
    recent_linear_text = (
        "Over 2000-2021 the linear trend fits well. "
        + recent_joined[0].upper()
        + recent_joined[1:]
        + "."
    )

    residual_sentences = " ".join(
        f"For {GROUP_LABELS[r.group].lower()} events over 1901-2021 the selected model's "
        "Pearson residuals "
        + ("pass" if r.ljung_box_p_lag10 >= ALPHA else "fail")
        + f" the Ljung-Box test at lag 10 (p {ljung(r)}, lag-1 autocorrelation {r.acf_lag1:.2f})."
        for r in _pick(main, window="1901-2021").itertuples()
    )
    fd_full = _pick(changes, model="first_differences", window="1901-2021")
    fd_failing = [r for r in fd_full.itertuples() if r.ljung_box_p_lag10 < ALPHA]
    arima_passes = bool((_pick(changes, model="arima_errors")["ljung_box_p_lag10"] >= ALPHA).all())
    fd_residual_text = (
        "The first-difference residuals for 1901-2021 remain autocorrelated for "
        + " and ".join(
            f"{GROUP_LABELS[r.group].lower()} events (Ljung-Box p {ljung(r)} at lag 10)"
            for r in fd_failing
        )
        + ", which the Newey-West errors allow for. "
        if fd_failing
        else "The first-difference residuals for 1901-2021 pass the Ljung-Box test at lag 10. "
    ) + (
        "The ARIMA-error residuals pass the Ljung-Box test at lag 10 in every case."
        if arima_passes
        else "Some ARIMA-error residuals fail the Ljung-Box test at lag 10."
    )
    boundary = _pick(main, trend=TREND_CANDIDATES[-1])
    boundary_text = (
        "For "
        + " and ".join(
            f"{GROUP_LABELS[r.group].lower()} events over {r.window}" for r in boundary.itertuples()
        )
        + " the rule picks the most flexible candidate, a spline with "
        + f"{TREND_CANDIDATES[-1].removeprefix('spline_')} df, "
        "so a still more flexible trend might fit better. The candidate set has not been "
        "widened. Splines with 7 to 10 df are fitted separately below as a sensitivity check."
        if not boundary.empty
        else ""
    )

    climate_pre_full = _one(pre, group="climate_related", window="1901-2021")
    climate_main_full = _one(main, group="climate_related", window="1901-2021")
    geo_pre_full = _one(pre, group="geophysical", window="1901-2021")
    geo_main_full = _one(main, group="geophysical", window="1901-2021")
    climate_main_recent = _one(main, group="climate_related", window="2000-2021")
    geo_main_recent = _one(main, group="geophysical", window="2000-2021")
    stacked_full = _one(stacked_main, window="1901-2021")
    stacked_recent = _one(stacked_main, window="2000-2021")
    fd_climate_full = _one(
        changes, model="first_differences", group="climate_related", window="1901-2021"
    )
    fd_climate_recent = _one(
        changes, model="first_differences", group="climate_related", window="2000-2021"
    )
    arima_climate_full = _one(
        changes, model="arima_errors", group="climate_related", window="1901-2021"
    )
    arima_climate_recent = _one(
        changes, model="arima_errors", group="climate_related", window="2000-2021"
    )

    recent_effects = _pick(sens, group="climate_related", window="2000-2021")["effect"]
    recent_range = (recent_effects.min(), recent_effects.max())

    climate_ljung, geo_ljung = ljung(climate_pre_full), ljung(geo_pre_full)
    linear_ljung_text = (
        f"Ljung-Box p {climate_ljung} at lag 10 for both"
        if climate_ljung == geo_ljung
        else f"Ljung-Box p {climate_ljung} and {geo_ljung} at lag 10"
    )

    extended = _pick(events, model="nb_extended_splines")
    stacked_extended = _pick(events, model="stacked_extended_splines")
    last_candidate = TREND_CANDIDATES[-1]
    beyond = {
        "climate_related": pd.concat(
            [
                _pick(sens, group="climate_related", window=EXTENDED_WINDOW, trend=last_candidate),
                _pick(extended, group="climate_related"),
            ]
        ),
        "geophysical": pd.concat(
            [
                _pick(sens, group="geophysical", window=EXTENDED_WINDOW, trend=last_candidate),
                _pick(extended, group="geophysical"),
            ]
        ),
        "climate_vs_geophysical": pd.concat(
            [
                _pick(stacked, window=EXTENDED_WINDOW, trend=last_candidate),
                stacked_extended,
            ]
        ),
    }
    extended_table = pd.DataFrame(
        [
            {
                "Estimate": "Ratio of IRRs (stacked)"
                if key == "climate_vs_geophysical"
                else f"IRR, {GROUP_LABELS[key].lower()}",
                "Trend": TREND_LABELS[r.trend]
                + (" (largest candidate)" if r.trend == last_candidate else ""),
                "AIC, trend only": f"{r.aic_trend_only:.1f}"
                + ("" if r.trend_only_converged else "*"),
                "Estimate per °C (95% CI)": ci(r) + ("" if r.converged else "*"),
                "p": diagnostics.fmt_p(r.p_value),
            }
            for key, rows in beyond.items()
            for r in rows.itertuples()
        ]
    )
    beyond_names = {
        "climate_related": "the climate-related rate ratio",
        "geophysical": "the geophysical rate ratio",
        "climate_vs_geophysical": "the stacked ratio of rate ratios",
    }
    stable = {}
    beyond_sentences = []
    for key, rows in beyond.items():
        excluding = [TREND_LABELS[r.trend] for r in rows.itertuples() if _excludes(r, 1)]
        stable[key] = not excluding
        beyond_sentences.append(
            f"From {last_candidate.removeprefix('spline_')} to "
            f"{EXTENDED_SPLINES[-1].removeprefix('spline_')} df {beyond_names[key]} ranges from "
            f"{rows['effect'].min():.2f} to {rows['effect'].max():.2f}"
            + (
                ", and every interval includes 1."
                if not excluding
                else f", but the interval excludes 1 under {', '.join(excluding).lower()}."
            )
        )
    model_names = {
        "climate_related": "climate-related events",
        "geophysical": "geophysical events",
        "climate_vs_geophysical": "the stacked model",
    }
    aic_sentences = []
    for key, rows in beyond.items():
        best = rows.loc[rows["aic_trend_only"].idxmin()]
        if best["trend"] != last_candidate:
            at_candidate = _one(rows, trend=last_candidate).aic_trend_only
            aic_sentences.append(
                f"for {model_names[key]} the trend-only AIC is lowest at "
                f"{best['trend'].removeprefix('spline_')} df ({best['aic_trend_only']:.1f}, "
                f"against {at_candidate:.1f} at {last_candidate.removeprefix('spline_')} df)"
            )
    aic_joined = "; ".join(aic_sentences)
    aic_text = (
        "Had these splines been candidates, the rule would have chosen differently. "
        + aic_joined[:1].upper()
        + aic_joined[1:]
        + ". They were added only to test stability, and the main specification is unchanged."
        if aic_sentences
        else "The trend-only AIC is lowest at 6 df in every case, so the rule's choice would "
        "not change had these splines been candidates."
    )
    stable_text = (
        "The climate-related estimate and the stacked negative-control test are stable "
        "beyond 6 df, so the full-record conclusion does not depend on where the candidate "
        "set stopped."
        if stable["climate_related"] and stable["climate_vs_geophysical"]
        else "The climate-related estimate or the stacked test is not stable beyond 6 df, so "
        "the full-record conclusion depends on how flexible the trend is allowed to be."
    )

    global_analysis = parts["global_analysis"]
    full_data = window_data(global_analysis, "1901-2021")
    recent_data = window_data(global_analysis, "2000-2021")
    size_ratio = (
        recent_data["n_events_climate_related"].sum() / recent_data["n_events_geophysical"].sum()
    )
    log_a = _pick(events, model="log_first_differences")
    log_b = _pick(events, model="log1p_first_differences")
    stacked_a = _pick(events, model="stacked_log_first_differences")
    stacked_b = _pick(events, model="stacked_log1p_first_differences")
    dropped_parts = []
    for group in GROUPS:
        row = _one(log_a, group=group, window="1901-2021")
        if row.n_dropped:
            zero_years = full_data.loc[
                full_data[outcome_column(PRIMARY_OUTCOME, group)] == 0, "year"
            ]
            dropped_parts.append(
                f"{int(row.n_dropped)} of {int(row.n + row.n_dropped)} for "
                f"{GROUP_LABELS[group].lower()} "
                f"events ({row.dropped_differences}, with no events in "
                f"{', '.join(str(y) for y in zero_years)})"
            )
    recent_dropped = int(_pick(log_a, window="2000-2021")["n_dropped"].sum())
    dropped_text = (
        "A year with no recorded event has no log count, so the differences that touch it are "
        "dropped: "
        + " and ".join(dropped_parts)
        + (
            ", all over 1901-2021. Every year of 2000-2021 has recorded events."
            if recent_dropped == 0
            else "."
        )
        if dropped_parts
        else "No year has a zero count, so no difference is dropped."
    )
    relative_rows = []
    agreements = []
    for key, table_a, table_b in [
        ("climate_related", log_a, log_b),
        ("geophysical", log_a, log_b),
        ("climate_vs_geophysical", stacked_a, stacked_b),
    ]:
        for window in WINDOWS:
            a = _one(table_a, group=key, window=window)
            b = _one(table_b, group=key, window=window)
            agreements.append(
                (a.effect > 0) == (b.effect > 0) and _excludes(a, 0) == _excludes(b, 0)
            )
            relative_rows.append(
                {
                    "Estimate": "Negative control, year to year"
                    if key == "climate_vs_geophysical"
                    else GROUP_LABELS[key],
                    "Window": window,
                    "% per °C, zero years dropped (95% CI)": fmt_percent(a),
                    "p": diagnostics.fmt_p(a.p_value),
                    "Differences used": f"{int(a.n)}",
                    "Check: log(count + 1) (95% CI)": fmt_percent(b),
                }
            )
    relative_table = pd.DataFrame(relative_rows)
    agreement_text = (
        "The log(count + 1) check agrees with the main version in direction and in whether "
        "the interval excludes 0 in every case."
        if all(agreements)
        else "The log(count + 1) check does not agree with the main version in every case, "
        "so the treatment of zero years matters. The table shows where."
    )
    climate_log_recent = _one(log_a, group="climate_related", window="2000-2021")
    geo_log_recent = _one(log_a, group="geophysical", window="2000-2021")
    climate_log_full = _one(log_a, group="climate_related", window="1901-2021")
    stacked_log_recent = _one(stacked_a, window="2000-2021")
    rows_geo_log = _one(
        _pick(rows_outcome, model="log_first_differences"), group="geophysical", window="2000-2021"
    )
    change_sd = recent_data[PREDICTOR].diff().std()
    typical = 100 * ((1 + climate_log_recent.effect / 100) ** change_sd - 1)
    typical_text = (
        "Year-to-year changes in the anomaly are small, with a standard deviation of "
        f"{change_sd:.2f} °C over 2000-2021, so the climate-related estimate for that window "
        f"amounts to about {typical:+.0f}% for a typical year-to-year change."
    )

    if pattern_holds:
        relative_text = [
            "On this scale the full-record association disappears. Over 1901-2021 neither "
            "group's interval excludes 0. The early decades, with a handful of events a year, "
            "give noisy log changes, and the residuals stay autocorrelated (Ljung-Box p "
            f"{diagnostics.fmt_p(climate_log_full.ljung_box_p_lag10)} at lag 10 for "
            "climate-related events). The events-per-°C association over 1901-2021 therefore "
            "rests on the large absolute changes of recent decades rather than on a relative "
            "response that holds across the record.",
            "",
            f"Over 2000-2021 climate-related events change by {fmt_percent(climate_log_recent)} "
            f"per °C and geophysical events by {fmt_percent(geo_log_recent)}, and the "
            "year-to-year negative-control test finds the climate-related response larger, by "
            f"{fmt_percent(stacked_log_recent)}. Unlike the stacked count model under its "
            "selected trend, this test separates the groups, and three cautions apply. Part of "
            "the difference comes from a geophysical estimate below 0, which cannot be a real "
            "effect of temperature. With country-event rows that estimate is "
            f"{fmt_percent(rows_geo_log)}, an interval entirely below 0. The window is 22 "
            "years. And an association between year-to-year changes says nothing about "
            "whether warming drives the long-run rise in recorded events.",
        ]
        rows_text = (
            "The pattern is close to that for distinct events, with three differences, and a "
            "fourth on the relative scale. For geophysical rows over 2000-2021 "
            "the negative binomial does not "
            "converge under any trend, again because the counts are no more dispersed than a "
            "Poisson count, and the first-difference estimate is negative with an interval "
            "below 0. That is a negative-control failure in the opposite direction, and a "
            "reminder of how little 22 years can settle. And the ARIMA-error estimates for "
            "climate-related rows have intervals that include 0 in both windows. On the relative "
            "scale the geophysical decline over 2000-2021 has an interval below 0, as noted above."
        )
        rq1 = [
            "Read across the table, the answer to RQ1 at the global level depends on the window. "
            f"Over 1901-2021 year and anomaly are correlated at {r_full:.3f}, so a straight "
            f"line in time already accounts for {100 * r_full**2:.0f}% of the anomaly's "
            "variance, and a trend flexible enough to follow the history of recording leaves "
            "the anomaly little of its own to explain. The two rigid trends, which AIC "
            "rejects, put the climate-related rate ratio below 1, an implausible fall in events "
            "with warming that comes from the trend's misfit. Every spline trend gives an "
            "interval that includes 1. Over the full record, then, these data do not separate "
            "an effect of temperature on recorded climate-related events from the growth of "
            "recording. The result is no detectable effect, which is not evidence of no "
            "effect.",
            "",
            "Over 2000-2021 the climate-related rate ratio is above 1 under every trend, with "
            "every interval excluding 1, so climate-related events were recorded more often in "
            "years when the anomaly was above its trend. Three things limit this. The window is "
            f"22 years and year and anomaly are still correlated at {r_recent:.3f}. The size "
            f"of the ratio depends on the trend: from {recent_range[0]:.2f} to "
            f"{recent_range[1]:.2f} across the six trends, and {climate_main_recent.effect:.2f} "
            "under the selected one. "
            "And, as the negative control below shows, the stacked test does not find the "
            "climate-related association larger than the geophysical one under the selected "
            "trend.",
        ]
        rq2 = [
            "Under the selected trends the geophysical rate ratio is close to 1 in both "
            f"windows, {ci(geo_main_full)} "
            "over 1901-2021 and "
            f"{ci(geo_main_recent)} "
            "over 2000-2021, which is what a method that separates temperature from recording "
            "should give. It does not hold under every trend. The sensitivity table shows "
            "trends under which temperature appears to change the number of earthquakes and "
            "eruptions recorded, which cannot be a real effect and shows how far an apparent "
            "anomaly effect can come from the choice of trend alone.",
            "",
            "The stacked test asks directly whether temperature relates to climate-related "
            "counts more than to geophysical ones. Under the selected trend the ratio of rate "
            f"ratios is {ci(stacked_full)} "
            "over 1901-2021 and "
            f"{ci(stacked_recent)} "
            "over 2000-2021. Neither interval excludes 1. Over 2000-2021 the ratio exceeds 1 "
            "with an interval above 1 only under the three most flexible splines, which the "
            "trend-only AIC does not favour. At the global level, then, the negative control "
            "does not confirm a climate-specific association with temperature.",
        ]
        change_text = (
            "Both models of year-to-year change find that climate-related counts rise in years "
            "when the anomaly rises, in both windows. First differences give "
            f"{ci(fd_climate_full, 1)} "
            "events per °C over 1901-2021 and "
            f"{ci(fd_climate_recent, 1)} "
            "over 2000-2021, and the ARIMA-error models "
            f"{ci(arima_climate_full, 1)} "
            "and "
            f"{ci(arima_climate_recent, 1)}. "
            "Geophysical counts show no such association. Differencing removes the shared "
            "trend, so this is evidence about year-to-year variation. Years warmer than the one "
            "before have more recorded climate-related events. It is not evidence that the "
            "long-run rise in recorded events is caused by warming, and it cannot say whether "
            "temperature itself or conditions that come with warm years, such as El Niño, are "
            "responsible."
        )
    else:
        revise = (
            "The estimates no longer show the pattern this interpretation was written for, so "
            "it has been left out and needs revising. The checks that failed: "
            + "; ".join(k for k, v in pattern.items() if not v)
            + "."
        )
        rq1, rq2, change_text, rows_text = [revise], [revise], revise, revise
        relative_text = [revise]

    lines = [
        "# Corrected global models",
        "",
        "This report is generated by `scripts/07_global_models.py` from "
        "`data/processed/global_analysis.csv`. Change the code rather than editing this file, "
        "which is overwritten on every run. All estimates are in "
        "`data/processed/global_model_estimates.csv`.",
        "",
        "Step 06 showed that the 2025 regression of disaster counts on temperature cannot be "
        "trusted. Both series trend, its errors are autocorrelated, and it fits a straight "
        "line to a count. This step fits models that address each of those problems and uses "
        "them to answer RQ1 (is warming associated with recorded climate-related disasters "
        "once the growth of reporting is allowed for?) and RQ2 (does the same method find no "
        "association for geophysical disasters, which temperature cannot cause?). Every model "
        "is fitted to climate-related and geophysical events separately and over two windows, "
        "1901-2021 and 2000-2021. The outcome is the number of distinct events per year, and "
        "country-event rows are a sensitivity check at the end.",
        "",
        "## The main model",
        "",
        "The main model is a negative binomial (NB2) regression of yearly distinct events on a "
        "year trend and the NOAA anomaly. Its result is an incidence rate ratio (IRR) per 1 °C "
        "with a 95% interval from Newey-West standard errors, which allow for autocorrelated "
        "errors. The trend is chosen separately for each group and window by AIC among "
        "trend-only models: linear, quadratic, and natural cubic splines with 3 to 6 degrees "
        "of freedom. The anomaly never enters those fits, so the choice of trend cannot favour "
        "any particular anomaly effect. The anomaly is then added to the chosen trend.",
        "",
        "This rule was adopted after exploratory fits, not before. The trend specified in "
        "advance was a straight line on the log scale. Exploratory fits showed that it cannot "
        "follow the rise and later plateau of recorded events, that AIC rejects it heavily, "
        "and that the anomaly's estimated effect moved with the trend. A rule that picks the "
        "trend without looking at the anomaly is the way to correct that without choosing a "
        "trend for the answer it gives. The pre-specified model is still reported below, as "
        "specified, together with the checks it fails, and the conclusions are drawn from the "
        "final estimates, which differ in detail from the exploratory ones.",
        "",
        "## Why the trend matters",
        "",
        "In a model with a trend and the anomaly, the anomaly's effect is identified only from "
        "the anomaly's deviations from the trend. The correlation between year and anomaly "
        "shows how little of those deviations there is.",
        "",
        report.markdown_table(
            pd.DataFrame(
                {
                    "Window": parts["correlation"]["window"],
                    "Years": parts["correlation"]["n"].astype(str),
                    "Correlation of year and anomaly": parts["correlation"]["correlation"].map(
                        lambda v: f"{v:.3f}"
                    ),
                }
            ),
            right=["Years", "Correlation of year and anomaly"],
        ),
        "",
        "## The pre-specified linear trend",
        "",
        "With the linear trend specified in advance, the climate-related rate ratio over "
        f"1901-2021 is {ci(climate_pre_full)}, "
        "which would mean that each degree of warming cuts recorded events by "
        f"{100 * (1 - climate_pre_full.effect):.0f}%. The model fails its checks. Its AIC is "
        f"{climate_pre_full.aic - climate_main_full.aic:.1f} higher than with the selected "
        f"trend for climate-related events and {geo_pre_full.aic - geo_main_full.aic:.1f} "
        "higher for geophysical events, and its Pearson residuals are autocorrelated (lag-1 "
        f"autocorrelation {climate_pre_full.acf_lag1:.2f} and {geo_pre_full.acf_lag1:.2f}, "
        f"{linear_ljung_text}). "
        f"{recent_linear_text}",
        "",
        report.markdown_table(linear_table),
        "",
        "## Main results",
        "",
        "With the trend chosen by the anomaly-blind rule:",
        "",
        report.markdown_table(
            main_table, right=["p", "α", "Pearson ACF lag 1", "Ljung-Box p, lag 10"]
        ),
        "",
        f"{residual_sentences} Where residuals stay autocorrelated, the Newey-West "
        "intervals allow for it in the standard errors, but the model does not describe it, "
        "which the ARIMA-error models below do. Where α is close to 0 the "
        "negative binomial has reduced to a Poisson model, because those counts vary no more "
        f"than a Poisson count would. {boundary_text}",
        "",
        "## Sensitivity to the trend",
        "",
        "Every candidate trend, with the anomaly added. The trend-only AIC is the one the "
        "selection rule uses, and an asterisk marks a fit whose optimiser did not converge"
        f"{sensitivity_intro_failed}.",
        "",
        report.markdown_table(sensitivity_table, right=["AIC, trend only", "p"]),
        "",
        *[f"- {line}" for line in lines_sensitivity],
        "",
        *rq1,
        "",
        "## Negative control",
        "",
        "Temperature cannot change how many earthquakes and eruptions happen, so an apparent "
        "effect of the anomaly on geophysical counts is evidence about the method. It shows "
        "that a specification is picking up reporting growth or trend misfit rather than "
        "temperature.",
        "",
        *rq2,
        "",
        "The stacked model fits both groups together with group, trend, group × trend, "
        "anomaly and group × anomaly terms. The ratio of IRRs is the exponentiated group × "
        "anomaly coefficient: the climate-related rate ratio divided by the geophysical one. "
        "Its trend is chosen by the same anomaly-blind rule, applied to trend-only stacked "
        "fits. Its standard errors are Driscoll-Kraay, which allow for the two groups being "
        "correlated within a year, and it shares one dispersion parameter between the groups, "
        "which is a simplification.",
        "",
        report.markdown_table(stacked_table, right=["AIC, trend only", "p"]),
        "",
        "## Splines beyond 6 df",
        "",
        "Added after the anomaly-blind rule picked its largest candidate, a spline with 6 df, "
        "for both groups over 1901-2021. These splines with 7 to 10 df are a sensitivity "
        "check only. They are not candidates for the rule and do not change the main "
        "specification. The 6 df rows repeat the largest candidate for comparison, and an "
        "asterisk marks a fit whose optimiser did not converge.",
        "",
        report.markdown_table(extended_table, right=["AIC, trend only", "p"]),
        "",
        " ".join(beyond_sentences) + f" {stable_text}",
        "",
        aic_text,
        "",
        "## Models of year-to-year change",
        "",
        "First differences regress the change in count on the change in anomaly, with a "
        "constant for the average yearly drift in recording and Newey-West standard errors. "
        "The ARIMA-error models regress the count on the anomaly with errors that follow an "
        f"ARIMA(p, {ARIMA_D}, q) process and a drift, choosing p and q from 0 to "
        f"{ARIMA_MAX_ORDER} by AIC. Both treat the count as continuous.",
        "",
        report.markdown_table(change_table, right=["p", "Ljung-Box p, lag 10"]),
        "",
        change_text,
        "",
        "Two caveats apply to the ARIMA models. The errors are differenced once (d = 1) "
        "because step 06 found a unit root in every series in levels over 1901-2021, but "
        "stationarity was not tested over 2000-2021, where 22 values give the tests little "
        "power, and for climate-related events the test of first differences was "
        f"inconclusive. {fd_residual_text}",
        "",
        "## Year-to-year change on a relative scale",
        "",
        "Events per °C cannot be compared between the groups, because over 2000-2021 "
        f"climate-related events outnumber geophysical ones about {size_ratio:.0f} to 1. The "
        "models below regress the yearly change in log count on the change in anomaly, with "
        "Newey-West errors, and report the slope as per cent change per °C. A constant absorbs "
        f"the average yearly growth in recording. {dropped_text} As a check, the same models "
        "with log(count + 1), which keep every year, are shown alongside. The stacked version "
        "regresses both groups' log changes on group, change in anomaly and their interaction, "
        "with Driscoll-Kraay errors. Its interaction, in per cent, is how much larger the "
        "climate-related response per °C is than the geophysical one, and is the "
        "negative-control test for year-to-year variation. The events-per-°C estimates above "
        "are unchanged.",
        "",
        report.markdown_table(relative_table, right=["p", "Differences used"]),
        "",
        f"{agreement_text} {typical_text}",
        "",
        *relative_text,
        "",
        "## Out-of-sample check",
        "",
        "Four models are fitted on 1901-2000 and used to predict 2001-2021 from the observed "
        "anomaly, so this tests the models rather than forecasting. The four are the 2025 "
        "linear regression of count on anomaly, a negative binomial with a linear trend only, "
        "the same with the anomaly added, and a naive model that repeats the 2000 value. Nothing "
        "from 2001-2021 enters any fit.",
        "",
        report.markdown_table(error_table, right=["MAE", "RMSE"]),
        "",
        f"For climate-related events the {MODEL_LABELS[best_climate].lower()} has the smallest "
        "error. "
        + ("That is not support for the 2025 inference. " if best_climate == "linear_2025" else "")
        + "The exercise tests "
        "extrapolation, and recorded climate-related events stopped rising around 2000. "
        f"Observed counts in 2001-2021 range from {observed_recent.min():.0f} to "
        f"{observed_recent.max():.0f}, while the trend learned on 1901-2000 predicts "
        f"{trend_only_2021.predicted:.0f} for 2021. No trend learned on 1901-2000 anticipates "
        "that plateau in recording. "
        + (
            "The 2025 model's straight line in the anomaly happens to stay near the plateau "
            "because the anomaly rose only modestly after 2000. It is good at this "
            "extrapolation for that reason, not because temperature drives the counts. "
            if best_climate == "linear_2025"
            else ""
        )
        + "Figure 5.2 shows the predictions.",
        "",
        "## Figures",
        "",
        "![Figure 5.1](figures/fig5_1_anomaly_effects.png)",
        "",
        "*Figure 5.1.* Estimated effect of the NOAA anomaly with 95% intervals, by model, "
        "group and window. (a) Rate ratios per °C from the negative binomial with the "
        "pre-specified linear trend and with the selected trend, and the negative-control "
        "ratio of rate ratios, on a log scale. (b) Per cent change in events per °C from "
        "first differences of log counts, with years without recorded events dropped, and "
        "the year-to-year negative-control test (how much larger the climate-related "
        "response is than the geophysical one), also on a log scale. The events-per-°C "
        "estimates of the first-difference and ARIMA-error models are in the table above.",
        "",
        "![Figure 5.2](figures/fig5_2_out_of_sample.png)",
        "",
        "*Figure 5.2.* Observed distinct events for 2001-2021 against the predictions of four "
        "models fitted on 1901-2000, for (a) climate-related and (b) geophysical events.",
        "",
        "## Sensitivity: country-event rows",
        "",
        "The same models with country-event rows as the outcome. An asterisk marks a fit whose "
        "optimiser did not converge.",
        "",
        report.markdown_table(rows_table, right=["p"]),
        "",
        rows_text,
        "",
        "## Convergence",
        "",
        convergence_text,
        "",
    ]
    return "\n".join(lines)
