"""The figure style for the thesis, and the Chapter 3 figures.

Every figure is drawn inside style(), so a change here changes all of them. Figures are
built with matplotlib's object interface rather than pyplot, which keeps them free of
global state and of any interactive backend.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

# Okabe and Ito's palette stays distinguishable under the common forms of colour blindness.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
}

# Each group keeps one colour in every figure, so a reader never has to relearn it.
GROUP_COLOURS = {
    "climate_related": OKABE_ITO["blue"],
    "geophysical": OKABE_ITO["vermillion"],
    "biological": OKABE_ITO["bluish_green"],
    "other": OKABE_ITO["reddish_purple"],
    "total": OKABE_ITO["black"],
}

GROUP_LABELS = {
    "climate_related": "Climate-related",
    "geophysical": "Geophysical",
    "biological": "Biological",
    "other": "Other",
    "total": "All groups",
}

WIDTH_INCHES = 6.3
FONT_SIZE = 9
PNG_DPI = 300

STYLE = {
    "font.family": "serif",
    "font.size": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": matplotlib.cycler(color=list(OKABE_ITO.values())),
    "lines.linewidth": 1.2,
    # Type 42 embeds the fonts as TrueType, which journals and print shops accept.
    "pdf.fonttype": 42,
    # Constrained layout fits labels inside the figure, so a saved figure keeps its
    # 6.3 inch width. Cropping with savefig.bbox = "tight" would change the width.
    "figure.constrained_layout.use": True,
}


@contextmanager
def style():
    """Apply the thesis style to every figure created or saved inside this context.

    matplotlib's own settings are restored on exit.
    """
    with matplotlib.rc_context(STYLE):
        yield


def save(fig: Figure, folder: Path, stem: str) -> list[Path]:
    """Write the figure as vector PDF and 300 dpi PNG, and return both paths.

    Takes a figure, an output folder, created if needed, and a file stem. The PDF is written without
    a creation date, so rerunning the pipeline on the same data gives identical files and git only
    shows a change when a figure really changed.
    """
    folder.mkdir(parents=True, exist_ok=True)
    pdf, png = folder / f"{stem}.pdf", folder / f"{stem}.png"
    with style():
        fig.savefig(pdf, metadata={"CreationDate": None})
        fig.savefig(png, dpi=PNG_DPI)
    return [pdf, png]


# Two series of decade shares drawn at the same x would hide each other's error bars.
DECADE_OFFSETS = {"climate_related": -1.0, "geophysical": 1.0}


def panel_label(ax, label: str) -> None:
    """Draw a bold panel label such as (a) just above the top left of ax."""
    ax.text(0, 1.02, label, transform=ax.transAxes, fontweight="bold", ha="left", va="bottom")


def missing_deaths_figure(shares: pd.DataFrame) -> Figure:
    """Return Figure 3.1, the share without a death count by decade.

    Takes the table from report.missing_share_by_decade and draws climate-related and geophysical
    events with their 95% intervals as error bars.
    """
    with style():
        fig = Figure(figsize=(WIDTH_INCHES, 2.6))
        ax = fig.add_subplot()
        for group, offset in DECADE_OFFSETS.items():
            share = shares[group]
            ax.errorbar(
                shares["decade_start"] + offset,
                share,
                yerr=[share - shares[f"{group}_low"], shares[f"{group}_high"] - share],
                marker="o",
                markersize=3.5,
                capsize=2,
                elinewidth=0.8,
                color=GROUP_COLOURS[group],
                label=GROUP_LABELS[group],
            )
        ax.set_ylim(0, None)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_xticks(
            shares["decade_start"],
            shares["decade_tick"],
            rotation=45,
            ha="right",
            rotation_mode="anchor",
        )
        ax.set_xlabel("Decade")
        ax.set_ylabel("Without a death count")
        ax.legend(loc="lower right")
    return fig


def global_series_figure(global_analysis: pd.DataFrame) -> Figure:
    """Return Figure 3.2, events per year above the NOAA anomaly.

    Takes the step 04 global table and draws distinct events per year by group in panel (a) and the
    anomaly in panel (b), sharing the year axis.
    """
    with style():
        fig = Figure(figsize=(WIDTH_INCHES, 4.2))
        top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[3, 2])
        for group in ["climate_related", "geophysical", "biological"]:
            top.plot(
                global_analysis["year"],
                global_analysis[f"n_events_{group}"],
                color=GROUP_COLOURS[group],
                label=GROUP_LABELS[group],
            )
        top.set_ylabel("Distinct events per year")
        top.set_ylim(0, None)
        top.legend(loc="upper left")
        for ax, label in [(top, "(a)"), (bottom, "(b)")]:
            panel_label(ax, label)

        bottom.axhline(0, color="0.6", linewidth=0.6)
        bottom.plot(
            global_analysis["year"], global_analysis["noaa_anomaly"], color=OKABE_ITO["black"]
        )
        bottom.set_ylabel("Anomaly (°C)")
        bottom.set_xlabel("Year")
        bottom.set_xlim(global_analysis["year"].min(), global_analysis["year"].max())
        fig.align_ylabels([top, bottom])
    return fig


# Residual signs are drawn in greys, because any hue could be read as one of the
# disaster groups, which own the palette's colours throughout the thesis.
SIGN_COLOURS = {"above": "#4D4D4D", "below": "#B3B3B3"}


def residuals_figure(years, residuals) -> Figure:
    """Return Figure 5.1, residuals by year as bars coloured by sign.

    Takes years and residuals of the same length. Residuals above the fitted line are dark grey and
    those below light grey, so runs of the same sign stand out.
    """
    years, residuals = pd.Series(years).to_numpy(), pd.Series(residuals).to_numpy()
    above = residuals >= 0
    with style():
        fig = Figure(figsize=(WIDTH_INCHES, 2.6))
        ax = fig.add_subplot()
        ax.bar(
            years[above],
            residuals[above],
            width=0.8,
            color=SIGN_COLOURS["above"],
            label="Above the fitted line",
        )
        ax.bar(
            years[~above],
            residuals[~above],
            width=0.8,
            color=SIGN_COLOURS["below"],
            label="Below the fitted line",
        )
        ax.axhline(0, color="0.3", linewidth=0.6)
        ax.set_xlim(years.min() - 1, years.max() + 1)
        ax.set_xlabel("Year")
        ax.set_ylabel("Residual (country-events)")
        ax.legend(loc="upper left")
    return fig


def acf_figure(acf_table: pd.DataFrame) -> Figure:
    """Return Figure 5.2, the autocorrelation of residuals by lag.

    Takes the table from diagnostics.residual_acf and draws each lag as a stem, with the 95% band
    around zero shaded.
    """
    with style():
        fig = Figure(figsize=(WIDTH_INCHES, 2.4))
        ax = fig.add_subplot()
        lags = acf_table["lag"].to_numpy()
        ax.fill_between(
            lags, -acf_table["band"], acf_table["band"], color="0.85", linewidth=0, label="95% band"
        )
        ax.vlines(lags, 0, acf_table["acf"], color=OKABE_ITO["black"], linewidth=1.2)
        ax.plot(lags, acf_table["acf"], "o", markersize=3.5, color=OKABE_ITO["black"])
        ax.axhline(0, color="0.3", linewidth=0.6)
        ax.set_xticks(range(0, int(lags.max()) + 1, 5))
        ax.set_xlim(0, lags.max() + 0.5)
        ax.set_ylim(-0.5, 1)
        ax.set_xlabel("Lag (years)")
        ax.set_ylabel("Autocorrelation")
        ax.legend(loc="upper right")
    return fig


# Rows of Figure 5.3, top to bottom, with the label shown on the axis.
RATIO_MODELS = {
    "nb_prespecified": "Linear trend (pre-specified)",
    "nb_main": "Selected trend (main)",
    "stacked_main": "Negative control (ratio of IRRs)",
}
CHANGE_MODELS = {
    "log_first_differences": "Log first differences",
    "stacked_log_first_differences": "Negative control, year to year",
}
WINDOW_MARKERS = {"1901-2021": "o", "2000-2021": "s"}

# The two groups are drawn just above and below each row so their intervals stay apart.
GROUP_OFFSETS = {"climate_related": -0.15, "geophysical": 0.15, "climate_vs_geophysical": 0.0}


def _effect_panel(
    ax, rows: pd.DataFrame, models: dict[str, str], reference: float, to_axis=float
) -> None:
    labels = []
    position = 0
    for model, label in models.items():
        for window, marker in WINDOW_MARKERS.items():
            subset = rows[(rows["model"] == model) & (rows["window"] == window)]
            for row in subset.itertuples():
                effect, low, high = (to_axis(v) for v in (row.effect, row.ci_low, row.ci_high))
                ax.errorbar(
                    effect,
                    position + GROUP_OFFSETS[row.group],
                    xerr=[[effect - low], [high - effect]],
                    fmt=marker,
                    markersize=4,
                    capsize=2,
                    elinewidth=0.9,
                    color=GROUP_COLOURS.get(row.group, OKABE_ITO["black"]),
                )
            labels.append(f"{label}, {window}")
            position += 1
    ax.axvline(reference, color="0.6", linewidth=0.6)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)


def anomaly_effects_figure(estimates: pd.DataFrame) -> Figure:
    """Return Figure 5.3, the anomaly effect of each model and window with 95% intervals.

    Takes the estimates table from global_models.estimates, primary outcome only. Panel
    (a) shows rate ratios per °C on a log axis: the pre-specified and the main negative
    binomial for each group, and the negative-control ratio of rate ratios. Panel (b)
    shows per cent change per °C from first differences of log counts (zero years dropped)
    for each group, and the year-to-year negative-control test, also on a log axis so
    that both panels compare the groups on a relative scale. Climate-related estimates
    are blue, geophysical vermilion and the negative-control tests black, and the marker
    shape gives the window.
    """
    with style():
        fig = Figure(figsize=(WIDTH_INCHES, 5.0))
        top, bottom = fig.subplots(2, 1, height_ratios=[len(RATIO_MODELS), len(CHANGE_MODELS)])
        _effect_panel(top, estimates, RATIO_MODELS, reference=1.0)
        top.set_xscale("log")
        # Plain ratios at doublings read more easily than matplotlib's powers of ten.
        shown = estimates[estimates["model"].isin(RATIO_MODELS)]
        low, high = shown["ci_low"].min(), shown["ci_high"].max()
        ticks = [2.0**k for k in range(-6, 7) if low / 1.5 <= 2.0**k <= high * 1.5]
        top.set_xticks(ticks, [f"{v:g}" for v in ticks])
        top.xaxis.set_minor_locator(NullLocator())
        top.set_xlabel("Rate ratio per °C (log scale)")
        # Per cent changes are drawn as the factor 1 + change on a log axis, the same scale
        # as the rate ratios above, and labelled back in per cent.
        _effect_panel(
            bottom, estimates, CHANGE_MODELS, reference=1.0, to_axis=lambda v: 1 + v / 100
        )
        bottom.set_xscale("log")
        shown = estimates[estimates["model"].isin(CHANGE_MODELS)]
        low, high = 1 + shown["ci_low"].min() / 100, 1 + shown["ci_high"].max() / 100
        # Per cent labels are wider than ratios, so only every second doubling is labelled.
        doublings = [2.0**k for k in range(-6, 7) if low / 1.5 <= 2.0**k <= high * 1.5]
        labelled = [f for f in doublings if round(np.log2(f)) % 2 == 0]
        bottom.set_xticks(
            labelled, [f"{100 * (f - 1):+.0f}%".replace("+0%", "0%") for f in labelled]
        )
        bottom.xaxis.set_minor_locator(FixedLocator([f for f in doublings if f not in labelled]))
        bottom.set_xlabel("Percent change per °C (log scale)")
        for ax, label in [(top, "(a)"), (bottom, "(b)")]:
            panel_label(ax, label)
        handles = [
            Line2D([], [], color=GROUP_COLOURS[g], marker="o", linestyle="")
            for g in ["climate_related", "geophysical"]
        ] + [
            Line2D([], [], color=OKABE_ITO["black"], marker="o", linestyle=""),
            Line2D([], [], color="0.4", marker="o", linestyle=""),
            Line2D([], [], color="0.4", marker="s", linestyle=""),
        ]
        names = [
            "Climate-related",
            "Geophysical",
            "Climate vs geophysical",
            "1901-2021",
            "2000-2021",
        ]
        fig.legend(handles, names, loc="outside lower center", ncols=3)
    return fig


# Out-of-sample models are told apart by grey and line style, because the palette's hues
# belong to the disaster groups.
MODEL_STYLES = {
    "linear_2025": {"color": "#4D4D4D", "linestyle": "-", "label": "2025 linear model"},
    "trend_only_nb": {"color": "#4D4D4D", "linestyle": "--", "label": "Trend only (NB)"},
    "trend_anomaly_nb": {"color": "#8C8C8C", "linestyle": "-.", "label": "Trend + anomaly (NB)"},
    "naive": {"color": "#8C8C8C", "linestyle": ":", "label": "Naive (2000 value)"},
}


def out_of_sample_figure(predictions: pd.DataFrame) -> Figure:
    """Return Figure 5.4, observed counts for 2001-2021 against each model's predictions.

    Takes the table from global_out_of_sample.out_of_sample_predictions and draws one panel per
    group: the observed counts in the group's colour, named in a legend inside the panel,
    and each model's predictions in grey, told apart by line style in the shared legend.
    """
    with style():
        fig = Figure(figsize=(WIDTH_INCHES, 4.6))
        axes = fig.subplots(2, 1, sharex=True)
        for ax, group, label in zip(
            axes, ["climate_related", "geophysical"], ["(a)", "(b)"], strict=True
        ):
            rows = predictions[predictions["group"] == group]
            observed = rows.drop_duplicates("year")
            for model, line_style in MODEL_STYLES.items():
                model_rows = rows[rows["model"] == model]
                ax.plot(model_rows["year"], model_rows["predicted"], linewidth=1.2, **line_style)
            ax.plot(
                observed["year"],
                observed["observed"],
                marker="o",
                markersize=3.5,
                color=GROUP_COLOURS[group],
                label="Observed",
            )
            ax.set_ylim(0, None)
            ax.set_ylabel(f"{GROUP_LABELS[group]} events")
            # Observed counts take each panel's group colour, so each panel names its own.
            ax.legend(loc="upper left", handles=[ax.get_lines()[-1]])
            panel_label(ax, label)
        years = predictions["year"]
        axes[-1].set_xticks(range(int(years.min()), int(years.max()) + 1, 4))
        axes[-1].set_xlabel("Year")
        handles, names = axes[0].get_legend_handles_labels()
        models = [(h, n) for h, n in zip(handles, names, strict=True) if n != "Observed"]
        handles, names = [h for h, _ in models], [n for _, n in models]
        fig.legend(handles, names, loc="outside lower center", ncols=3)
    return fig


EQUAL_EARTH = "EPSG:8857"

# No-data polygons are hatched as well as grey, because a plain light grey would look
# like the near-white centre of the diverging warming scale.
NO_DATA_STYLE = {"facecolor": "#E6E6E6", "edgecolor": "#B0B0B0", "hatch": "////", "linewidth": 0.1}
BORDER_STYLE = {"edgecolor": "white", "linewidth": 0.15}

# Borders are simplified for drawing only, after projection, so the map PDFs stay small
# enough for Overleaf. At 6.3 inches and 300 dpi one pixel spans about 18 km of the
# world, so a tolerance well under that cannot be seen. Areas, centroids and neighbours
# come from the full geometries in boundaries.py and do not change.
MAP_SIMPLIFY_METRES = 3000


def _drawn(geodata):
    """Return geodata in Equal Earth with borders simplified for drawing."""
    equal_area = geodata.to_crs(EQUAL_EARTH)
    return equal_area.set_geometry(
        equal_area.geometry.simplify(MAP_SIMPLIFY_METRES, preserve_topology=True)
    )


# Width of one colour band on the warming map, in °C. The bands are the same width on
# both sides of 0, so slight cooling looks as faint as it is.
WARMING_STEP = 0.25
FDR_OUTLINE = {"edgecolor": "black", "linewidth": 0.9}

# Conventional LISA colours: strong red and blue for clusters, light ones for outliers.
CLUSTER_COLOURS = {
    "High-High": "#B2182B",
    "Low-Low": "#2166AC",
    "High-Low": "#EF8A62",
    "Low-High": "#67A9CF",
    "Not significant": "#C8C8C8",
}


def _map_axes(fig):
    ax = fig.add_subplot()
    ax.set_axis_off()
    return ax


def _no_data_handle(label="No data"):
    return Patch(label=label, **{k: v for k, v in NO_DATA_STYLE.items() if k != "linewidth"})


def warming_map(geodata, column: str = "warming") -> Figure:
    """Return Figure 5.5, a choropleth of warming in the Equal Earth projection.

    Takes unit polygons in longitude and latitude with the warming column, missing where
    a polygon has no value. Polygons to be left off the map must already be removed.
    Colours are ColorBrewer RdBu, reversed so that red is warming, in WARMING_STEP bands
    symmetric about 0 and wide enough to hold the largest absolute value.
    """
    projected = _drawn(geodata)
    values = projected[column]
    limit = WARMING_STEP * np.ceil(values.abs().max() / WARMING_STEP)
    levels = np.arange(-limit, limit + WARMING_STEP / 2, WARMING_STEP)
    cmap = matplotlib.colormaps["RdBu_r"]
    norm = BoundaryNorm(levels, cmap.N)
    with style():
        fig = Figure(figsize=(WIDTH_INCHES, 3.6))
        grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.045], width_ratios=[0.8, 0.2])
        ax = fig.add_subplot(grid[0, :])
        ax.set_axis_off()
        projected[values.isna()].plot(ax=ax, **NO_DATA_STYLE)
        projected[values.notna()].plot(ax=ax, column=column, cmap=cmap, norm=norm, **BORDER_STYLE)
        # Every band edge is ticked, but only whole degrees are labelled, because labels at
        # each band edge run into each other at this width.
        whole = [v for v in levels if float(v).is_integer()]
        bar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap),
            cax=fig.add_subplot(grid[1, 0]),
            orientation="horizontal",
            ticks=whole,
        )
        # Typeset minus signs, not hyphens, as the axis formatters would draw them.
        bar.ax.set_xticklabels(
            ["0" if v == 0 else f"{v:+.0f}".replace("-", "\u2212") for v in whole]
        )
        bar.ax.xaxis.set_minor_locator(FixedLocator([v for v in levels if v not in whole]))
        bar.set_label("Warming, 1992-2021 minus 1901-1930 (°C)")
        legend_ax = fig.add_subplot(grid[1, 1])
        legend_ax.set_axis_off()
        legend_ax.legend(handles=[_no_data_handle()], loc="center left", frameon=False)
    return fig


def clusters_map(geodata, column: str = "cluster", fdr_column: str = "significant_fdr") -> Figure:
    """Return Figure 5.6, the LISA cluster map in the Equal Earth projection.

    Takes unit polygons with the cluster column (a key of CLUSTER_COLOURS, or missing for
    polygons without a value) and fdr_column, true where a unit survives the
    Benjamini-Hochberg correction, and those units get a thick black outline. Every cluster
    type appears in the legend, with its count, even when no country falls in it.
    """
    projected = _drawn(geodata)
    with style():
        fig = Figure(figsize=(WIDTH_INCHES, 3.6))
        ax = _map_axes(fig)
        projected[projected[column].isna()].plot(ax=ax, **NO_DATA_STYLE)
        handles = []
        for cluster, colour in CLUSTER_COLOURS.items():
            subset = projected[projected[column] == cluster]
            if not subset.empty:
                subset.plot(ax=ax, color=colour, **BORDER_STYLE)
            handles.append(Patch(facecolor=colour, label=f"{cluster} ({len(subset)})"))
        handles.append(_no_data_handle())
        survivors = projected[projected[fdr_column].eq(True)]
        survivors.plot(ax=ax, facecolor="none", **FDR_OUTLINE)
        handles.append(
            Patch(
                facecolor="none",
                label=f"Significant after Benjamini-Hochberg ({len(survivors)})",
                **FDR_OUTLINE,
            )
        )
        fig.legend(handles=handles, loc="outside lower center", ncols=2)
    return fig


# The groups sit just above and below each row, and single-outcome rows sit on the row.
PANEL_OFFSETS = {
    "n_climate_related": -0.15,
    "n_geophysical": 0.15,
    "n_flood": 0.0,
    "n_storm": 0.0,
    "climate_vs_geophysical": 0.0,
}
PANEL_COLOURS = {
    "n_climate_related": GROUP_COLOURS["climate_related"],
    "n_geophysical": GROUP_COLOURS["geophysical"],
    "n_flood": GROUP_COLOURS["climate_related"],
    "n_storm": GROUP_COLOURS["climate_related"],
    "climate_vs_geophysical": OKABE_ITO["black"],
}


# The figure says which row was fixed in advance. The estimates table and report keep
# the specification's own label.
PANEL_ROW_LABELS = {"Main model": "Main model (pre-specified)"}


def panel_effects_figure(estimates: pd.DataFrame) -> Figure:
    """Return Figure 5.7, the temperature rate ratio per °C of every panel model.

    Takes panel_specs.estimate's table and draws the current-year temperature effect with
    its 95% interval for each specification, in the table's order, on a log axis.
    Climate-related estimates are blue, geophysical vermilion, and the negative-control
    ratio of rate ratios black. Floods and storms are climate-related types, so they are
    blue. A grey line sets the exploratory and negative-control rows apart.
    """
    rows = estimates[estimates["term"] != "tas_lag1"]
    labels = list(dict.fromkeys(rows["label"]))
    with style():
        fig = Figure(figsize=(WIDTH_INCHES, 4.4))
        ax = fig.subplots()
        for row in rows.itertuples():
            position = labels.index(row.label) + PANEL_OFFSETS[row.outcome]
            ax.errorbar(
                row.irr,
                position,
                xerr=[[row.irr - row.ci_low], [row.ci_high - row.irr]],
                fmt="o",
                markersize=4,
                capsize=2,
                elinewidth=0.9,
                color=PANEL_COLOURS[row.outcome],
            )
        for first in [rows["exploratory"], rows["spec"] == "stacked"]:
            ax.axhline(labels.index(rows.loc[first, "label"].iloc[0]) - 0.5, color="0.8", lw=0.6)
        ax.axvline(1.0, color="0.6", linewidth=0.6)
        ax.set_yticks(range(len(labels)), [PANEL_ROW_LABELS.get(lab, lab) for lab in labels])
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xscale("log")
        low, high = rows["ci_low"].min(), rows["ci_high"].max()
        ticks = [v / 10 for v in range(5, 21) if low * 0.95 <= v / 10 <= high * 1.05]
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Rate ratio per 1 °C, within countries (log scale)")
        handles = [
            Line2D([], [], color=GROUP_COLOURS["climate_related"], marker="o", linestyle=""),
            Line2D([], [], color=GROUP_COLOURS["geophysical"], marker="o", linestyle=""),
            Line2D([], [], color=OKABE_ITO["black"], marker="o", linestyle=""),
        ]
        names = ["Climate-related", "Geophysical", "Climate-related vs geophysical"]
        fig.legend(handles, names, loc="outside lower center", ncols=3)
    return fig
