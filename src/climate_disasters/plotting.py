"""The figure style for the thesis, and the Chapter 3 figures.

Every figure is drawn inside style(), so a change here changes all of them. Figures are
built with matplotlib's object interface rather than pyplot, which keeps them free of
global state and of any interactive backend.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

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
    """Return Figure 3.2, the share without a death count by decade.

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
    """Return Figure 3.3, events per year above the NOAA anomaly.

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
    """Return Figure 4.1, residuals by year as bars coloured by sign.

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
    """Return Figure 4.2, the autocorrelation of residuals by lag.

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
