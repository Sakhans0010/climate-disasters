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
    with matplotlib.rc_context(STYLE):
        yield


def save(fig: Figure, folder: Path, stem: str) -> list[Path]:
    """Write the figure as vector PDF and 300 dpi PNG, and return both paths.

    The PDF is written without a creation date, so rerunning the pipeline on the same
    data gives identical files and git only shows a change when a figure really changed.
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
    """A bold panel label such as (a), just above the top left corner of the axes."""
    ax.text(0, 1.02, label, transform=ax.transAxes, fontweight="bold", ha="left", va="bottom")


def missing_deaths_figure(shares: pd.DataFrame) -> Figure:
    """Share of country-events without a death count by decade, climate-related and geophysical.

    shares is report.missing_share_by_decade: one row per decade, with its starting year,
    tick label, and each group's share and 95% interval.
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
    """Distinct events per year by group above the NOAA anomaly, sharing the year axis."""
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
