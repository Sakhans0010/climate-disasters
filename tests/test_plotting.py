"""Tests for the figure style and the Chapter 3 figures."""

from __future__ import annotations

import struct

import pandas as pd
from matplotlib.colors import to_hex

from climate_disasters import plotting


def fake_shares() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "decade_start": [1900, 1910, 1920],
            "decade_tick": ["1900s", "1910s", "1920-21"],
            "climate_related": [0.2, 0.3, 0.25],
            "climate_related_low": [0.1, 0.2, 0.15],
            "climate_related_high": [0.35, 0.4, 0.3],
            "geophysical": [0.05, 0.1, 0.4],
            "geophysical_low": [0.0, 0.05, 0.3],
            "geophysical_high": [0.2, 0.2, 0.5],
        }
    )


def fake_global() -> pd.DataFrame:
    years = range(1901, 1911)
    return pd.DataFrame(
        {
            "year": years,
            "noaa_anomaly": [0.1 * i for i in range(10)],
            "n_events_climate_related": range(10),
            "n_events_geophysical": range(10),
            "n_events_biological": range(10),
        }
    )


def test_both_formats_are_written(tmp_path):
    written = plotting.save(plotting.missing_deaths_figure(fake_shares()), tmp_path, "fig")
    assert [p.name for p in written] == ["fig.pdf", "fig.png"]
    assert all(p.stat().st_size > 0 for p in written)
    assert written[0].read_bytes().startswith(b"%PDF")


def test_figures_are_the_thesis_width():
    for fig in [
        plotting.missing_deaths_figure(fake_shares()),
        plotting.global_series_figure(fake_global()),
    ]:
        assert fig.get_figwidth() == plotting.WIDTH_INCHES


def test_style_drops_top_and_right_spines():
    ax = plotting.missing_deaths_figure(fake_shares()).axes[0]
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()


def test_global_series_shares_the_year_axis():
    top, bottom = plotting.global_series_figure(fake_global()).axes
    assert top.get_shared_x_axes().joined(top, bottom)
    assert [line.get_color() for line in top.get_lines()] == [
        plotting.GROUP_COLOURS[g] for g in ["climate_related", "geophysical", "biological"]
    ]


def test_rerunning_gives_identical_files(tmp_path):
    first = plotting.save(plotting.global_series_figure(fake_global()), tmp_path / "a", "fig")
    second = plotting.save(plotting.global_series_figure(fake_global()), tmp_path / "b", "fig")
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]


def test_decade_ticks_and_offset_series():
    ax = plotting.missing_deaths_figure(fake_shares()).axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1900s", "1910s", "1920-21"]
    lines = [c.lines[0] for c in ax.containers]
    xs = [list(line.get_xdata()) for line in lines]
    assert xs == [[1899.0, 1909.0, 1919.0], [1901.0, 1911.0, 1921.0]]


def test_error_bars_span_the_interval():
    ax = plotting.missing_deaths_figure(fake_shares()).axes[0]
    climate = ax.containers[0]
    segments = climate.lines[2][0].get_segments()
    assert [(round(s[0][1], 3), round(s[1][1], 3)) for s in segments] == [
        (0.1, 0.35),
        (0.2, 0.4),
        (0.15, 0.3),
    ]


def test_global_series_has_bold_panel_labels():
    top, bottom = plotting.global_series_figure(fake_global()).axes
    for ax, label in [(top, "(a)"), (bottom, "(b)")]:
        texts = [t for t in ax.texts if t.get_text() == label]
        assert len(texts) == 1
        assert texts[0].get_fontweight() == "bold"
    assert top.get_ylabel() == "Distinct events per year"


def test_saved_png_keeps_the_thesis_width(tmp_path):
    for fig in [
        plotting.missing_deaths_figure(fake_shares()),
        plotting.global_series_figure(fake_global()),
    ]:
        png = plotting.save(fig, tmp_path, "fig")[1]
        width = struct.unpack(">I", png.read_bytes()[16:20])[0]
        assert width == round(plotting.WIDTH_INCHES * plotting.PNG_DPI)


def test_residual_bars_use_neutral_greys():
    years = range(1901, 1911)
    residuals = [1, -1, 2, -2, 3, -3, 1, -1, 2, -2]
    ax = plotting.residuals_figure(years, residuals).axes[0]
    colours = {to_hex(bar.get_facecolor()) for bar in ax.patches}
    assert colours == {
        plotting.SIGN_COLOURS["above"].lower(),
        plotting.SIGN_COLOURS["below"].lower(),
    }
    assert colours.isdisjoint(c.lower() for c in plotting.GROUP_COLOURS.values())
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["Above the fitted line", "Below the fitted line"]
