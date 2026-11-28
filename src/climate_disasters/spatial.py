"""Spatial weights, global and local Moran's I, using libpysal and esda.

The statistics come from PySAL (libpysal for the weights, esda for Moran's I and LISA)
rather than our own code, because they are the standard, citable implementations.
This module only fixes the choices: which weights, how many permutations, which seed,
and how islands and multiple testing are handled.
"""

from __future__ import annotations

import warnings

import esda
import numpy as np
import pandas as pd
import statsmodels.api as sm
from libpysal import weights
from statsmodels.stats.multitest import multipletests

# Mean Earth radius in km. Passing a radius makes libpysal measure great-circle (arc)
# distance on longitude and latitude. Distances in an equal-area projection are not
# true distances.
EARTH_RADIUS_KM = 6371.0088

MAIN_K = 5
SENSITIVITY_K = [3, 8, 12]
PERMUTATIONS = 999

# LISA runs one test per country, about 240 in all. A Benjamini-Hochberg correction
# needs p-values below 0.05 / 240 = 0.0002, but 999 permutations cannot give a p-value
# below 0.001, so no country could ever pass. 9,999 permutations lower that floor to
# 0.0001; the global Moran's I keeps 999.
LISA_PERMUTATIONS = 9999
# The Moran's I of warming after removing its latitude gradient was added after the
# main results, with 9,999 permutations so that its p-value is not stuck at 0.001.
RESIDUAL_PERMUTATIONS = 9999
SEED = 20261118
ALPHA = 0.05
LISA_ALTERNATIVE = "two-sided"

# esda's codes for the Moran scatterplot quadrants.
QUADRANTS = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
NOT_SIGNIFICANT = "Not significant"


def knn_weights(lonlat: np.ndarray, ids: list[str], k: int) -> tuple[weights.W, str]:
    """Return row-standardised k-nearest-neighbour weights by great-circle distance.

    Takes an (n, 2) array of longitude and latitude in degrees and the matching ids.
    Also returns libpysal's note, if any, that the neighbour graph is not fully
    connected, which is information about the data rather than an error.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w = weights.KNN.from_array(
            np.asarray(lonlat, dtype=float), k=k, ids=ids, radius=EARTH_RADIUS_KM
        )
    note = "; ".join(
        " ".join(str(c.message).split()) for c in caught if issubclass(c.category, UserWarning)
    )
    for c in caught:
        if not issubclass(c.category, UserWarning):
            warnings.warn_explicit(c.message, c.category, c.filename, c.lineno)
    w.transform = "r"
    return w, note


def queen_weights(geodata, id_column: str) -> tuple[weights.W, list[str]]:
    """Return row-standardised queen contiguity weights without islands, and the islands.

    Takes a GeoDataFrame and its id column. Countries that share no border or corner
    with any other have no neighbours, so they cannot have a spatial lag. They are
    removed from these weights and returned separately, not given made-up neighbours.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        w = weights.Queen.from_dataframe(geodata, ids=list(geodata[id_column]), use_index=False)
    islands = sorted(str(i) for i in w.islands)
    if islands:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w = weights.w_subset(w, [i for i in w.id_order if i not in set(islands)])
    w.transform = "r"
    return w, islands


def global_moran(y: pd.Series, w: weights.W, permutations: int = PERMUTATIONS) -> dict[str, float]:
    """Return global Moran's I with permutation inference for y indexed by the ids of w.

    The p-value is esda's pseudo p-value from random relabellings: one-sided,
    in the direction of the observed statistic. esda.Moran draws from numpy's global
    random generator and takes no seed, so the generator is seeded here to make the
    p-value reproducible.
    """
    values = y.reindex(w.id_order).to_numpy(dtype=float)
    np.random.seed(SEED)
    moran = esda.Moran(values, w, permutations=permutations)
    return {
        "n": int(w.n),
        "moran_i": float(moran.I),
        "expected_i": float(moran.EI),
        "z_sim": float(moran.z_sim),
        "p_sim": float(moran.p_sim),
    }


def local_moran(y: pd.Series, w: weights.W) -> pd.DataFrame:
    """Return LISA results for y indexed by the ids of w, one row per country.

    Each country gets its local I, esda's two-sided conditional-permutation pseudo
    p-value, its
    quadrant, and a cluster label: the quadrant where p < ALPHA, otherwise not
    significant. significant_fdr repeats the test after a Benjamini-Hochberg false
    discovery rate correction across all countries.
    """
    values = y.reindex(w.id_order).to_numpy(dtype=float)
    # Two-sided p-values, which esda recommends and will make its default: about double
    # the one-sided ones, so fewer countries pass, and the choice does not shift silently
    # when esda changes its default.
    lisa = esda.Moran_Local(
        values, w, permutations=LISA_PERMUTATIONS, seed=SEED, alternative=LISA_ALTERNATIVE
    )
    significant = lisa.p_sim < ALPHA
    fdr = multipletests(lisa.p_sim, alpha=ALPHA, method="fdr_bh")[0]
    quadrant = pd.Series(lisa.q).map(QUADRANTS).to_numpy()
    return pd.DataFrame(
        {
            "iso": w.id_order,
            "local_i": lisa.Is,
            "p_sim": lisa.p_sim,
            "quadrant": quadrant,
            "cluster": np.where(significant, quadrant, NOT_SIGNIFICANT),
            "significant_fdr": fdr,
        }
    )


def latitude_correlation(warming: pd.Series, latitude: pd.Series) -> dict[str, float]:
    """Return the Pearson and Spearman correlations between warming and absolute latitude."""
    absolute = latitude.abs().reindex(warming.index)
    return {
        "pearson": float(warming.corr(absolute)),
        "spearman": float(warming.corr(absolute, method="spearman")),
    }


def latitude_residual_moran(
    warming: pd.Series, lonlat: pd.DataFrame, degree: int = 1
) -> dict[str, float]:
    """Return the OLS fit of warming on a polynomial in absolute latitude and Moran's I of
    its residuals.

    Takes warming indexed by iso, the centroids (iso index; columns lon and lat) and the
    polynomial degree: 1 for a straight line, 2 for a curved gradient. The residuals use
    the main k = MAIN_K weights and RESIDUAL_PERMUTATIONS permutations. If clustering
    were only the latitude gradient, the residuals would show none. slope_per_degree is
    the coefficient on absolute latitude itself, a slope only when degree is 1.
    """
    codes = list(warming.index)
    absolute = lonlat.loc[codes, "lat"].abs()
    terms = pd.DataFrame({f"lat{power}": absolute**power for power in range(1, degree + 1)})
    fit = sm.OLS(warming, sm.add_constant(terms)).fit()
    w, _ = knn_weights(lonlat.loc[codes, ["lon", "lat"]].to_numpy(), codes, MAIN_K)
    return {
        "degree": degree,
        "intercept": float(fit.params["const"]),
        "slope_per_degree": float(fit.params["lat1"]),
        "r_squared": float(fit.rsquared),
        **global_moran(fit.resid, w, RESIDUAL_PERMUTATIONS),
    }


def lisa_without(
    warming: pd.Series, lonlat: pd.DataFrame, drop: list[str], before: pd.DataFrame
) -> pd.DataFrame:
    """Return LISA rerun without the units in drop, beside the original classification.

    Takes warming indexed by iso, the centroids, the codes to leave out and the original
    local_moran table. The weights are rebuilt with MAIN_K neighbours, so every remaining
    unit gets a replacement neighbour. Returns iso, cluster_before, cluster_after,
    p_before, p_after and changed, one row per remaining unit.
    """
    codes = [c for c in warming.index if c not in drop]
    w, _ = knn_weights(lonlat.loc[codes, ["lon", "lat"]].to_numpy(), codes, MAIN_K)
    after = local_moran(warming.loc[codes], w)
    merged = before[["iso", "cluster", "p_sim"]].merge(
        after[["iso", "cluster", "p_sim"]], on="iso", suffixes=("_before", "_after")
    )
    merged = merged.rename(columns={"p_sim_before": "p_before", "p_sim_after": "p_after"})
    merged["changed"] = merged["cluster_before"] != merged["cluster_after"]
    return merged


def moran_checks(
    warming: pd.Series,
    lonlat: pd.DataFrame,
    geodata,
    small: set[str],
    sample: set[str],
) -> pd.DataFrame:
    """Return global Moran's I under the main weights and every sensitivity check.

    Takes warming indexed by iso, the centroids (iso index; columns lon and lat), the
    unit polygons with an iso column, the small units and the step 04 sample units. Rows:
    the main k = MAIN_K weights; the other k in SENSITIVITY_K; queen contiguity without
    islands; the main k without small units; and the main k on the step 04 sample only.
    Each row has the number of units, Moran's I, its expectation and the pseudo p-value.
    """
    rows = []

    def knn_row(check: str, codes: list[str], k: int) -> None:
        w, note = knn_weights(lonlat.loc[codes, ["lon", "lat"]].to_numpy(), codes, k)
        rows.append(
            {"check": check, "weights": f"k = {k}", **global_moran(warming, w), "note": note}
        )

    codes = sorted(warming.index)
    knn_row("Main", codes, MAIN_K)
    for k in SENSITIVITY_K:
        knn_row("Other k", codes, k)
    queen, islands = queen_weights(geodata[geodata["iso"].isin(codes)], "iso")
    rows.append(
        {
            "check": "Queen contiguity",
            "weights": "queen",
            **global_moran(warming, queen),
            "note": f"{len(islands)} units without a land neighbour left out",
            "islands": " ".join(islands),
        }
    )
    knn_row("Without small units", [c for c in codes if c not in small], MAIN_K)
    knn_row("Step 04 sample only", [c for c in codes if c in sample], MAIN_K)
    return pd.DataFrame(rows)
