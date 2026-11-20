"""Known-answer tests for the step 08 spatial statistics, run through libpysal and esda."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from climate_disasters import spatial


def grid(side=12):
    """Points on a side x side grid of longitude and latitude, ids in row order."""
    lon, lat = np.meshgrid(np.arange(side) * 2.0, np.arange(side) * 2.0 - 10)
    ids = [f"c{i:03d}" for i in range(side * side)]
    return np.column_stack([lon.ravel(), lat.ravel()]), ids


def test_knn_uses_great_circle_distance():
    # Along 60° N, 100° of longitude is closer by arc than 60° of latitude to the equator,
    # although it is further in plain degrees.
    lonlat = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 60.0], [100.0, 60.0]])
    w, _ = spatial.knn_weights(lonlat, ["a", "b", "c", "d"], k=1)
    assert w.neighbors["c"] == ["d"]


def test_knn_weights_are_row_standardised():
    lonlat, ids = grid(5)
    w, _ = spatial.knn_weights(lonlat, ids, k=spatial.MAIN_K)
    assert all(len(v) == spatial.MAIN_K for v in w.neighbors.values())
    assert all(sum(v) == pytest.approx(1) for v in w.weights.values())


def test_moran_is_clearly_positive_on_a_clustered_pattern():
    lonlat, ids = grid()
    w, _ = spatial.knn_weights(lonlat, ids, k=spatial.MAIN_K)
    clustered = pd.Series(lonlat[:, 1] / 10, index=ids)
    result = spatial.global_moran(clustered, w)
    assert result["moran_i"] > 0.8
    assert result["p_sim"] == pytest.approx(1 / (spatial.PERMUTATIONS + 1))


def test_moran_is_near_its_expectation_on_a_shuffled_pattern():
    lonlat, ids = grid()
    w, _ = spatial.knn_weights(lonlat, ids, k=spatial.MAIN_K)
    shuffled = pd.Series(np.random.default_rng(3).permutation(lonlat[:, 1] / 10), index=ids)
    result = spatial.global_moran(shuffled, w)
    assert result["expected_i"] == pytest.approx(-1 / (len(ids) - 1))
    assert abs(result["moran_i"] - result["expected_i"]) < 0.1
    assert result["p_sim"] > 0.05


def test_global_moran_is_reproducible():
    lonlat, ids = grid(8)
    w, _ = spatial.knn_weights(lonlat, ids, k=spatial.MAIN_K)
    y = pd.Series(np.random.default_rng(4).normal(size=len(ids)), index=ids)
    assert spatial.global_moran(y, w) == spatial.global_moran(y, w)


def test_lisa_finds_a_planted_hot_spot():
    lonlat, ids = grid()
    w, _ = spatial.knn_weights(lonlat, ids, k=spatial.MAIN_K)
    rng = np.random.default_rng(5)
    values = pd.Series(rng.normal(0, 0.3, len(ids)), index=ids)
    hot = (lonlat[:, 0] <= 6) & (lonlat[:, 1] >= 6)
    values[hot] += 3
    result = spatial.local_moran(values, w).set_index("iso")
    hot_ids = [i for i, h in zip(ids, hot, strict=True) if h]
    assert (result.loc[hot_ids, "cluster"] == "High-High").mean() > 0.8
    assert set(result["cluster"]) <= {*spatial.QUADRANTS.values(), spatial.NOT_SIGNIFICANT}
    assert result["significant_fdr"].sum() <= (result["p_sim"] < spatial.ALPHA).sum()


def test_queen_weights_set_islands_aside():
    squares = [box(x, 0, x + 1, 1) for x in range(3)] + [box(10, 10, 11, 11)]
    geodata = gpd.GeoDataFrame({"iso": ["A", "B", "C", "ISL"]}, geometry=squares)
    w, islands = spatial.queen_weights(geodata, "iso")
    assert islands == ["ISL"]
    assert sorted(w.id_order) == ["A", "B", "C"]
    assert w.neighbors["B"] == ["A", "C"] or sorted(w.neighbors["B"]) == ["A", "C"]


def test_latitude_correlation():
    warming = pd.Series([0.5, 1.0, 1.5, 2.0], index=list("abcd"))
    latitude = pd.Series([-10.0, 20.0, -40.0, 70.0], index=list("abcd"))
    result = spatial.latitude_correlation(warming, latitude)
    assert result["spearman"] == pytest.approx(1.0)


def test_latitude_residuals_lose_a_pure_latitude_gradient():
    lonlat, ids = grid()
    centroids = pd.DataFrame(lonlat, index=ids, columns=["lon", "lat"])
    noise = np.random.default_rng(5).normal(scale=0.05, size=len(ids))
    y = pd.Series(0.02 * np.abs(lonlat[:, 1]) + noise, index=ids)
    result = spatial.latitude_residual_moran(y, centroids)
    assert result["slope_per_degree"] == pytest.approx(0.02, abs=0.005)
    assert result["p_sim"] > 0.05


def test_latitude_residuals_keep_a_regional_cluster():
    lonlat, ids = grid()
    centroids = pd.DataFrame(lonlat, index=ids, columns=["lon", "lat"])
    noise = np.random.default_rng(6).normal(scale=0.05, size=len(ids))
    region = (lonlat[:, 0] < 8) & (lonlat[:, 1] < 0)
    y = pd.Series(0.02 * np.abs(lonlat[:, 1]) + 0.5 * region + noise, index=ids)
    result = spatial.latitude_residual_moran(y, centroids)
    assert result["moran_i"] > 0.3
    assert result["p_sim"] == pytest.approx(1 / (spatial.RESIDUAL_PERMUTATIONS + 1))


def test_lisa_without_drops_the_unit_and_compares_the_rest():
    lonlat, ids = grid(8)
    centroids = pd.DataFrame(lonlat, index=ids, columns=["lon", "lat"])
    y = pd.Series(np.random.default_rng(7).normal(size=len(ids)), index=ids)
    w, _ = spatial.knn_weights(lonlat, ids, k=spatial.MAIN_K)
    before = spatial.local_moran(y, w)
    result = spatial.lisa_without(y, centroids, [ids[0]], before)
    assert ids[0] not in set(result["iso"])
    assert len(result) == len(ids) - 1
    assert result["changed"].equals(result["cluster_before"] != result["cluster_after"])


def test_quadratic_latitude_residuals_lose_a_curved_gradient():
    lonlat, ids = grid()
    centroids = pd.DataFrame(lonlat, index=ids, columns=["lon", "lat"])
    noise = np.random.default_rng(8).normal(scale=0.05, size=len(ids))
    y = pd.Series(0.01 * lonlat[:, 1] ** 2 + noise, index=ids)
    quadratic = spatial.latitude_residual_moran(y, centroids, degree=2)
    assert quadratic["r_squared"] > 0.9
    assert quadratic["p_sim"] > 0.05
