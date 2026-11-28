"""Poisson models with country and year fixed effects (PPML) for the step 09 panel.

The fixed effects enter as dummy variables in a statsmodels GLM. For Poisson this gives
exactly the fixed-effects estimate, because the Poisson likelihood has no
incidental-parameter bias, and the model stays consistent when the variance is not equal
to the mean. Negative binomial is not used because its fixed-effects version does not
remove country effects properly (Allison and Waterman 2002).

Units with no event in any year have no finite country effect and carry no information
about temperature, so they are dropped and listed before fitting. The estimator
requires this, so it is not a sample choice. conditional_check repeats the temperature
coefficient by a different route, the conditional likelihood with the country effects
conditioned out, as a check on the dummy-variable fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

from climate_disasters import diagnostics

CONFIDENCE = 0.95
MAX_ITER = 100
TOLERANCE = 1e-10

# Clustered errors take only the factor G / (G - 1) for the number of clusters.
# statsmodels' default would also count the country dummies as parameters, but they sit
# inside the clusters and are not estimated from between-cluster variation.
CLUSTER_CORRECTION = "G/(G-1)"

# Driscoll-Kraay errors take no small-sample factor, as in Stata's xtscc, against which
# statsmodels tests them.
DK_CORRECTION = False

NO_EVENTS = "no event in any year"
EDGE_ONLY = "events only in the first or last year, unidentified with a country trend"


class PanelModelError(ValueError):
    """Raised when a design matrix cannot identify every coefficient."""


@dataclass
class PanelFit:
    """One Poisson fit with both covariance estimates and the units it dropped."""

    params: pd.Series
    cov_cluster: pd.DataFrame
    cov_dk: pd.DataFrame
    n_obs: int
    n_units: int
    n_clusters: int
    dropped: dict[str, str] = field(default_factory=dict)
    converged: bool = True


def unidentified_units(
    data: pd.DataFrame, outcome: str, unit: str = "iso", trend: bool = False
) -> dict[str, str]:
    """Return the units whose fixed effects have no finite estimate, with the reason.

    A unit with no event in any year is unidentified. With a linear trend per unit, so is
    a unit whose events all fall in one year at either end of its years, because the
    trend can then push every other year's rate to zero.
    """
    reasons = {}
    for key, rows in data.groupby(unit, sort=True):
        positive = rows.loc[rows[outcome] > 0, "year"]
        if positive.empty:
            reasons[key] = NO_EVENTS
        elif (
            trend
            and positive.nunique() == 1
            and positive.iloc[0] in (rows["year"].min(), rows["year"].max())
        ):
            reasons[key] = EDGE_ONLY
    return reasons


def design(
    data: pd.DataFrame,
    regressors: list[str],
    unit: str = "iso",
    time: str = "year",
    trend: bool = False,
) -> pd.DataFrame:
    """Return the regressors with unit dummies, time dummies and optional unit trends.

    Every unit gets a dummy, so there is no constant. Time dummies leave out every time
    key that falls in the first year, one per group in the stacked model, because the
    unit dummies already set each group's level there. With trend, each unit also gets
    its own linear trend in years since the first year, except the first unit, because
    the unit trends add up to one common trend, which the time dummies already span.
    """
    units = pd.get_dummies(data[unit], prefix="unit", prefix_sep=":", dtype=float)
    times = pd.get_dummies(data[time].astype(str), prefix="time", prefix_sep=":", dtype=float)
    first = data["year"] == data["year"].min()
    base = {f"time:{key}" for key in data.loc[first, time].astype(str).unique()}
    times = times.drop(columns=sorted(base))
    parts = [data[regressors].astype(float), units, times]
    if trend:
        since = (data["year"] - data["year"].min()).to_numpy(dtype=float)
        parts.append(units.iloc[:, 1:].mul(since, axis=0).add_prefix("trend:"))
    return pd.concat(parts, axis=1)


def fit(
    data: pd.DataFrame,
    outcome: str,
    regressors: list[str],
    unit: str = "iso",
    time: str = "year",
    cluster: str = "iso",
    trend: bool = False,
) -> PanelFit:
    """Fit a fixed-effects Poisson model and return its estimates, both covariances and drops.

    Takes the panel, the outcome count, the regressors, the unit and time keys of the
    fixed effects and the cluster key. Unidentified units are dropped first and recorded.
    Clustered errors use CLUSTER_CORRECTION. Driscoll-Kraay errors sum scores within each
    calendar year and allow autocorrelation up to diagnostics.newey_west_lags years.
    """
    dropped = unidentified_units(data, outcome, unit, trend)
    kept = data[~data[unit].isin(dropped)].sort_values(["year", unit], ignore_index=True)
    exog = design(kept, regressors, unit, time, trend)
    # statsmodels fits a rank-deficient design with a pseudo-inverse and only warns, which
    # would give arbitrary coefficients and standard errors.
    rank = np.linalg.matrix_rank(exog.to_numpy())
    if rank < exog.shape[1]:
        raise PanelModelError(f"design has rank {rank} for {exog.shape[1]} columns")
    model = sm.GLM(kept[outcome].astype(float), exog, family=sm.families.Poisson())
    base = model.fit(tol=TOLERANCE, maxiter=MAX_ITER)

    groups = pd.factorize(kept[cluster], sort=True)[0]
    n_clusters = int(groups.max() + 1)
    clustered = model.fit(
        start_params=base.params,
        tol=TOLERANCE,
        maxiter=MAX_ITER,
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": False},
    )
    years = (kept["year"] - kept["year"].min()).to_numpy()
    lags = diagnostics.newey_west_lags(kept["year"].nunique())
    dk = model.fit(
        start_params=base.params,
        tol=TOLERANCE,
        maxiter=MAX_ITER,
        cov_type="hac-groupsum",
        cov_kwds={"time": years, "maxlags": lags, "use_correction": DK_CORRECTION},
    )
    return PanelFit(
        params=base.params,
        cov_cluster=clustered.cov_params() * n_clusters / (n_clusters - 1),
        cov_dk=dk.cov_params(),
        n_obs=len(kept),
        n_units=kept[unit].nunique(),
        n_clusters=n_clusters,
        dropped=dropped,
        converged=bool(base.converged),
    )


def stack(panel: pd.DataFrame, outcomes: dict[str, str], regressors: list[str]) -> pd.DataFrame:
    """Return the panel stacked once per group, ready for fit with group-specific effects.

    outcomes maps each group to its count column, and the first group is the reference.
    Adds count, group, unit (country by group), time (year by group) and, for each
    regressor, regressor_x_<group> for every group but the reference, so that each
    interaction is that group's coefficient minus the reference group's.
    """
    reference = next(iter(outcomes))
    parts = []
    for group, column in outcomes.items():
        part = panel.assign(count=panel[column], group=group)
        for other in outcomes:
            if other != reference:
                for regressor in regressors:
                    part[f"{regressor}_x_{other}"] = part[regressor] * float(group == other)
        parts.append(part)
    stacked = pd.concat(parts, ignore_index=True)
    stacked["unit"] = stacked["iso"] + "|" + stacked["group"]
    stacked["time"] = stacked["year"].astype(str) + "|" + stacked["group"]
    return stacked


def effect(panel_fit: PanelFit, term: str, covariance: str, scale: float = 1.0) -> dict:
    """Return a coefficient as a rate ratio per scale units, with its interval and p-value.

    covariance is "cluster" or "dk". The interval is the normal one at CONFIDENCE,
    exponentiated, so it is a ratio interval on the log scale.
    """
    cov = panel_fit.cov_cluster if covariance == "cluster" else panel_fit.cov_dk
    coef = float(panel_fit.params[term])
    se = float(np.sqrt(cov.loc[term, term]))
    z = stats.norm.ppf(0.5 + CONFIDENCE / 2)
    return {
        "coef": coef,
        "se": se,
        "irr": float(np.exp(scale * coef)),
        "ci_low": float(np.exp(scale * (coef - z * se))),
        "ci_high": float(np.exp(scale * (coef + z * se))),
        "p": float(2 * stats.norm.sf(abs(coef / se))),
    }


def conditional_check(
    data: pd.DataFrame, outcome: str, regressors: list[str], unit: str = "iso"
) -> pd.Series:
    """Return the regressor coefficients from the conditional Poisson likelihood.

    Conditioning on each unit's total count removes the unit effects, leaving a
    multinomial likelihood in the regressors and year effects. Its maximum gives the same
    regressor coefficients as the dummy-variable fit, by a separate calculation, so the
    two agreeing checks the main fit. Units with no events contribute nothing and are left
    out, as in fit.
    """
    kept = data[~data[unit].isin(unidentified_units(data, outcome, unit))]
    kept = kept.sort_values([unit, "year"], ignore_index=True)
    years = pd.get_dummies(kept["year"].astype(str), dtype=float).iloc[:, 1:]
    z = np.column_stack([kept[regressors].to_numpy(dtype=float), years.to_numpy()])
    y = kept[outcome].to_numpy(dtype=float)
    codes = pd.factorize(kept[unit])[0]
    totals = np.bincount(codes, weights=y)

    def pieces(theta):
        eta = z @ theta
        eta = eta - np.bincount(codes, weights=eta)[codes] / np.bincount(codes)[codes]
        weight = np.exp(eta)
        share = weight / np.bincount(codes, weights=weight)[codes]
        return eta, share

    def negative_loglik(theta):
        eta, share = pieces(theta)
        loglik = np.sum(y * np.log(share))
        expected = totals[codes] * share
        gradient = z.T @ (y - expected)
        unit_means = np.vstack(
            [np.bincount(codes, weights=share * z[:, j]) for j in range(z.shape[1])]
        ).T
        centred = z - unit_means[codes]
        hessian = -(centred * expected[:, None]).T @ centred
        return -loglik, -gradient, -hessian

    result = optimize.minimize(
        lambda t: negative_loglik(t)[0],
        np.zeros(z.shape[1]),
        jac=lambda t: negative_loglik(t)[1],
        hess=lambda t: negative_loglik(t)[2],
        method="trust-exact",
        options={"gtol": 1e-10},
    )
    return pd.Series(result.x[: len(regressors)], index=regressors)
