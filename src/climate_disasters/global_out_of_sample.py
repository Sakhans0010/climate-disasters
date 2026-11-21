"""Out-of-sample checks for step 07: fit on years up to TRAIN_LAST_YEAR, predict the rest.

The observed anomaly is used for the predicted years, so the check tests the models
rather than forecasting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from climate_disasters.global_count_models import fit_nb
from climate_disasters.global_trends import (
    GROUPS,
    PREDICTOR,
    PRIMARY_OUTCOME,
    design,
    outcome_column,
    window_data,
)

# Out-of-sample evaluation fits on years up to TRAIN_LAST_YEAR and predicts the rest,
# using the observed anomaly, so it tests the models rather than forecasting.
TRAIN_LAST_YEAR = 2000


OUT_OF_SAMPLE_MODELS = ["linear_2025", "trend_only_nb", "trend_anomaly_nb", "naive"]


def split_train_test(global_analysis: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the full window at TRAIN_LAST_YEAR into training and test years."""
    data = window_data(global_analysis, "1901-2021")
    train = data[data["year"] <= TRAIN_LAST_YEAR].reset_index(drop=True)
    test = data[data["year"] > TRAIN_LAST_YEAR].reset_index(drop=True)
    return train, test


def out_of_sample_predictions(global_analysis: pd.DataFrame) -> pd.DataFrame:
    """Fit four models on 1901-2000 and predict 2001-2021 with the observed anomaly.

    The models are the 2025 linear regression of count on anomaly, a linear-trend NB2,
    the same NB2 plus the anomaly, and a naive model that repeats the last training
    value. Every fit sees only the training rows; the test rows are used only to build
    the predictors and to compare. Returns one row per group, model and test year.
    """
    train, test = split_train_test(global_analysis)
    rows = []
    for group in GROUPS:
        column = outcome_column(PRIMARY_OUTCOME, group)
        linear = sm.OLS(train[column].astype(float), sm.add_constant(train[[PREDICTOR]])).fit()
        trend_only = fit_nb(train[column], design(train, "linear", False))
        trend_anomaly = fit_nb(train[column], design(train, "linear", True))
        predictions = {
            "linear_2025": linear.predict(sm.add_constant(test[[PREDICTOR]], has_constant="add")),
            "trend_only_nb": trend_only.predict(design(test, "linear", False)),
            "trend_anomaly_nb": trend_anomaly.predict(design(test, "linear", True)),
            "naive": pd.Series(float(train[column].iloc[-1]), index=test.index),
        }
        for model in OUT_OF_SAMPLE_MODELS:
            rows.append(
                pd.DataFrame(
                    {
                        "group": group,
                        "model": model,
                        "year": test["year"],
                        "observed": test[column].astype(float),
                        "predicted": np.asarray(predictions[model], dtype=float),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def out_of_sample_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return the mean absolute error and root mean squared error per group and model."""
    error = predictions["observed"] - predictions["predicted"]
    table = (
        predictions.assign(abs_error=error.abs(), sq_error=error**2)
        .groupby(["group", "model"], sort=False)
        .agg(mae=("abs_error", "mean"), mse=("sq_error", "mean"))
        .reset_index()
    )
    table["rmse"] = np.sqrt(table.pop("mse"))
    return table
