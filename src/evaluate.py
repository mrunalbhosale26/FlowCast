
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


def evaluate_regression(actual, predicted):
    """
    Calculate regression metrics for traffic-volume predictions.

    Returns:
        Dictionary containing RMSE, MAE, MAPE and R2.
    """

    actual = np.asarray(actual).flatten()
    predicted = np.asarray(predicted).flatten()

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted arrays must have equal lengths.")

    if len(actual) == 0:
        raise ValueError("Cannot evaluate empty prediction arrays.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be finite.")

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)

    # Avoid division by zero when calculating MAPE
    nonzero_mask = actual != 0

    if nonzero_mask.any():
        mape = np.mean(
            np.abs(
                (actual[nonzero_mask] - predicted[nonzero_mask])
                / actual[nonzero_mask]
            )
        ) * 100
    else:
        mape = np.nan

    r2 = r2_score(actual, predicted)

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE (%)": mape,
        "R2": r2
    }


def compare_models(actual, model_predictions):
    """
    Compare multiple regression models using the same actual values.

    Args:
        actual: Actual target values.
        model_predictions: Dictionary of model names and predictions.

    Returns:
        DataFrame containing evaluation metrics for each model.
    """

    results = []

    for model_name, predictions in model_predictions.items():

        metrics = evaluate_regression(actual, predictions)

        results.append({
            "Model": model_name,
            **metrics
        })

    return pd.DataFrame(results).set_index("Model")


def evaluate_prediction_file(
    file_path,
    actual_column,
    prediction_columns
):
    """
    Evaluate prediction columns stored in a CSV file.
    """

    data = pd.read_csv(file_path)

    actual = data[actual_column]

    model_predictions = {
        column: data[column]
        for column in prediction_columns
    }

    return compare_models(actual, model_predictions)
