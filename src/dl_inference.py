
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from dl_model import load_model, predict


def predict_traffic_volume(
    history,
    project_dir=None
):
    """
    Predict traffic volume 30 minutes ahead
    using the saved M6 LSTM model.

    history must contain exactly 8 consecutive
    observations for one road segment.
    """

    if project_dir is None:
        project_dir = Path(__file__).resolve().parent.parent
    else:
        project_dir = Path(project_dir)

    # Load saved preprocessing objects
    preprocessing = joblib.load(
        project_dir / "models" / "m6_lstm_preprocessing.joblib"
    )

    scaler = preprocessing["scaler"]
    encoder = preprocessing["encoder"]

    numerical_features = preprocessing["numerical_features"]
    categorical_features = preprocessing["categorical_features"]

    # Validate input
    required_columns = (
        numerical_features
        + categorical_features
        + ["timestamp"]
    )

    missing = [
        col for col in required_columns
        if col not in history.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(history) != 8:
        raise ValueError("Exactly 8 observations are required.")

    history = history.copy()

    # Convert timestamps consistently with M6
    history["timestamp"] = (
        pd.to_datetime(history["timestamp"], utc=True)
        .dt.tz_convert("Asia/Kolkata")
    )

    history = history.sort_values("timestamp").reset_index(drop=True)

    # Ensure all observations belong to one road
    if history["road_id"].nunique() != 1:
        raise ValueError("All 8 observations must belong to one road.")

    # Check 30-minute continuity
    gaps = history["timestamp"].diff().dropna()

    if not (gaps == pd.Timedelta(minutes=30)).all():
        raise ValueError("Observations must be 30 minutes apart.")

    # Apply the original saved preprocessing
    numerical_data = scaler.transform(
        history[numerical_features]
    )

    categorical_data = encoder.transform(
        history[categorical_features]
    )

    processed = np.hstack([
        numerical_data,
        categorical_data
    ]).astype(np.float32)

    # Create LSTM input: 1 sample, 8 steps, 96 features
    sequence = processed.reshape(1, 8, 96)

    # Load saved model
    model, checkpoint = load_model(
        project_dir / "models" / "m6_lstm_traffic_volume.pt"
    )

    if checkpoint["sequence_length"] != 8:
        raise ValueError("Unexpected model sequence length.")

    # Generate prediction
    prediction = predict(model, sequence)

    predicted_volume = float(prediction.reshape(-1)[0])

    return {
        "road_id": history["road_id"].iloc[-1],
        "prediction_time": (
            history["timestamp"].iloc[-1]
            + pd.Timedelta(minutes=30)
        ),
        "predicted_traffic_volume": predicted_volume
    }
