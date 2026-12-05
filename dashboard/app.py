
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import sys

# 1. PROJECT PATHS AND PAGE CONFIGURATION
ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from dl_inference import predict_traffic_volume

DATA_PATH = ROOT / "data" / "processed" / "flowcast_analysis_ready.csv"
PREDICTIONS_PATH = ROOT / "reports" / "m5_all_test_predictions.csv"
RESULTS_PATH = ROOT / "reports" / "m5_final_test_results.csv"
METADATA_PATH = ROOT / "models" / "m5_feature_metadata.json"
MODELS_PATH = ROOT / "models"

st.set_page_config(
    page_title="FlowCast | Traffic Intelligence",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 FlowCast")
st.caption("AI-Powered Smart Traffic Flow Prediction Platform")
st.info(
    "FlowCast uses historical data and saved M5 models. Generated 30-minute "
    "predictions use each road's latest available observation; this is not a "
    "live sensor-feed forecast."
)

# 2. LOAD SAVED DATA AND MODELS
@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    return data


@st.cache_data
def load_predictions():
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTIONS_PATH}"
        )

    predictions = pd.read_csv(PREDICTIONS_PATH)
    predictions["timestamp"] = pd.to_datetime(
        predictions["timestamp"], errors="coerce"
    )
    return predictions


@st.cache_data
def load_metadata():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Feature metadata not found: {METADATA_PATH}")

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_models():
    filenames = {
        "Traffic volume": "m5_traffic_volume_xgboost.joblib",
        "Travel time": "m5_travel_time_xgboost.joblib",
        "Congestion": "m5_congestion_xgboost.joblib",
        "Accident risk": "m5_accident_risk_xgboost.joblib",
        "Preprocessor": "m5_preprocessor.joblib"
    }

    loaded = {}

    for name, filename in filenames.items():
        path = MODELS_PATH / filename
        if path.exists():
            loaded[name] = joblib.load(path)
        else:
            loaded[name] = None

    return loaded




def generate_next_30_minute_predictions(source_data, selected_road_value, metadata, models):
    """Run the saved M5 models on each selected road's latest available feature row."""
    feature_columns = metadata["features"]

    required_models = [
        "Traffic volume", "Travel time", "Congestion",
        "Accident risk", "Preprocessor"
    ]
    missing_models = [name for name in required_models if models.get(name) is None]
    if missing_models:
        raise FileNotFoundError(
            "Missing saved model artefacts: " + ", ".join(missing_models)
        )

    missing_features = [
        column for column in feature_columns if column not in source_data.columns
    ]
    if missing_features:
        raise ValueError(
            "Processed data is missing M5 input features: "
            + ", ".join(missing_features)
        )

    latest_rows = (
        source_data.dropna(subset=["timestamp"])
        .sort_values(["road_id", "timestamp"])
        .groupby("road_id", as_index=False)
        .tail(1)
        .copy()
    )

    if selected_road_value != "All roads":
        latest_rows = latest_rows[
            latest_rows["road_id"] == selected_road_value
        ].copy()

    if latest_rows.empty:
        raise ValueError("No historical records are available for the selected road.")

    X_latest = latest_rows[feature_columns].copy()

    # The saved M5 preprocessor has no imputer. Never silently invent missing inputs.
    missing_counts = X_latest.isna().sum()
    columns_with_missing = missing_counts[missing_counts > 0]
    if not columns_with_missing.empty:
        details = ", ".join(
            f"{column}: {int(count)}"
            for column, count in columns_with_missing.items()
        )
        raise ValueError(
            "Latest road records contain missing M5 inputs: " + details
        )

    X_processed = models["Preprocessor"].transform(X_latest)

    volume_prediction = models["Traffic volume"].predict(X_processed)
    travel_time_prediction = models["Travel time"].predict(X_processed)
    congestion_numeric = models["Congestion"].predict(X_processed).astype(int)
    accident_probability = models["Accident risk"].predict_proba(X_processed)[:, 1]

    number_to_label = {
        int(number): label
        for label, number in metadata["congestion_label_to_number"].items()
    }
    unknown_labels = sorted(set(congestion_numeric) - set(number_to_label))
    if unknown_labels:
        raise ValueError(
            f"Congestion model returned unknown class codes: {unknown_labels}"
        )

    accident_threshold = float(metadata["accident_risk_threshold"])

    result = latest_rows[["road_id", "timestamp"]].copy()
    if "road_name" in latest_rows.columns:
        result["road_name"] = latest_rows["road_name"].to_numpy()

    result["source_observation_timestamp"] = result["timestamp"]
    result["prediction_timestamp"] = result["timestamp"] + pd.Timedelta(minutes=30)
    result["predicted_traffic_volume"] = np.maximum(volume_prediction, 0)
    result["predicted_travel_time"] = np.maximum(travel_time_prediction, 0)
    result["predicted_congestion_code"] = congestion_numeric
    result["predicted_congestion"] = [
        number_to_label[int(code)] for code in congestion_numeric
    ]
    result["predicted_accident_probability"] = accident_probability
    result["accident_risk_threshold"] = accident_threshold
    result["predicted_accident_risk"] = (
        accident_probability >= accident_threshold
    ).astype(int)
    result["data_status"] = "Historical-data-based 30-minute forecast"

    return result


try:
    df = load_data()
    predictions = load_predictions()
    metadata = load_metadata()
    models = load_models()

except Exception as error:
    st.error(f"Could not load FlowCast files: {error}")
    st.stop()

# 3. SIDEBAR FILTERS
st.sidebar.title("FlowCast Navigation")

pages = [
    "Overview",
    "1. Near-term prediction replay",
    "2. Generate next-30-minute prediction",
    "3. Historical trends",
    "4. Congestion heatmap",
    "5. Road comparison",
    "6. Model performance",
    "7. Feature importance",
    "8. Forecast visualisation",
    "9. Prediction confidence",
    "10. Weather vs traffic",
    "11. Deep Learning (M6)",
    "Data upload"
]

page = st.sidebar.selectbox("Select a view", pages)

roads = sorted(df["road_id"].dropna().unique().tolist())

selected_road = st.sidebar.selectbox(
    "Select road",
    ["All roads"] + roads
)

if selected_road != "All roads":
    road_data = df[df["road_id"] == selected_road].copy()
    road_predictions = predictions[
        predictions["road_id"] == selected_road
    ].copy()
else:
    road_data = df.copy()
    road_predictions = predictions.copy()

if "road_name" in road_data.columns:
    road_names = (
        road_data[["road_id", "road_name"]]
        .drop_duplicates()
        .set_index("road_id")["road_name"]
        .to_dict()
    )
else:
    road_names = {}

# 4. OVERVIEW
if page == "Overview":

    st.header("Corridor overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Processed observations", f"{len(df):,}")
    c2.metric("Road segments", f"{df['road_id'].nunique():,}")
    c3.metric(
        "Test predictions",
        f"{len(predictions):,}"
    )
    c4.metric(
        "Date range",
        f"{df['timestamp'].min():%d %b %Y} – "
        f"{df['timestamp'].max():%d %b %Y}"
    )

    st.subheader("Observed congestion distribution")

    congestion_counts = (
        df["congestion_level"]
        .value_counts()
        .rename_axis("Congestion")
        .reset_index(name="Observations")
    )

    fig = px.bar(
        congestion_counts,
        x="Congestion",
        y="Observations",
        title="Historical congestion distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recent available historical observations")
    st.dataframe(
        road_data.sort_values("timestamp", ascending=False).head(10),
        use_container_width=True
    )

# 5. NEAR-TERM PREDICTION REPLAY
elif page == "1. Near-term prediction replay":

    st.header("Saved next-window prediction replay")

    st.warning(
        "These are saved predictions from the historical test period. "
        "They are not live forecasts."
    )

    if road_predictions.empty:
        st.warning("No saved predictions are available for this road.")
    else:
        latest_time = road_predictions["timestamp"].max()

        selected_time = st.selectbox(
            "Select an available test timestamp",
            sorted(
                road_predictions["timestamp"].dropna().unique(),
                reverse=True
            )
        )

        selected = road_predictions[
            road_predictions["timestamp"] == selected_time
        ]

        st.write(f"Prediction timestamp: **{selected_time}**")

        if selected_road == "All roads":
            st.dataframe(selected, use_container_width=True)
        else:
            row = selected.iloc[0]

            a, b, c, d = st.columns(4)

            a.metric(
                "Predicted traffic volume",
                f"{row['predicted_traffic_volume']:.0f}"
            )

            b.metric(
                "Predicted travel time",
                f"{row['predicted_travel_time']:.2f}"
            )

            c.metric(
                "Predicted congestion",
                str(row["predicted_congestion"])
            )

            d.metric(
                "Accident-risk score",
                f"{row['predicted_accident_probability']:.3f}"
            )

            st.write("Actual and predicted values")
            st.dataframe(selected, use_container_width=True)

# 6. GENERATE NEXT-30-MINUTE PREDICTIONS
elif page == "2. Generate next-30-minute prediction":

    st.header("Generate next-30-minute predictions")

    latest_dataset_time = df["timestamp"].max()
    latest_dataset_label = (
        latest_dataset_time.strftime("%d %b %Y, %H:%M %Z")
        if pd.notna(latest_dataset_time)
        else "unknown"
    )
    st.warning(
        f"This is a historical-data-based forecast. The latest dataset "
        f"timestamp is {latest_dataset_label}. Predictions are for 30 minutes "
        "after each selected road's latest available observation. This page "
        "does not access live traffic sensors."
    )

    st.write(
        "The four saved M5 models and the training-fitted preprocessing "
        "pipeline are loaded from the models folder. No model is retrained."
    )

    if st.button("Generate prediction", type="primary"):
        try:
            generated = generate_next_30_minute_predictions(
                df, selected_road, metadata, models
            )
            st.session_state["flowcast_generated_predictions"] = generated
            st.success(
                f"Generated predictions for {len(generated)} road segment(s)."
            )
        except Exception as error:
            st.session_state.pop("flowcast_generated_predictions", None)
            st.error(f"Prediction could not be generated: {error}")

    generated = st.session_state.get("flowcast_generated_predictions")

    if generated is not None:
        st.subheader("Prediction results")

        display_results = generated.copy()
        display_results["source_observation_timestamp"] = (
            display_results["source_observation_timestamp"].astype(str)
        )
        display_results["prediction_timestamp"] = (
            display_results["prediction_timestamp"].astype(str)
        )

        st.dataframe(
            display_results, use_container_width=True, hide_index=True
        )

        if len(generated) == 1:
            row = generated.iloc[0]
            st.subheader("Selected road forecast")
            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Predicted traffic volume",
                f"{row['predicted_traffic_volume']:.0f}"
            )
            c2.metric(
                "Predicted travel time",
                f"{row['predicted_travel_time']:.2f}"
            )
            c3.metric(
                "Predicted congestion",
                str(row["predicted_congestion"])
            )
            c4.metric(
                "Accident probability",
                f"{row['predicted_accident_probability']:.3f}"
            )

            risk_text = (
                "Above selected accident-risk threshold"
                if row["predicted_accident_risk"] == 1
                else "Below selected accident-risk threshold"
            )
            st.write(
                f"**Accident-risk decision:** {risk_text} "
                f"(threshold = {row['accident_risk_threshold']:.4f})"
            )

        st.caption(
            "The accident-risk probability is a model score. Its binary "
            "decision uses the threshold selected on validation data and "
            "saved in m5_feature_metadata.json."
        )

        csv_bytes = generated.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download generated predictions (CSV)",
            data=csv_bytes,
            file_name="flowcast_generated_30_minute_predictions.csv",
            mime="text/csv"
        )


# 7. HISTORICAL TRENDS
elif page == "3. Historical trends":

    st.header("Historical traffic trends")

    metric = st.selectbox(
        "Select metric",
        ["traffic_volume", "avg_speed", "travel_time", "occupancy"]
    )

    trend = (
        road_data.groupby("timestamp", as_index=False)[metric]
        .mean()
        .sort_values("timestamp")
    )

    fig = px.line(
        trend,
        x="timestamp",
        y=metric,
        title=f"Historical {metric.replace('_', ' ').title()}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Hourly traffic pattern")

    hourly = (
        road_data.groupby("hour", as_index=False)["traffic_volume"]
        .mean()
    )

    fig = px.bar(
        hourly,
        x="hour",
        y="traffic_volume",
        title="Average traffic volume by hour"
    )

    st.plotly_chart(fig, use_container_width=True)


# 7. CONGESTION HEATMAP
elif page == "4. Congestion heatmap":

    st.header("Road × time congestion heatmap")

    congestion_map = df.copy()

    congestion_order = {
        "Free-flow": 0,
        "Moderate": 1,
        "Heavy": 2,
        "Severe": 3
    }

    congestion_map["congestion_number"] = (
        congestion_map["congestion_level"].map(congestion_order)
    )

    congestion_map["date_label"] = (
        congestion_map["timestamp"].dt.strftime("%d %b")
    )

    congestion_map["time_label"] = (
        congestion_map["timestamp"].dt.strftime("%H:%M")
    )

    if selected_road != "All roads":
        congestion_map = congestion_map[
            congestion_map["road_id"] == selected_road
        ]

    heatmap_data = congestion_map.pivot_table(
        index="road_id",
        columns="time_label",
        values="congestion_number",
        aggfunc="mean"
    )

    fig = px.imshow(
        heatmap_data,
        aspect="auto",
        color_continuous_scale=[
            "#2ca25f",
            "#fee08b",
            "#fc8d59",
            "#d73027"
        ],
        labels={
            "x": "Time",
            "y": "Road",
            "color": "Congestion level"
        },
        title="Historical congestion severity"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption("0 = Free-flow, 1 = Moderate, 2 = Heavy, 3 = Severe.")


# 8. ROAD COMPARISON
elif page == "5. Road comparison":

    st.header("Road comparison")

    selected_roads = st.multiselect(
        "Choose roads to compare",
        roads,
        default=roads[:min(5, len(roads))]
    )

    comparison = (
        df[df["road_id"].isin(selected_roads)]
        .groupby(["road_id", "road_name"], as_index=False)
        .agg(
            Average_volume=("traffic_volume", "mean"),
            Average_speed=("avg_speed", "mean"),
            Average_travel_time=("travel_time", "mean")
        )
    )

    st.dataframe(comparison, use_container_width=True)

    metric = st.selectbox(
        "Comparison metric",
        ["Average_volume", "Average_speed", "Average_travel_time"]
    )

    fig = px.bar(
        comparison,
        x="road_id",
        y=metric,
        color="road_id",
        title=f"Road comparison: {metric.replace('_', ' ')}"
    )

    st.plotly_chart(fig, use_container_width=True)

# 9. MODEL PERFORMANCE
elif page == "6. Model performance":

    st.header("M5 model performance")

    if RESULTS_PATH.exists():
        results = pd.read_csv(RESULTS_PATH)
        st.dataframe(results, use_container_width=True)
    else:
        st.warning("The M5 final test results file is missing.")

    st.subheader("Saved test prediction metrics")

    from sklearn.metrics import (
        mean_squared_error,
        mean_absolute_error,
        r2_score,
        f1_score,
        roc_auc_score
    )

    yv = predictions["actual_traffic_volume"]
    pv = predictions["predicted_traffic_volume"]

    yt = predictions["actual_travel_time"]
    pt = predictions["predicted_travel_time"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Volume RMSE",
        f"{np.sqrt(mean_squared_error(yv, pv)):.3f}"
    )

    c2.metric(
        "Volume MAE",
        f"{mean_absolute_error(yv, pv):.3f}"
    )

    c3.metric(
        "Volume R²",
        f"{r2_score(yv, pv):.3f}"
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Travel-time RMSE",
        f"{np.sqrt(mean_squared_error(yt, pt)):.3f}"
    )

    c2.metric(
        "Travel-time MAE",
        f"{mean_absolute_error(yt, pt):.3f}"
    )

    st.subheader("Congestion classification")

    congestion_f1 = f1_score(
        predictions["actual_congestion"],
        predictions["predicted_congestion"],
        average="macro"
    )

    st.metric("Test Macro-F1", f"{congestion_f1:.4f}")

    st.subheader("Accident-risk classification")

    try:
        accident_auc = roc_auc_score(
            predictions["actual_accident_risk"],
            predictions["predicted_accident_probability"]
        )
        st.metric("Test ROC-AUC", f"{accident_auc:.4f}")
    except ValueError:
        st.warning("ROC-AUC could not be calculated for the available data.")

    st.caption(
        "Metrics above are calculated from the saved held-out test predictions."
    )


# 10. FEATURE IMPORTANCE
elif page == "7. Feature importance":

    st.header("Feature importance")

    feature_model = models["Traffic volume"]

    if feature_model is None:
        st.warning("Traffic-volume XGBoost model was not found.")
    elif not hasattr(feature_model, "feature_importances_"):
        st.warning("The selected model does not expose feature_importances_.")
    else:
        importance = np.asarray(feature_model.feature_importances_)

        preprocessor = models["Preprocessor"]

        try:
            names = preprocessor.get_feature_names_out()
            if len(names) != len(importance):
                raise ValueError("Feature-name count does not match model.")
        except Exception:
            names = [f"Encoded feature {i+1}" for i in range(len(importance))]

        importance_df = pd.DataFrame({
            "Feature": names,
            "Importance": importance
        }).sort_values("Importance", ascending=False).head(20)

        fig = px.bar(
            importance_df.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 20 traffic-volume model features"
        )

        st.plotly_chart(fig, use_container_width=True)


# 11. FORECAST VISUALISATION
elif page == "8. Forecast visualisation":

    st.header("Actual versus predicted traffic volume")

    forecast = road_predictions.sort_values("timestamp")

    if forecast.empty:
        st.warning("No prediction records found.")
    else:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=forecast["timestamp"],
            y=forecast["actual_traffic_volume"],
            mode="lines",
            name="Actual volume"
        ))

        fig.add_trace(go.Scatter(
            x=forecast["timestamp"],
            y=forecast["predicted_traffic_volume"],
            mode="lines",
            name="Predicted volume"
        ))

        fig.update_layout(
            title="Held-out test-period forecast comparison",
            xaxis_title="Timestamp",
            yaxis_title="Traffic volume"
        )

        st.plotly_chart(fig, use_container_width=True)


# 12. PREDICTION CONFIDENCE / EMPIRICAL ERROR
elif page == "9. Prediction confidence":

    st.header("Prediction uncertainty")

    st.info(
        "These are empirical test-error bands, not calibrated "
        "probabilistic prediction intervals."
    )

    residual = (
        predictions["actual_traffic_volume"]
        - predictions["predicted_traffic_volume"]
    )

    lower_error = residual.quantile(0.05)
    upper_error = residual.quantile(0.95)

    forecast = road_predictions.sort_values("timestamp").copy()

    if forecast.empty:
        st.warning("No prediction records found.")
    else:
        forecast["lower_empirical_bound"] = (
            forecast["predicted_traffic_volume"] + lower_error
        ).clip(lower=0)

        forecast["upper_empirical_bound"] = (
            forecast["predicted_traffic_volume"] + upper_error
        ).clip(lower=0)

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=forecast["timestamp"],
            y=forecast["upper_empirical_bound"],
            line=dict(width=0),
            showlegend=False
        ))

        fig.add_trace(go.Scatter(
            x=forecast["timestamp"],
            y=forecast["lower_empirical_bound"],
            fill="tonexty",
            line=dict(width=0),
            name="Empirical 90% error band"
        ))

        fig.add_trace(go.Scatter(
            x=forecast["timestamp"],
            y=forecast["predicted_traffic_volume"],
            mode="lines",
            name="Predicted volume"
        ))

        fig.update_layout(
            title="Prediction and empirical test-error band",
            xaxis_title="Timestamp",
            yaxis_title="Traffic volume"
        )

        st.plotly_chart(fig, use_container_width=True)


# 13. WEATHER VS TRAFFIC
elif page == "10. Weather vs traffic":

    st.header("Weather versus traffic")

    weather_metric = st.selectbox(
        "Weather variable",
        ["rainfall", "temperature", "visibility"]
    )

    weather_summary = (
        road_data.groupby("weather_condition", as_index=False)
        .agg(
            Average_volume=("traffic_volume", "mean"),
            Average_speed=("avg_speed", "mean"),
            Average_weather=(weather_metric, "mean")
        )
    )

    st.dataframe(weather_summary, use_container_width=True)

    fig = px.scatter(
        road_data.sample(min(5000, len(road_data)), random_state=42),
        x=weather_metric,
        y="traffic_volume",
        color="weather_condition",
        title=f"{weather_metric.title()} versus traffic volume",
        opacity=0.6
    )

    st.plotly_chart(fig, use_container_width=True)


# 14. DEEP LEARNING (M6)
elif page == "11. Deep Learning (M6)":

    st.header("Deep Learning traffic prediction — M6 LSTM")

    st.warning(
        "This prediction uses historical dataset observations and the saved M6 LSTM model. "
        "It is not a live traffic forecast and does not access live traffic sensors."
    )

    st.write(
        "The M6 model uses the previous 8 consecutive observations "
        "(4 hours of history) to predict traffic volume 30 minutes ahead."
    )

    # Select a specific road
    if selected_road == "All roads":
        m6_road = st.selectbox(
            "Select road segment for M6 prediction",
            sorted(df["road_id"].dropna().unique())
        )
    else:
        m6_road = selected_road
        st.write(f"**Selected road:** {m6_road}")

    # Get observations for the selected road
    m6_road_data = (
        df[df["road_id"] == m6_road]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Find the latest valid sequence of 8 observations
    valid_history = None

    for end_index in range(len(m6_road_data) - 1, 6, -1):
        candidate = m6_road_data.iloc[end_index - 7:end_index + 1].copy()

        time_gaps = candidate["timestamp"].diff().dropna()

        if (time_gaps == pd.Timedelta(minutes=30)).all():
            valid_history = candidate
            break

    if valid_history is None:
        st.error(
            "No valid sequence of 8 consecutive 30-minute observations was found for this road."
        )

    else:
        st.subheader("Input observation history")

        st.dataframe(
            valid_history[["timestamp", "road_id", "traffic_volume"]],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "The eight observations above are used as input to the LSTM."
        )

        if st.button("Generate M6 prediction", type="primary"):

            try:
                result = predict_traffic_volume(
                    valid_history,
                    project_dir=ROOT
                )

                st.session_state["flowcast_m6_prediction"] = result
                st.session_state["flowcast_m6_road"] = m6_road

            except Exception as error:
                st.session_state.pop("flowcast_m6_prediction", None)
                st.error(f"M6 prediction failed: {error}")

        result = st.session_state.get("flowcast_m6_prediction")

        if (
            result is not None
            and st.session_state.get("flowcast_m6_road") == m6_road
        ):
            st.subheader("M6 prediction result")

            c1, c2 = st.columns(2)

            c1.metric(
                "Predicted traffic volume",
                f"{result['predicted_traffic_volume']:.2f}"
            )

            c2.metric(
                "Prediction time",
                result["prediction_time"].strftime("%d %b %Y, %H:%M")
            )

            st.success("M6 LSTM prediction generated successfully.")

            st.write(
                f"**Road segment:** {result['road_id']}"
            )

            st.write(
                f"**Prediction horizon:** 30 minutes ahead"
            )

            st.caption(
                "This result is generated using the saved M6 model. "
                "The model is loaded for inference; it is not retrained."
            )


# 15. DATA UPLOAD
elif page == "Data upload":

    st.header("Data upload")

    st.warning(
        "This module currently previews uploaded CSV files only. "
        "It does not automatically run the full cleaning and retraining pipeline."
    )

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            uploaded_data = pd.read_csv(uploaded_file)

            st.success("CSV uploaded and read successfully.")

            st.write("Shape:", uploaded_data.shape)
            st.dataframe(uploaded_data.head(10), use_container_width=True)

        except Exception as error:
            st.error(f"Could not read uploaded CSV: {error}")


# 15. FOOTER
st.sidebar.caption("FlowCast | Classical ML & Deep Learning Dashboard")
st.sidebar.caption("Historical batch data and saved models")
