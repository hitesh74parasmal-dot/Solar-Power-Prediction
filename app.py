# ============================================================
# SOLAR POWER GENERATION PREDICTION & RESOURCE SCHEDULING
# STEP 17 - COMPLETE STREAMLIT DASHBOARD
# ============================================================

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Solar Intelligence Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "spg.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "model_features.pkl")
METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.pkl")

MODEL_COMPARISON_PATH = os.path.join(
    RESULT_DIR, "model_comparison.csv"
)

CV_RESULTS_PATH = os.path.join(
    RESULT_DIR, "cv_fold_results.csv"
)

TEST_COMPARISON_PATH = os.path.join(
    RESULT_DIR, "model_test_comparison.csv"
)

TEST_METRICS_PATH = os.path.join(
    RESULT_DIR, "model_test_metrics.csv"
)

PREDICTIONS_PATH = os.path.join(
    RESULT_DIR, "predictions.csv"
)

FEATURE_IMPORTANCE_PATH = os.path.join(
    RESULT_DIR, "feature_importance.csv"
)

# ============================================================
# 3. FEATURE DEFINITIONS
# ============================================================

FEATURE_NAMES = [
    "temperature_2_m_above_gnd",
    "relative_humidity_2_m_above_gnd",
    "mean_sea_level_pressure_MSL",
    "total_precipitation_sfc",
    "total_cloud_cover_sfc",
    "high_cloud_cover_high_cld_lay",
    "medium_cloud_cover_mid_cld_lay",
    "low_cloud_cover_low_cld_lay",
    "shortwave_radiation_backwards_sfc",
    "wind_speed_10_m_above_gnd",
    "wind_direction_10_m_above_gnd",
    "angle_of_incidence",
    "zenith",
    "azimuth"
]

TARGET = "generated_power_kw"

FEATURE_LABELS = {
    "temperature_2_m_above_gnd": "Temperature",
    "relative_humidity_2_m_above_gnd": "Relative Humidity",
    "mean_sea_level_pressure_MSL": "Sea Level Pressure",
    "total_precipitation_sfc": "Precipitation",
    "total_cloud_cover_sfc": "Total Cloud Cover",
    "high_cloud_cover_high_cld_lay": "High Cloud Cover",
    "medium_cloud_cover_mid_cld_lay": "Medium Cloud Cover",
    "low_cloud_cover_low_cld_lay": "Low Cloud Cover",
    "shortwave_radiation_backwards_sfc": "Solar Radiation",
    "wind_speed_10_m_above_gnd": "Wind Speed",
    "wind_direction_10_m_above_gnd": "Wind Direction",
    "angle_of_incidence": "Angle of Incidence",
    "zenith": "Zenith",
    "azimuth": "Azimuth"
}

# ============================================================
# 4. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    .stApp {
        background-color: #101820;
        color: #FFFFFF;
    }

    section[data-testid="stSidebar"] {
        background-color: #17232D;
    }

    h1, h2, h3 {
        color: #F5F7FA;
    }

    div[data-testid="stMetric"] {
        background-color: #1D303D;
        border: 1px solid #344955;
        padding: 16px;
        border-radius: 10px;
    }

    div[data-testid="stMetricLabel"] {
        color: #D5DEE5;
    }

    div[data-testid="stMetricValue"] {
        color: #FFFFFF;
    }

    .project-header {
        padding: 22px;
        background-color: #1D303D;
        border-radius: 12px;
        margin-bottom: 20px;
        border-left: 5px solid #F4C542;
    }

    .info-card {
        padding: 18px;
        background-color: #1D303D;
        border-radius: 10px;
        margin-bottom: 12px;
    }

    .small-note {
        color: #B8C5CE;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 5. DATA LOADING
# ============================================================

@st.cache_data
def load_dataset():
    if not os.path.exists(DATA_PATH):
        return None

    data = pd.read_csv(DATA_PATH)

    if TARGET not in data.columns:
        return None

    return data


@st.cache_resource
def load_model():
    if not os.path.exists(BEST_MODEL_PATH):
        return None

    return joblib.load(BEST_MODEL_PATH)


@st.cache_resource
def load_features():
    if os.path.exists(FEATURES_PATH):
        return joblib.load(FEATURES_PATH)

    return FEATURE_NAMES


@st.cache_data
def load_metadata():
    if os.path.exists(METADATA_PATH):
        try:
            return joblib.load(METADATA_PATH)
        except Exception:
            pass

    json_path = os.path.join(MODEL_DIR, "model_metadata.json")

    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as file:
                return json.load(file)
        except Exception:
            pass

    return {}


def load_result_file(path):
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return None

    return None


# ============================================================
# 6. TABLE DISPLAY FUNCTION
# ============================================================

def show_table(data, **kwargs):
    """
    Display tables with serial numbers beginning from 1.
    """

    if data is None or data.empty:
        st.info("No data available.")
        return

    display_data = data.copy()

    if "S.No." in display_data.columns:
        display_data = display_data.drop(columns=["S.No."])

    display_data.insert(
        0,
        "S.No.",
        range(1, len(display_data) + 1)
    )

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True,
        **kwargs
    )


# ============================================================
# 7. INITIALIZE PROJECT
# ============================================================

data = load_dataset()
model = load_model()
model_features = load_features()
metadata = load_metadata()

model_comparison = load_result_file(MODEL_COMPARISON_PATH)
cv_results = load_result_file(CV_RESULTS_PATH)
test_comparison = load_result_file(TEST_COMPARISON_PATH)
test_metrics = load_result_file(TEST_METRICS_PATH)
predictions = load_result_file(PREDICTIONS_PATH)
feature_importance = load_result_file(FEATURE_IMPORTANCE_PATH)

if data is None:
    st.error(
        "Dataset not found or target column is missing. "
        "Place spg.csv in the same folder as app.py."
    )
    st.stop()

missing_features = [
    feature for feature in FEATURE_NAMES
    if feature not in data.columns
]

if missing_features:
    st.error(f"Missing dataset features: {missing_features}")
    st.stop()

if model is None:
    st.error(
        "Trained model not found. Run `python train_model.py` first."
    )
    st.stop()

# ============================================================
# 8. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("☀️ Solar Intelligence")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Dataset Analysis",
        "Model Performance",
        "Cross-Validation",
        "Feature Importance",
        "Test Predictions",
        "Solar Power Prediction",
        "Resource Scheduling",
        "Project Information"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "AI/ML-Based Solar Power Generation Prediction "
    "and Resource Scheduling"
)

# ============================================================
# 9. DASHBOARD HEADER
# ============================================================

def page_header(title, description):
    st.markdown(
        f"""
        <div class="project-header">
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# PAGE 1 - DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    page_header(
        "Solar Intelligence Dashboard",
        "AI/ML-Based Solar Power Generation Prediction "
        "and Resource Scheduling"
    )

    st.subheader("Project Overview")

    st.write(
        "This system estimates solar power generation using "
        "weather conditions and solar geometry features. "
        "It also provides a simulated resource scheduling module."
    )

    total_records = len(data)
    total_features = len(FEATURE_NAMES)
    average_power = data[TARGET].mean()
    maximum_power = data[TARGET].max()
    minimum_power = data[TARGET].min()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Dataset Records", f"{total_records:,}")
    col2.metric("Input Features", total_features)
    col3.metric("Average Power", f"{average_power:.2f} kW")
    col4.metric("Maximum Power", f"{maximum_power:.2f} kW")

    st.markdown("---")

    st.subheader("Generated Power Distribution")

    fig = px.histogram(
        data,
        x=TARGET,
        nbins=35,
        title="Distribution of Generated Solar Power",
        labels={TARGET: "Generated Power (kW)"},
        marginal="box"
    )

    fig.update_layout(
        template="plotly_dark",
        height=420
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")

    show_table(data.head(10))

    st.markdown("---")

    st.subheader("Selected Machine Learning Model")

    selected_model = metadata.get(
        "best_model",
        metadata.get("selected_model", "Extra Trees Regression")
    )

    if isinstance(selected_model, dict):
        selected_model = selected_model.get(
            "name", "Extra Trees Regression"
        )

    st.success(f"Selected Model: {selected_model}")

    st.caption(
        "The selected model is determined using chronological "
        "cross-validation, not by selecting the best score on "
        "the held-out test set."
    )


# ============================================================
# PAGE 2 - DATASET ANALYSIS
# ============================================================

elif page == "Dataset Analysis":

    page_header(
        "Dataset Analysis",
        "Explore the solar power dataset and its input features."
    )

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", f"{len(data):,}")
    col2.metric("Total Columns", len(data.columns))
    col3.metric(
        "Missing Values",
        int(data.isnull().sum().sum())
    )

    st.subheader("Dataset Preview")

    show_table(data.head(20))

    st.subheader("Statistical Summary")

    show_table(
        data.describe().T.reset_index().rename(
            columns={"index": "Feature"}
        ).round(3)
    )

    st.subheader("Feature Distribution")

    selected_feature = st.selectbox(
        "Select a feature",
        FEATURE_NAMES
    )

    fig = px.histogram(
        data,
        x=selected_feature,
        nbins=30,
        title=FEATURE_LABELS.get(
            selected_feature, selected_feature
        )
    )

    fig.update_layout(template="plotly_dark")

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Correlation")

    correlation = data[FEATURE_NAMES + [TARGET]].corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        title="Feature Correlation Heatmap"
    )

    fig.update_layout(template="plotly_dark", height=650)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Generated Power Statistics")

    st.write(data[TARGET].describe().round(3))


# ============================================================
# PAGE 3 - MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    page_header(
        "Model Performance",
        "Compare the performance of the trained regression models."
    )

    if model_comparison is None:
        st.warning(
            "Model comparison file not found. "
            "Run train_model.py again."
        )
    else:

        st.subheader("Cross-Validation Model Comparison")

        show_table(model_comparison.round(4))

        if "Model" in model_comparison.columns:

            metric_options = [
                col for col in
                ["MAE", "RMSE", "R2 Score"]
                if col in model_comparison.columns
            ]

            if metric_options:

                selected_metric = st.selectbox(
                    "Select evaluation metric",
                    metric_options
                )

                fig = px.bar(
                    model_comparison,
                    x="Model",
                    y=selected_metric,
                    title=f"Model Comparison - {selected_metric}",
                    text_auto=".3f"
                )

                fig.update_layout(
                    template="plotly_dark",
                    xaxis_tickangle=-25
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    st.markdown("---")

    st.subheader("Independent Test Set Comparison")

    if test_comparison is not None:

        show_table(test_comparison.round(4))

        if "Model" in test_comparison.columns:

            metric_options = [
                col for col in
                ["MAE", "RMSE", "R2 Score"]
                if col in test_comparison.columns
            ]

            if metric_options:

                selected_metric = st.selectbox(
                    "Test metric",
                    metric_options
                )

                fig = px.bar(
                    test_comparison,
                    x="Model",
                    y=selected_metric,
                    title=f"Independent Test Results - {selected_metric}",
                    text_auto=".3f"
                )

                fig.update_layout(
                    template="plotly_dark",
                    xaxis_tickangle=-25
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    else:
        st.info("Independent test comparison is not available.")


# ============================================================
# PAGE 4 - CROSS VALIDATION
# ============================================================

elif page == "Cross-Validation":

    page_header(
        "Cross-Validation Analysis",
        "Examine model performance across chronological validation folds."
    )

    if cv_results is None:

        st.warning(
            "Cross-validation results not found. "
            "Run the latest train_model.py."
        )

    else:

        st.subheader("Fold Results")

        show_table(cv_results.round(4))

        possible_model_columns = [
            "Model",
            "model",
            "Model Name"
        ]

        model_column = next(
            (
                col for col in possible_model_columns
                if col in cv_results.columns
            ),
            None
        )

        if model_column:

            selected_model_name = st.selectbox(
                "Select model",
                sorted(
                    cv_results[model_column].dropna().unique()
                )
            )

            selected_rows = cv_results[
                cv_results[model_column] == selected_model_name
            ]

            st.subheader(
                f"{selected_model_name} - Fold Performance"
            )

            show_table(selected_rows.round(4))

            metric = next(
                (
                    col for col in
                    ["RMSE", "MAE", "R2 Score", "R2"]
                    if col in selected_rows.columns
                ),
                None
            )

            if metric:

                fig = px.line(
                    selected_rows,
                    y=metric,
                    markers=True,
                    title=f"{metric} Across Validation Folds"
                )

                fig.update_layout(template="plotly_dark")

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        else:
            st.info(
                "The cross-validation file does not contain "
                "a recognized model-name column."
            )


# ============================================================
# PAGE 5 - FEATURE IMPORTANCE
# ============================================================

elif page == "Feature Importance":

    page_header(
        "Feature Importance",
        "Understand which input features contribute most to predictions."
    )

    if feature_importance is None:

        st.warning(
            "Feature importance file not found. "
            "Run train_model.py again."
        )

    else:

        st.subheader("Feature Importance Results")

        show_table(feature_importance.round(4))

        feature_column = next(
            (
                col for col in
                ["Feature", "feature", "Feature Name"]
                if col in feature_importance.columns
            ),
            None
        )

        importance_column = next(
            (
                col for col in
                [
                    "Importance",
                    "importance",
                    "Permutation Importance",
                    "Mean Importance"
                ]
                if col in feature_importance.columns
            ),
            None
        )

        if feature_column and importance_column:

            plot_data = feature_importance.sort_values(
                importance_column,
                ascending=True
            )

            fig = px.bar(
                plot_data,
                x=importance_column,
                y=feature_column,
                orientation="h",
                title="Permutation Feature Importance"
            )

            fig.update_layout(
                template="plotly_dark",
                height=650
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.info(
                "Permutation importance measures how much model "
                "performance changes when a feature is shuffled. "
                "A negative value can indicate that the feature "
                "did not help on the evaluated validation data."
            )

        else:
            st.warning(
                "Could not identify the feature and importance "
                "columns in the CSV."
            )


# ============================================================
# PAGE 6 - TEST PREDICTIONS
# ============================================================

elif page == "Test Predictions":

    page_header(
        "Test Predictions",
        "Compare actual solar power generation with model predictions."
    )

    if predictions is None:

        st.warning(
            "Predictions file not found. "
            "Run train_model.py again."
        )

    else:

        st.subheader("Prediction Dataset")

        show_table(predictions.head(50).round(3))

        actual_column = next(
            (
                col for col in
                ["Actual", "Actual_Power", "actual", TARGET]
                if col in predictions.columns
            ),
            None
        )

        predicted_column = next(
            (
                col for col in
                [
                    "Predicted",
                    "Predicted_Power",
                    "Prediction",
                    "predicted"
                ]
                if col in predictions.columns
            ),
            None
        )

        if actual_column and predicted_column:

            actual_values = predictions[actual_column]
            predicted_values = predictions[predicted_column]

            mae = np.mean(
                np.abs(actual_values - predicted_values)
            )

            rmse = np.sqrt(
                np.mean(
                    (actual_values - predicted_values) ** 2
                )
            )

            col1, col2 = st.columns(2)

            col1.metric("Prediction MAE", f"{mae:.2f} kW")
            col2.metric("Prediction RMSE", f"{rmse:.2f} kW")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    y=actual_values,
                    mode="lines",
                    name="Actual Power"
                )
            )

            fig.add_trace(
                go.Scatter(
                    y=predicted_values,
                    mode="lines",
                    name="Predicted Power"
                )
            )

            fig.update_layout(
                title="Actual vs Predicted Solar Power",
                xaxis_title="Test Record",
                yaxis_title="Generated Power (kW)",
                template="plotly_dark",
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            parity_fig = px.scatter(
                x=actual_values,
                y=predicted_values,
                labels={
                    "x": "Actual Power (kW)",
                    "y": "Predicted Power (kW)"
                },
                title="Actual vs Predicted Power"
            )

            min_value = min(
                actual_values.min(),
                predicted_values.min()
            )

            max_value = max(
                actual_values.max(),
                predicted_values.max()
            )

            parity_fig.add_shape(
                type="line",
                x0=min_value,
                y0=min_value,
                x1=max_value,
                y1=max_value,
                line=dict(dash="dash")
            )

            parity_fig.update_layout(template="plotly_dark")

            st.plotly_chart(
                parity_fig,
                use_container_width=True
            )

        else:

            st.info(
                "The prediction CSV does not contain recognizable "
                "actual and predicted value columns."
            )


# ============================================================
# PAGE 7 - SOLAR POWER PREDICTION
# ============================================================

elif page == "Solar Power Prediction":

    page_header(
        "Solar Power Prediction",
        "Estimate generated solar power from weather and solar conditions."
    )

    st.info(
        "Enter the 14 input features to estimate generated power. "
        "This is a feature-based estimate, not a live or "
        "timestamp-based forecast."
    )

    input_values = {}

    with st.form("solar_prediction_form"):

        st.subheader("Weather Conditions")

        col1, col2 = st.columns(2)

        for index, feature in enumerate(FEATURE_NAMES):

            median_value = float(data[feature].median())

            if index % 2 == 0:
                with col1:
                    input_values[feature] = st.number_input(
                        FEATURE_LABELS.get(feature, feature),
                        value=median_value,
                        format="%.4f",
                        key=f"input_{feature}"
                    )
            else:
                with col2:
                    input_values[feature] = st.number_input(
                        FEATURE_LABELS.get(feature, feature),
                        value=median_value,
                        format="%.4f",
                        key=f"input_{feature}"
                    )

        submitted = st.form_submit_button(
            "Predict Solar Power",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=list(model_features)
        )

        try:

            prediction = float(model.predict(input_df)[0])

            # Generated solar power cannot be negative.
            prediction = max(0.0, prediction)

            st.markdown("---")

            st.success("Prediction completed successfully.")

            col1, col2 = st.columns(2)

            col1.metric(
                "Estimated Generated Power",
                f"{prediction:.2f} kW"
            )

            col2.metric(
                "Prediction Status",
                "Successful"
            )

            st.session_state["latest_prediction"] = prediction

            st.subheader("Input Summary")

            input_summary = pd.DataFrame(
                list(input_values.items()),
                columns=["Feature", "Input Value"]
            )

            input_summary["Feature"] = input_summary[
                "Feature"
            ].map(
                lambda x: FEATURE_LABELS.get(x, x)
            )

            show_table(input_summary.round(4))

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ============================================================
# PAGE 8 - RESOURCE SCHEDULING
# ============================================================

elif page == "Resource Scheduling":

    page_header(
        "Solar Resource Scheduling",
        "Simulate allocation of estimated solar power to different needs."
    )

    st.info(
        "This module is a resource allocation simulation. "
        "It does not control a real electrical grid or battery."
    )

    default_power = float(data[TARGET].median())

    if "latest_prediction" in st.session_state:

        default_power = float(
            st.session_state["latest_prediction"]
        )

    st.subheader("Available Solar Power")

    available_power = st.number_input(
        "Available Solar Power (kW)",
        min_value=0.0,
        value=max(0.0, default_power),
        step=10.0
    )

    st.markdown("---")

    st.subheader("Resource Requirements")

    col1, col2 = st.columns(2)

    with col1:

        hospital_demand = st.number_input(
            "Hospital Demand (kW)",
            min_value=0.0,
            value=100.0
        )

        industrial_demand = st.number_input(
            "Industrial Demand (kW)",
            min_value=0.0,
            value=200.0
        )

    with col2:

        residential_demand = st.number_input(
            "Residential Demand (kW)",
            min_value=0.0,
            value=150.0
        )

        battery_reserve = st.number_input(
            "Battery Reserve (kW)",
            min_value=0.0,
            value=50.0
        )

    if st.button(
        "Run Resource Scheduling",
        use_container_width=True
    ):

        remaining_power = available_power

        allocations = []

        requirements = [
            ("Hospital", hospital_demand),
            ("Industrial", industrial_demand),
            ("Residential", residential_demand),
            ("Battery Reserve", battery_reserve)
        ]

        for name, demand in requirements:

            allocated = min(
                remaining_power,
                demand
            )

            remaining_power -= allocated

            percentage = (
                allocated / demand * 100
                if demand > 0 else 0
            )

            allocations.append({
                "Resource": name,
                "Required Power (kW)": demand,
                "Allocated Power (kW)": allocated,
                "Unmet Demand (kW)": demand - allocated,
                "Fulfilment (%)": percentage
            })

        allocation_df = pd.DataFrame(allocations)

        st.session_state["allocation_results"] = allocation_df

        st.subheader("Allocation Results")

        show_table(allocation_df.round(2))

        total_allocated = allocation_df[
            "Allocated Power (kW)"
        ].sum()

        total_demand = allocation_df[
            "Required Power (kW)"
        ].sum()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Available Power",
            f"{available_power:.2f} kW"
        )

        col2.metric(
            "Allocated Power",
            f"{total_allocated:.2f} kW"
        )

        col3.metric(
            "Remaining Power",
            f"{remaining_power:.2f} kW"
        )

        fig = px.bar(
            allocation_df,
            x="Resource",
            y=[
                "Required Power (kW)",
                "Allocated Power (kW)"
            ],
            barmode="group",
            title="Required vs Allocated Power"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if total_allocated >= total_demand:

            st.success(
                "All configured resource demands have been fulfilled."
            )

        else:

            st.warning(
                "Available power is insufficient to fulfil "
                "all configured demands."
            )

        st.caption(
            "Allocation follows the priority order shown in the table. "
            "The battery reserve is treated as the final allocation "
            "category, not as a measured battery state of charge."
        )


# ============================================================
# PAGE 9 - PROJECT INFORMATION
# ============================================================

elif page == "Project Information":

    page_header(
        "Project Information",
        "AI/ML-Based Solar Power Generation Prediction "
        "and Resource Scheduling"
    )

    st.subheader("Project Objective")

    st.write(
        "The objective of this project is to estimate solar power "
        "generation using weather and solar geometry information "
        "and demonstrate a basic resource scheduling strategy."
    )

    st.subheader("Dataset Details")

    details = {
        "Dataset File": "spg.csv",
        "Total Records": len(data),
        "Input Features": len(FEATURE_NAMES),
        "Target Variable": TARGET,
        "Prediction Unit": "Kilowatts (kW)"
    }

    details_df = pd.DataFrame(
        list(details.items()),
        columns=["Parameter", "Value"]
    )

    show_table(details_df)

    st.subheader("Machine Learning Algorithms")

    algorithms = [
        "Linear Regression",
        "Polynomial Regression",
        "Decision Tree Regression",
        "Random Forest Regression",
        "Extra Trees Regression",
        "Gradient Boosting Regression",
        "HistGradientBoosting Regression"
    ]

    for algorithm in algorithms:
        st.write(f"• {algorithm}")

    st.subheader("Project Workflow")

    workflow = [
        "1. Load the solar power dataset.",
        "2. Validate and inspect the dataset.",
        "3. Prepare the input features and target.",
        "4. Split data chronologically.",
        "5. Train multiple regression models.",
        "6. Evaluate models using chronological cross-validation.",
        "7. Select the model using validation performance.",
        "8. Evaluate the selected model on the independent test set.",
        "9. Estimate solar power from user-provided inputs.",
        "10. Simulate resource allocation."
    ]

    for step in workflow:
        st.write(step)

    st.subheader("Important Limitations")

    st.warning(
        """
        - The dataset does not contain an explicit timestamp column.
        - Predictions are feature-based estimates, not verified
          real-time or 15-minute forecasts.
        - Resource scheduling is a simulation, not an actual
          grid-control system.
        - Battery reserve and consumer demands are user-configured
          assumptions.
        - Model performance may change when weather and seasonal
          conditions differ from the training data.
        - This project is an educational AI/ML prototype.
        """
    )

    st.markdown("---")

    st.caption(
        "Solar Intelligence Dashboard | AI/ML Project"
    )


# ============================================================
# 10. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <center>
        <p class="small-note">
            Solar Intelligence Dashboard |
            AI/ML-Based Solar Power Generation Prediction
            and Resource Scheduling
        </p>
    </center>
    """,
    unsafe_allow_html=True
)