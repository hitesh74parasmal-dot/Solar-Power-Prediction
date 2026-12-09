from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)

from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    PolynomialFeatures,
    StandardScaler,
)

from sklearn.tree import DecisionTreeRegressor


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_PATH = PROJECT_DIR / "spg.csv"

MODELS_DIR = PROJECT_DIR / "models"

RESULTS_DIR = PROJECT_DIR / "results"

TARGET_COLUMN = "generated_power_kw"

RANDOM_STATE = 42

TEST_FRACTION = 0.20

CV_SPLITS = 4

# The dataset report states that CSV row order is chronological.
# No timestamp is present, so preserve original row order.

MODELS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_section(title: str) -> None:

    print("\n" + "=" * 70)

    print(title)

    print("=" * 70)


def calculate_metrics(
    actual,
    predicted
) -> dict[str, float]:

    actual_array = np.asarray(
        actual,
        dtype=float
    )

    predicted_array = np.asarray(
        predicted,
        dtype=float
    )

    mse = mean_squared_error(
        actual_array,
        predicted_array
    )

    r2 = (
        r2_score(actual_array, predicted_array)
        if len(actual_array) > 1
        else float("nan")
    )

    return {

        "MAE": float(
            mean_absolute_error(
                actual_array,
                predicted_array
            )
        ),

        "MSE": float(mse),

        "RMSE": float(np.sqrt(mse)),

        "R2 Score": float(r2),

    }


def save_csv(
    dataframe: pd.DataFrame,
    filename: str
) -> Path:

    path = RESULTS_DIR / filename

    dataframe.to_csv(
        path,
        index=False
    )

    return path


def save_pickle(
    value: Any,
    filename: str
) -> Path:

    path = MODELS_DIR / filename

    with path.open("wb") as file:

        pickle.dump(
            value,
            file
        )

    return path


# ============================================================
# 3. DEFINE SEVEN ML MODELS
# ============================================================

def build_models() -> dict[str, Pipeline]:

    return {

        "Linear Regression": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                LinearRegression()
            ),

        ]),

        "Polynomial Regression": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "scaler",
                StandardScaler()
            ),

            (
                "polynomial",
                PolynomialFeatures(
                    degree=2,
                    include_bias=False
                )
            ),

            (
                "polynomial_scaler",
                StandardScaler()
            ),

            (
                "model",
                LinearRegression()
            ),

        ]),

        "Decision Tree Regression": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                DecisionTreeRegressor(
                    max_depth=12,
                    min_samples_leaf=5,
                    random_state=RANDOM_STATE
                )
            ),

        ]),

        "Random Forest Regression": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                RandomForestRegressor(
                    n_estimators=350,
                    max_depth=18,
                    min_samples_leaf=3,
                    max_features=0.9,
                    n_jobs=-1,
                    random_state=RANDOM_STATE
                )
            ),

        ]),

        "Extra Trees Regression": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=350,
                    min_samples_leaf=3,
                    max_features=0.9,
                    n_jobs=-1,
                    random_state=RANDOM_STATE
                )
            ),

        ]),

        "Gradient Boosting Regression": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=250,
                    learning_rate=0.04,
                    max_depth=2,
                    min_samples_leaf=5,
                    subsample=0.85,
                    loss="huber",
                    random_state=RANDOM_STATE
                )
            ),

        ]),

        "HistGradientBoosting Regression": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    min_samples_leaf=20,
                    l2_regularization=2.0,
                    early_stopping=False,
                    random_state=RANDOM_STATE
                )
            ),

        ]),

    }


# ============================================================
# 4. LOAD AND VALIDATE DATASET
# ============================================================

print_section("1. LOAD AND VALIDATE DATASET")

if not DATASET_PATH.exists():

    raise FileNotFoundError(
        "spg.csv not found. "
        "Put it in the same folder as train_model.py."
    )


# Preserve original row order.

df = pd.read_csv(DATASET_PATH)

df = df.loc[
    :,
    ~df.columns.astype(str).str.match(r"^Unnamed")
].copy()


if TARGET_COLUMN not in df.columns:

    raise ValueError(
        f"Target column {TARGET_COLUMN} not found."
    )


for column in df.columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


initial_rows = len(df)

df = df.dropna(
    subset=[TARGET_COLUMN]
).copy().reset_index(drop=True)

removed_rows = initial_rows - len(df)


feature_columns = [

    column for column in df.columns

    if column != TARGET_COLUMN

]


if len(feature_columns) != 14:

    warnings.warn(
        f"Expected 14 features but found {len(feature_columns)}."
    )


if len(df) < 100:

    raise ValueError(
        "Insufficient dataset records."
    )


X = df[feature_columns].copy()

y = df[TARGET_COLUMN].astype(float).copy()


print("Dataset:", DATASET_PATH.name)

print("Rows:", len(df))

print("Input features:", len(feature_columns))

print("Target:", TARGET_COLUMN)

print("Removed target rows:", removed_rows)

print(
    "Missing input values:",
    int(X.isna().sum().sum())
)

print(
    "Duplicate rows:",
    int(df.duplicated().sum())
)

print("\nFeature names:")

for feature in feature_columns:

    print("-", feature)


# ============================================================
# 5. CHRONOLOGICAL DEVELOPMENT / TEST SPLIT
# ============================================================

print_section("2. CHRONOLOGICAL DEVELOPMENT / TEST SPLIT")


split_index = int(
    len(df) * (1.0 - TEST_FRACTION)
)


X_development = X.iloc[
    :split_index
].copy()

y_development = y.iloc[
    :split_index
].copy()


X_test = X.iloc[
    split_index:
].copy()

y_test = y.iloc[
    split_index:
].copy()


print(
    "Development rows:",
    len(X_development)
)

print(
    "Final test rows:",
    len(X_test)
)

print(
    "Final test data is kept separate from model selection."
)


# ============================================================
# 6. EXPLORATORY DATA ANALYSIS
# ============================================================

print_section("3. GENERATING EXPLORATORY DATA ANALYSIS GRAPHS")


sns.set_theme(
    style="whitegrid"
)


correlation = df.corr(
    numeric_only=True
)


# Correlation heatmap.

plt.figure(
    figsize=(15, 11)
)

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7},
    linewidths=0.3
)

plt.title(
    "Solar Dataset Correlation Heatmap"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "correlation_heatmap.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close()


# Feature correlations.

feature_correlations = (

    correlation[TARGET_COLUMN]

    .drop(TARGET_COLUMN)

    .sort_values()

    .rename("Pearson Correlation")

    .rename_axis("Feature")

    .reset_index()

)


save_csv(
    feature_correlations,
    "feature_correlations.csv"
)


plot_data = feature_correlations.sort_values(
    "Pearson Correlation"
)

bar_colors = [

    "#C0392B" if value < 0 else "#1F618D"

    for value in plot_data["Pearson Correlation"]

]


plt.figure(
    figsize=(11, 7)
)

plt.barh(
    plot_data["Feature"],
    plot_data["Pearson Correlation"],
    color=bar_colors,
    edgecolor="black",
    linewidth=0.4
)

plt.axvline(
    0,
    color="black",
    linewidth=0.8
)

plt.xlabel(
    "Pearson Correlation Coefficient"
)

plt.title(
    "Feature Correlation with Generated Power"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_correlation.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close()


# Target distribution.

plt.figure(
    figsize=(10, 5)
)

plt.hist(
    y_development,
    bins=30,
    alpha=0.65,
    label="Development Data"
)

plt.hist(
    y_test,
    bins=30,
    alpha=0.65,
    label="Final Test Data"
)

plt.xlabel(
    "Generated Power (kW)"
)

plt.ylabel(
    "Frequency"
)

plt.title(
    "Target Distribution Across Chronological Split"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "target_split_distribution.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close()


print(
    "EDA graphs saved successfully."
)


# ============================================================
# 7. CHRONOLOGICAL CROSS-VALIDATION
# ============================================================

print_section(
    "4. COMPARING SEVEN MODELS WITH CHRONOLOGICAL CROSS-VALIDATION"
)


models = build_models()

time_splitter = TimeSeriesSplit(
    n_splits=CV_SPLITS
)


cv_metric_rows = []

cv_fold_rows = []

last_fold_models = {}

last_fold_validation = None


for model_name in models:

    print(
        f"\nEvaluating {model_name}..."
    )

    fold_metrics = []

    for fold_number, (
        train_indices,
        validation_indices
    ) in enumerate(
        time_splitter.split(X_development),
        start=1
    ):

        X_fold_train = X_development.iloc[
            train_indices
        ]

        y_fold_train = y_development.iloc[
            train_indices
        ]

        X_fold_validation = X_development.iloc[
            validation_indices
        ]

        y_fold_validation = y_development.iloc[
            validation_indices
        ]


        fold_model = build_models()[model_name]

        fold_model.fit(
            X_fold_train,
            y_fold_train
        )


        fold_predictions = fold_model.predict(
            X_fold_validation
        )


        metrics = calculate_metrics(
            y_fold_validation,
            fold_predictions
        )


        fold_metrics.append(metrics)


        cv_fold_rows.append({

            "Model": model_name,

            "Fold": fold_number,

            **metrics

        })


        last_fold_models[model_name] = fold_model

        if fold_number == CV_SPLITS:

            last_fold_validation = (

                X_fold_validation.copy(),

                y_fold_validation.copy()

            )


        print(
            f"Fold {fold_number}: "
            f"RMSE = {metrics['RMSE']:.4f}"
        )


    cv_metric_rows.append({

        "Model": model_name,

        "MAE": np.mean([
            item["MAE"]
            for item in fold_metrics
        ]),

        "MSE": np.mean([
            item["MSE"]
            for item in fold_metrics
        ]),

        "RMSE": np.mean([
            item["RMSE"]
            for item in fold_metrics
        ]),

        "R2 Score": np.mean([
            item["R2 Score"]
            for item in fold_metrics
        ]),

        "RMSE Std": np.std([
            item["RMSE"]
            for item in fold_metrics
        ]),

        "CV Folds": CV_SPLITS

    })


cv_comparison = (

    pd.DataFrame(cv_metric_rows)

    .sort_values("RMSE")

    .reset_index(drop=True)

)


cv_fold_results = pd.DataFrame(
    cv_fold_rows
)


save_csv(
    cv_comparison,
    "model_comparison.csv"
)


save_csv(
    cv_fold_results,
    "cv_fold_results.csv"
)


best_model_name = str(
    cv_comparison.iloc[0]["Model"]
)


print("\nCross-validation results:")

print(
    cv_comparison.to_string(index=False)
)


print(
    "\nSelected model:",
    best_model_name
)


# ============================================================
# 8. REFIT ALL MODELS ON DEVELOPMENT DATA
# ============================================================

print_section(
    "5. REFITTING MODELS ON DEVELOPMENT DATA"
)


final_models = {}


model_filename_map = {

    "Linear Regression":
        "linear_model.pkl",

    "Polynomial Regression":
        "polynomial_model.pkl",

    "Decision Tree Regression":
        "decision_tree_model.pkl",

    "Random Forest Regression":
        "random_forest_model.pkl",

    "Extra Trees Regression":
        "extra_trees_model.pkl",

    "Gradient Boosting Regression":
        "gradient_boosting_model.pkl",

    "HistGradientBoosting Regression":
        "hist_gradient_boosting_model.pkl"

}


for model_name in models:

    print(
        "Fitting:",
        model_name
    )

    final_model = build_models()[
        model_name
    ]

    final_model.fit(
        X_development,
        y_development
    )

    final_models[model_name] = final_model

    save_pickle(
        final_model,
        model_filename_map[model_name]
    )


best_model = final_models[
    best_model_name
]


save_pickle(
    best_model,
    "best_model.pkl"
)


save_pickle(
    feature_columns,
    "model_features.pkl"
)


# Save metadata.

metadata = {

    "dataset_file": "spg.csv",

    "target_column": TARGET_COLUMN,

    "feature_columns": feature_columns,

    "number_of_features": len(feature_columns),

    "number_of_rows": len(df),

    "development_rows": len(X_development),

    "test_rows": len(X_test),

    "test_fraction": TEST_FRACTION,

    "cross_validation": "Expanding-window TimeSeriesSplit",

    "cross_validation_folds": CV_SPLITS,

    "best_model_name": best_model_name,

    "has_explicit_timestamp": False,

    "forecast_horizon_minutes": None,

    "note": (
        "Weather-feature-based solar power regression. "
        "The CSV has no timestamp column, so no specific "
        "future-time forecast horizon is claimed."
    )

}


save_pickle(
    metadata,
    "model_metadata.pkl"
)


with open(
    MODELS_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# 9. FINAL TEST EVALUATION
# ============================================================

print_section(
    "6. FINAL EVALUATION ON THE UNSEEN LAST 20%"
)


test_rows = []

predictions_by_model = {}


for model_name, final_model in final_models.items():

    test_predictions = final_model.predict(
        X_test
    )

    predictions_by_model[model_name] = (
        test_predictions
    )

    metrics = calculate_metrics(
        y_test,
        test_predictions
    )

    test_rows.append({

        "Model": model_name,

        **metrics

    })

    print(
        f"\n{model_name}"
    )

    print(
        "MAE:",
        round(metrics["MAE"], 4)
    )

    print(
        "RMSE:",
        round(metrics["RMSE"], 4)
    )

    print(
        "R2:",
        round(metrics["R2 Score"], 4)
    )


test_comparison = (

    pd.DataFrame(test_rows)

    .sort_values("RMSE")

    .reset_index(drop=True)

)


save_csv(
    test_comparison,
    "model_test_comparison.csv"
)


selected_test_row = test_comparison[

    test_comparison["Model"] == best_model_name

].copy()


selected_test_row.insert(
    0,
    "Selected Model",
    best_model_name
)


save_csv(
    selected_test_row,
    "model_test_metrics.csv"
)


# ============================================================
# 10. SAVE PREDICTIONS
# ============================================================

best_test_predictions = predictions_by_model[
    best_model_name
]


prediction_results = pd.DataFrame({

    "Original_Row_Number": np.arange(
        split_index + 1,
        len(df) + 1
    ),

    "Actual_Generated_Power_kW":
        y_test.to_numpy(),

    "Predicted_Generated_Power_kW":
        best_test_predictions

})


prediction_results["Prediction_Error_kW"] = (

    prediction_results["Actual_Generated_Power_kW"]

    - prediction_results["Predicted_Generated_Power_kW"]

)


save_csv(
    prediction_results,
    "predictions.csv"
)


# ============================================================
# 11. PERMUTATION FEATURE IMPORTANCE
# ============================================================

print_section(
    "7. CALCULATING FEATURE IMPORTANCE"
)


# Use the final chronological CV fold.
# Do not use the final test partition for feature importance.

X_importance, y_importance = last_fold_validation

importance_model = last_fold_models[
    best_model_name
]


importance_result = permutation_importance(

    importance_model,

    X_importance,

    y_importance,

    scoring="neg_root_mean_squared_error",

    n_repeats=5,

    random_state=RANDOM_STATE,

    n_jobs=-1

)


importance_df = pd.DataFrame({

    "Feature": feature_columns,

    "Importance Mean":
        importance_result.importances_mean,

    "Importance Std":
        importance_result.importances_std

}).sort_values(

    "Importance Mean",

    ascending=False

).reset_index(drop=True)


save_csv(
    importance_df,
    "feature_importance.csv"
)


importance_plot = importance_df.sort_values(
    "Importance Mean"
)


plt.figure(
    figsize=(11, 7)
)


plt.barh(

    importance_plot["Feature"],

    importance_plot["Importance Mean"],

    xerr=importance_plot["Importance Std"],

    capsize=3

)


plt.axvline(
    0,
    color="black",
    linewidth=0.8
)


plt.xlabel(
    "Decrease in validation score when feature is shuffled"
)


plt.title(
    f"Permutation Feature Importance - {best_model_name}"
)


plt.tight_layout()


plt.savefig(
    RESULTS_DIR / "feature_importance.png",
    dpi=250,
    bbox_inches="tight"
)


plt.close()


print("\nFeature importance:")

print(
    importance_df.to_string(index=False)
)


# ============================================================
# 12. ACTUAL VS PREDICTED GRAPH
# ============================================================

print_section(
    "8. GENERATING RESULT GRAPHS"
)


plt.figure(
    figsize=(12, 5)
)


plt.plot(

    prediction_results["Original_Row_Number"],

    prediction_results["Actual_Generated_Power_kW"],

    label="Actual Power",

    linewidth=1.5

)


plt.plot(

    prediction_results["Original_Row_Number"],

    prediction_results["Predicted_Generated_Power_kW"],

    label=f"Predicted Power - {best_model_name}",

    linewidth=1.3

)


plt.xlabel(
    "Original Dataset Row Number"
)


plt.ylabel(
    "Generated Power (kW)"
)


plt.title(
    "Actual vs Predicted Solar Power - Final Test Set"
)


plt.legend()


plt.tight_layout()


plt.savefig(
    RESULTS_DIR / "prediction_comparison.png",
    dpi=250,
    bbox_inches="tight"
)


plt.close()


# ============================================================
# 13. PARITY AND RESIDUAL GRAPHS
# ============================================================

actual_test = y_test.to_numpy()

residuals = (
    actual_test - best_test_predictions
)


fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)


low = float(
    min(
        actual_test.min(),
        best_test_predictions.min()
    )
)


high = float(
    max(
        actual_test.max(),
        best_test_predictions.max()
    )
)


axes[0].scatter(

    actual_test,

    best_test_predictions,

    alpha=0.55,

    s=18

)


axes[0].plot(

    [low, high],

    [low, high],

    "k--",

    linewidth=1.2,

    label="Ideal prediction"

)


axes[0].set_xlabel(
    "Actual Generated Power (kW)"
)


axes[0].set_ylabel(
    "Predicted Generated Power (kW)"
)


axes[0].set_title(
    "Actual vs Predicted - Parity Plot"
)


axes[0].legend()


axes[1].hist(

    residuals,

    bins=30,

    edgecolor="black",

    alpha=0.75

)


axes[1].axvline(

    0,

    color="black",

    linestyle="--",

    linewidth=1

)


axes[1].set_xlabel(
    "Prediction Error (kW)"
)


axes[1].set_ylabel(
    "Frequency"
)


axes[1].set_title(
    "Prediction Residual Distribution"
)


plt.tight_layout()


plt.savefig(
    RESULTS_DIR / "parity_and_residuals.png",
    dpi=250,
    bbox_inches="tight"
)


plt.close()


# ============================================================
# 14. MODEL COMPARISON GRAPH
# ============================================================

metrics_to_plot = [

    "MAE",

    "RMSE",

    "R2 Score"

]


fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 5)
)


for axis, metric in zip(
    axes,
    metrics_to_plot
):

    axis.bar(

        test_comparison["Model"],

        test_comparison[metric]

    )

    axis.set_title(
        f"{metric} - Final Test Set"
    )

    axis.tick_params(
        axis="x",
        rotation=35
    )

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.35
    )


plt.tight_layout()


plt.savefig(
    RESULTS_DIR / "metrics_comparison.png",
    dpi=250,
    bbox_inches="tight"
)


plt.close()


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print_section(
    "9. MODEL IMPROVEMENT EXPERIMENT COMPLETED"
)


print(
    "Dataset rows:",
    len(df)
)


print(
    "Input features:",
    len(feature_columns)
)


print(
    "Development rows:",
    len(X_development)
)


print(
    "Final test rows:",
    len(X_test)
)


print(
    "Cross-validation folds:",
    CV_SPLITS
)


print(
    "Selected model:",
    best_model_name
)


print("\nCross-validation results:")

print(
    cv_comparison.to_string(index=False)
)


print("\nFinal test comparison:")

print(
    test_comparison.to_string(index=False)
)


print("\nSelected model test metrics:")

print(
    selected_test_row.to_string(index=False)
)


print("\nALL MODELS TRAINED AND RESULTS SAVED SUCCESSFULLY!")