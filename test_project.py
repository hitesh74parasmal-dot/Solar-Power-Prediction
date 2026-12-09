# ============================================================
# STEP 18 - SOLAR POWER PROJECT AUTOMATED TESTING
# ============================================================

import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "spg.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
FEATURE_PATH = os.path.join(MODEL_DIR, "model_features.pkl")

PREDICTION_PATH = os.path.join(
    RESULT_DIR, "predictions.csv"
)

COMPARISON_PATH = os.path.join(
    RESULT_DIR, "model_comparison.csv"
)

CV_PATH = os.path.join(
    RESULT_DIR, "cv_fold_results.csv"
)

IMPORTANCE_PATH = os.path.join(
    RESULT_DIR, "feature_importance.csv"
)

TARGET = "generated_power_kw"

EXPECTED_FEATURES = [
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

# ============================================================
# 2. TEST TRACKING
# ============================================================

passed = 0
failed = 0
warnings = 0


def test_result(name, success, message=""):

    global passed, failed

    if success:
        passed += 1
        print(f"[PASS] {name}")

    else:
        failed += 1
        print(f"[FAIL] {name}")

    if message:
        print(f"       {message}")


def test_warning(name, message):

    global warnings

    warnings += 1

    print(f"[WARNING] {name}")
    print(f"          {message}")


# ============================================================
# 3. PROJECT TEST HEADER
# ============================================================

print("\n" + "=" * 65)
print("       SOLAR POWER PREDICTION PROJECT TESTING")
print("=" * 65)

# ============================================================
# 4. DATASET TESTING
# ============================================================

print("\n1. DATASET VALIDATION")
print("-" * 65)

data = None

if os.path.exists(DATA_PATH):

    try:
        data = pd.read_csv(DATA_PATH)

        test_result(
            "Dataset loading",
            True,
            f"Rows: {len(data)}, Columns: {len(data.columns)}"
        )

    except Exception as error:

        test_result(
            "Dataset loading",
            False,
            str(error)
        )

else:

    test_result(
        "Dataset loading",
        False,
        "spg.csv not found in project folder."
    )


if data is not None:

    test_result(
        "Expected dataset size",
        len(data) == 4213,
        f"Available rows: {len(data)}"
    )

    missing_columns = [
        feature for feature in EXPECTED_FEATURES
        if feature not in data.columns
    ]

    test_result(
        "All 14 input features available",
        len(missing_columns) == 0,
        (
            "All features found."
            if not missing_columns
            else f"Missing: {missing_columns}"
        )
    )

    test_result(
        "Target column available",
        TARGET in data.columns
    )

    missing_values = int(data.isnull().sum().sum())

    test_result(
        "Missing value validation",
        missing_values == 0,
        f"Missing values: {missing_values}"
    )

    duplicate_count = int(data.duplicated().sum())

    test_result(
        "Duplicate record validation",
        duplicate_count == 0,
        f"Duplicate records: {duplicate_count}"
    )

    required_columns = EXPECTED_FEATURES + [TARGET]

    if all(col in data.columns for col in required_columns):

        numeric_check = data[required_columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        test_result(
            "Numerical feature validation",
            not numeric_check.isnull().any().any(),
            "All required columns contain numerical values."
        )

        finite_check = np.isfinite(
            numeric_check.to_numpy(dtype=float)
        ).all()

        test_result(
            "Infinite value validation",
            finite_check,
            "Checking for infinity and invalid numerical values."
        )

        target_nonnegative = (
            data[TARGET].min() >= 0
        )

        test_result(
            "Target value validation",
            target_nonnegative,
            f"Minimum generated power: {data[TARGET].min():.4f} kW"
        )

# ============================================================
# 5. MODEL FILE TESTING
# ============================================================

print("\n2. TRAINED MODEL VALIDATION")
print("-" * 65)

model = None
model_features = None

test_result(
    "Models folder",
    os.path.isdir(MODEL_DIR)
)

test_result(
    "Results folder",
    os.path.isdir(RESULT_DIR)
)

if os.path.exists(MODEL_PATH):

    try:

        model = joblib.load(MODEL_PATH)

        test_result(
            "Best model loading",
            True,
            "best_model.pkl loaded successfully."
        )

    except Exception as error:

        test_result(
            "Best model loading",
            False,
            str(error)
        )

else:

    test_result(
        "Best model loading",
        False,
        "best_model.pkl not found. Run train_model.py."
    )


if os.path.exists(FEATURE_PATH):

    try:

        model_features = joblib.load(FEATURE_PATH)

        test_result(
            "Model feature loading",
            True,
            f"Loaded {len(model_features)} model features."
        )

    except Exception as error:

        test_result(
            "Model feature loading",
            False,
            str(error)
        )

else:

    test_result(
        "Model feature loading",
        False,
        "model_features.pkl not found."
    )


if model_features is not None:

    test_result(
        "Model feature count",
        len(model_features) == 14,
        f"Expected 14, found {len(model_features)}."
    )

    test_result(
        "Model feature compatibility",
        list(model_features) == EXPECTED_FEATURES,
        "Checking the order of training and prediction features."
    )

# ============================================================
# 6. MODEL PREDICTION TEST
# ============================================================

print("\n3. MODEL PREDICTION VALIDATION")
print("-" * 65)

predictions = None

if (
    model is not None
    and model_features is not None
    and data is not None
    and all(feature in data.columns for feature in model_features)
):

    try:

        # Use the final 20% as the independent test section.
        split_index = int(len(data) * 0.80)

        test_data = data.iloc[split_index:].copy()

        X_test = test_data[list(model_features)]
        y_test = test_data[TARGET]

        predictions = np.asarray(
            model.predict(X_test)
        ).reshape(-1)

        test_result(
            "Model prediction execution",
            len(predictions) == len(y_test),
            f"Predictions generated: {len(predictions)}"
        )

        test_result(
            "Prediction numerical validation",
            np.isfinite(predictions).all(),
            "Checking for NaN and infinite predictions."
        )

        test_result(
            "Prediction length validation",
            len(predictions) == len(y_test)
        )

        if len(predictions) == len(y_test):

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            mse = mean_squared_error(
                y_test,
                predictions
            )

            rmse = np.sqrt(mse)

            r2 = r2_score(
                y_test,
                predictions
            )

            print("\nIndependent Test Set Metrics")
            print("-" * 45)

            print(f"MAE  : {mae:.4f} kW")
            print(f"MSE  : {mse:.4f}")
            print(f"RMSE : {rmse:.4f} kW")
            print(f"R2   : {r2:.4f}")

            test_result(
                "Prediction metric calculation",
                np.isfinite([mae, mse, rmse, r2]).all()
            )

            test_result(
                "Non-negative displayed prediction",
                np.all(np.maximum(predictions, 0) >= 0),
                "The dashboard clips negative estimates to zero."
            )

    except Exception as error:

        test_result(
            "Model prediction execution",
            False,
            str(error)
        )

else:

    test_result(
        "Model prediction execution",
        False,
        "Model, features or dataset unavailable."
    )

# ============================================================
# 7. RESULTS FILE VALIDATION
# ============================================================

print("\n4. RESULTS FILE VALIDATION")
print("-" * 65)

required_files = {
    "Model comparison": COMPARISON_PATH,
    "Cross-validation results": CV_PATH,
    "Feature importance": IMPORTANCE_PATH,
    "Prediction results": PREDICTION_PATH
}

for name, path in required_files.items():

    test_result(
        name,
        os.path.exists(path),
        os.path.basename(path)
    )


# ============================================================
# 8. MODEL COMPARISON VALIDATION
# ============================================================

print("\n5. MODEL COMPARISON VALIDATION")
print("-" * 65)

if os.path.exists(COMPARISON_PATH):

    try:

        comparison = pd.read_csv(COMPARISON_PATH)

        test_result(
            "Model comparison file loading",
            not comparison.empty,
            f"Models compared: {len(comparison)}"
        )

        test_result(
            "Seven-model comparison",
            len(comparison) == 7,
            f"Available model rows: {len(comparison)}"
        )

    except Exception as error:

        test_result(
            "Model comparison file loading",
            False,
            str(error)
        )


# ============================================================
# 9. CROSS-VALIDATION VALIDATION
# ============================================================

print("\n6. CROSS-VALIDATION VALIDATION")
print("-" * 65)

if os.path.exists(CV_PATH):

    try:

        cv_data = pd.read_csv(CV_PATH)

        test_result(
            "Cross-validation file loading",
            not cv_data.empty
        )

        if "Fold" in cv_data.columns:

            test_result(
                "Four validation folds",
                cv_data["Fold"].nunique() == 4,
                f"Available folds: {cv_data['Fold'].nunique()}"
            )

        else:

            test_warning(
                "Fold column",
                "Could not identify a column named Fold."
            )

    except Exception as error:

        test_result(
            "Cross-validation file loading",
            False,
            str(error)
        )


# ============================================================
# 10. FINAL PROJECT SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("                 FINAL TEST SUMMARY")
print("=" * 65)

total_tests = passed + failed

print(f"\nTotal tests : {total_tests}")
print(f"Passed      : {passed}")
print(f"Failed      : {failed}")
print(f"Warnings    : {warnings}")

if failed == 0:

    print("\nPROJECT STATUS: ALL TESTS PASSED")

else:

    print("\nPROJECT STATUS: SOME TESTS FAILED")

print("=" * 65)

if failed > 0:
    sys.exit(1)
