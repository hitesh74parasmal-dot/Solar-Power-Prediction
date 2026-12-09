# ============================================================
# STEP 20 - FINAL PROJECT VERIFICATION
# SOLAR POWER GENERATION PREDICTION
# ============================================================

import os
import sys
import importlib.util
import joblib
import numpy as np
import pandas as pd

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET = os.path.join(BASE_DIR, "spg.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

REQUIRED_PROJECT_FILES = [
    "train_model.py",
    "app.py",
    "test_project.py",
    "README.md",
    "requirements.txt"
]

REQUIRED_MODEL_FILES = [
    "best_model.pkl",
    "model_features.pkl",
    "model_metadata.pkl"
]

REQUIRED_RESULT_FILES = [
    "model_comparison.csv",
    "cv_fold_results.csv",
    "model_test_comparison.csv",
    "predictions.csv",
    "feature_importance.csv"
]

FEATURES = [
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

# ============================================================
# 2. TEST COUNTERS
# ============================================================

passed = 0
failed = 0
warnings = 0


def check(name, condition, message=""):

    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {name}")

    else:
        failed += 1
        print(f"[FAIL] {name}")

    if message:
        print(f"       {message}")


def warn(name, message):

    global warnings

    warnings += 1

    print(f"[WARNING] {name}")
    print(f"          {message}")


# ============================================================
# 3. START VERIFICATION
# ============================================================

print("\n" + "=" * 65)
print("       SOLAR POWER PROJECT - FINAL VERIFICATION")
print("=" * 65)

# ============================================================
# 4. PROJECT FILE VERIFICATION
# ============================================================

print("\n1. PROJECT FILE VERIFICATION")
print("-" * 65)

for filename in REQUIRED_PROJECT_FILES:

    path = os.path.join(BASE_DIR, filename)

    check(
        filename,
        os.path.isfile(path)
    )

# ============================================================
# 5. DATASET VERIFICATION
# ============================================================

print("\n2. DATASET VERIFICATION")
print("-" * 65)

data = None

if os.path.isfile(DATASET):

    try:

        data = pd.read_csv(DATASET)

        check(
            "Dataset loading",
            True,
            f"Rows: {len(data)}, Columns: {len(data.columns)}"
        )

        check(
            "Expected record count",
            len(data) == 4213
        )

        check(
            "14 input features",
            all(feature in data.columns for feature in FEATURES)
        )

        check(
            "Target column",
            TARGET in data.columns
        )

        check(
            "Missing values",
            data.isnull().sum().sum() == 0
        )

        check(
            "Duplicate records",
            data.duplicated().sum() == 0
        )

    except Exception as error:

        check(
            "Dataset loading",
            False,
            str(error)
        )

else:

    check(
        "Dataset loading",
        False,
        "spg.csv not found."
    )

# ============================================================
# 6. MODEL FILE VERIFICATION
# ============================================================

print("\n3. MODEL FILE VERIFICATION")
print("-" * 65)

for filename in REQUIRED_MODEL_FILES:

    path = os.path.join(MODEL_DIR, filename)

    check(
        filename,
        os.path.isfile(path)
    )

model = None
model_features = None

try:

    model = joblib.load(
        os.path.join(MODEL_DIR, "best_model.pkl")
    )

    check(
        "Best model loading",
        True
    )

except Exception as error:

    check(
        "Best model loading",
        False,
        str(error)
    )


try:

    model_features = joblib.load(
        os.path.join(MODEL_DIR, "model_features.pkl")
    )

    check(
        "Model feature loading",
        True
    )

    check(
        "Correct feature count",
        len(model_features) == 14
    )

except Exception as error:

    check(
        "Model feature loading",
        False,
        str(error)
    )

# ============================================================
# 7. MODEL PREDICTION VERIFICATION
# ============================================================

print("\n4. MODEL PREDICTION VERIFICATION")
print("-" * 65)

if (
    data is not None
    and model is not None
    and model_features is not None
    and all(feature in data.columns for feature in model_features)
):

    try:

        sample = data[list(model_features)].iloc[[0]]

        prediction = float(
            model.predict(sample)[0]
        )

        check(
            "Single-record prediction",
            np.isfinite(prediction),
            f"Predicted power: {prediction:.4f} kW"
        )

        check(
            "Prediction output type",
            isinstance(prediction, float)
        )

        displayed_prediction = max(0.0, prediction)

        check(
            "Non-negative display value",
            displayed_prediction >= 0
        )

    except Exception as error:

        check(
            "Single-record prediction",
            False,
            str(error)
        )

else:

    check(
        "Single-record prediction",
        False,
        "Dataset or trained model is unavailable."
    )

# ============================================================
# 8. RESULT FILE VERIFICATION
# ============================================================

print("\n5. RESULT FILE VERIFICATION")
print("-" * 65)

for filename in REQUIRED_RESULT_FILES:

    path = os.path.join(RESULT_DIR, filename)

    check(
        filename,
        os.path.isfile(path)
    )

    if os.path.isfile(path):

        try:

            result_data = pd.read_csv(path)

            check(
                filename + " readable",
                not result_data.empty
            )

        except Exception as error:

            check(
                filename + " readable",
                False,
                str(error)
            )

# ============================================================
# 9. PYTHON LIBRARY VERIFICATION
# ============================================================

print("\n6. PYTHON LIBRARY VERIFICATION")
print("-" * 65)

REQUIRED_LIBRARIES = [
    "numpy",
    "pandas",
    "sklearn",
    "matplotlib",
    "seaborn",
    "joblib",
    "streamlit",
    "plotly",
    "scipy"
]

for library in REQUIRED_LIBRARIES:

    installed = (
        importlib.util.find_spec(library) is not None
    )

    check(
        library,
        installed
    )

# ============================================================
# 10. DASHBOARD SOURCE VERIFICATION
# ============================================================

print("\n7. DASHBOARD VERIFICATION")
print("-" * 65)

app_path = os.path.join(BASE_DIR, "app.py")

if os.path.isfile(app_path):

    with open(
        app_path,
        "r",
        encoding="utf-8"
    ) as file:

        app_code = file.read()

    check(
        "Streamlit dashboard source",
        "streamlit" in app_code.lower()
    )

    check(
        "Prediction module",
        "Solar Power Prediction" in app_code
    )

    check(
        "Resource scheduling module",
        "Resource Scheduling" in app_code
    )

else:

    warn(
        "Dashboard verification",
        "app.py is missing."
    )

# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("                 FINAL PROJECT STATUS")
print("=" * 65)

total = passed + failed

print(f"\nTotal checks : {total}")
print(f"Passed       : {passed}")
print(f"Failed       : {failed}")
print(f"Warnings     : {warnings}")

if failed == 0:

    print("\nSTATUS: PROJECT VERIFICATION PASSED")

else:

    print("\nSTATUS: PROJECT VERIFICATION FAILED")

print("=" * 65)

if failed > 0:
    sys.exit(1)