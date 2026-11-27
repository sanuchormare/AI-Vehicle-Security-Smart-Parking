import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATASET_PATH = "synthetic_parking_dataset.csv"

FEATURES = [
    "hour",
    "minute",
    "day_of_week_number",
    "is_weekend",
    "lag_1_occupancy",
    "lag_2_occupancy",
    "lag_3_occupancy",
    "rolling_mean_3",
    "rolling_mean_6",
    "lag_1_entries",
    "lag_1_exits"
]

TARGET = "occupied_slots"

TRAIN_RATIO = 0.80
TOTAL_SLOTS = 50


def load_dataset():
    dataframe = pd.read_csv(DATASET_PATH)

    dataframe["timestamp"] = pd.to_datetime(
        dataframe["timestamp"]
    )

    dataframe = dataframe.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    required_columns = FEATURES + [TARGET, "timestamp"]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataset: {missing_columns}"
        )

    dataframe = dataframe.dropna(
        subset=FEATURES + [TARGET]
    ).reset_index(drop=True)

    return dataframe


def chronological_split(dataframe):
    split_index = int(
        len(dataframe) * TRAIN_RATIO
    )

    train_data = dataframe.iloc[
        :split_index
    ].copy()

    test_data = dataframe.iloc[
        split_index:
    ].copy()

    X_train = train_data[FEATURES]
    y_train = train_data[TARGET]

    X_test = test_data[FEATURES]
    y_test = test_data[TARGET]

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        train_data,
        test_data
    )


def evaluate_model(
    model_name,
    model,
    X_train,
    X_test,
    y_train,
    y_test
):
    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    predictions = np.clip(
        predictions,
        0,
        TOTAL_SLOTS
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "model_object": model,
        "predictions": predictions
    }


def main():
    print("\n==========================================")
    print("ML PARKING DEMAND FORECASTING")
    print("==========================================")

    dataframe = load_dataset()

    print(f"\nDataset Rows : {len(dataframe)}")
    print(f"Features     : {len(FEATURES)}")
    print(f"Target       : {TARGET}")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_data,
        test_data
    ) = chronological_split(dataframe)

    print("\nCHRONOLOGICAL DATA SPLIT")
    print("------------------------------------------")
    print(f"Training Samples : {len(X_train)}")
    print(f"Testing Samples  : {len(X_test)}")

    print(
        f"Training Period  : "
        f"{train_data['timestamp'].min()} "
        f"to {train_data['timestamp'].max()}"
    )

    print(
        f"Testing Period   : "
        f"{test_data['timestamp'].min()} "
        f"to {test_data['timestamp'].max()}"
    )

    models = {
        "Linear Regression":
            LinearRegression(),

        "Random Forest":
            RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                random_state=42,
                n_jobs=-1
            ),

        "Gradient Boosting":
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=42
            )
    }

    results = []

    print("\nTRAINING MODELS")
    print("------------------------------------------")

    for model_name, model in models.items():

        print(
            f"Training {model_name}..."
        )

        result = evaluate_model(
            model_name,
            model,
            X_train,
            X_test,
            y_train,
            y_test
        )

        results.append(result)

    print("\n==========================================")
    print("MODEL PERFORMANCE")
    print("==========================================")

    results_dataframe = pd.DataFrame([
        {
            "Model": result["Model"],
            "MAE": round(
                result["MAE"],
                4
            ),
            "RMSE": round(
                result["RMSE"],
                4
            ),
            "R2": round(
                result["R2"],
                4
            )
        }
        for result in results
    ])

    results_dataframe = (
        results_dataframe
        .sort_values(
            by="RMSE",
            ascending=True
        )
        .reset_index(drop=True)
    )

    print(
        results_dataframe.to_string(
            index=False
        )
    )

    best_model_name = (
        results_dataframe.iloc[0]["Model"]
    )

    print("\n==========================================")
    print("BEST MODEL")
    print("==========================================")

    print(
        f"Selected Model : "
        f"{best_model_name}"
    )

    print(
        "Selection Rule : "
        "Lowest test RMSE"
    )

    best_result = next(
        result
        for result in results
        if result["Model"]
        == best_model_name
    )

    comparison = pd.DataFrame({
        "timestamp":
            test_data["timestamp"].values,

        "actual_occupied_slots":
            y_test.values,

        "predicted_occupied_slots":
            best_result["predictions"]
    })

    comparison[
        "predicted_occupied_slots"
    ] = comparison[
        "predicted_occupied_slots"
    ].round(2)

    comparison[
        "prediction_error"
    ] = (
        comparison["actual_occupied_slots"]
        - comparison["predicted_occupied_slots"]
    ).abs().round(2)

    comparison.to_csv(
        "parking_predictions.csv",
        index=False
    )

    results_dataframe.to_csv(
        "model_performance.csv",
        index=False
    )

    print("\nPREDICTION PREVIEW")
    print("------------------------------------------")

    print(
        comparison.head(15).to_string(
            index=False
        )
    )

    print("\nFiles Generated:")
    print("1. model_performance.csv")
    print("2. parking_predictions.csv")

    print("\n==========================================")
    print(
        "NOTE: Results are based on "
        "SYNTHETIC parking data."
    )
    print("==========================================")


if __name__ == "__main__":
    main()