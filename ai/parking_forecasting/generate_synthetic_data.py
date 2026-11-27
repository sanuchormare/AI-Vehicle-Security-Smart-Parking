import pandas as pd
import numpy as np
from datetime import datetime, timedelta

OUTPUT_FILE = "synthetic_parking_dataset.csv"

TOTAL_SLOTS = 50
NUMBER_OF_DAYS = 90
INTERVAL_MINUTES = 30

np.random.seed(42)


def calculate_base_demand(hour, is_weekend):
    if 0 <= hour < 6:
        demand = 0.15

    elif 6 <= hour < 9:
        demand = 0.45

    elif 9 <= hour < 12:
        demand = 0.60

    elif 12 <= hour < 16:
        demand = 0.50

    elif 16 <= hour < 20:
        demand = 0.80

    elif 20 <= hour < 23:
        demand = 0.65

    else:
        demand = 0.30

    if is_weekend:
        demand += 0.08

    return min(demand, 0.95)


def generate_dataset():
    start_time = datetime(2026, 1, 1, 0, 0)

    rows = []

    total_intervals = int(
        NUMBER_OF_DAYS
        * 24
        * 60
        / INTERVAL_MINUTES
    )

    previous_occupied = 10

    for index in range(total_intervals):
        timestamp = start_time + timedelta(
            minutes=index * INTERVAL_MINUTES
        )

        hour = timestamp.hour
        day_of_week_number = timestamp.weekday()

        is_weekend = (
            1
            if day_of_week_number >= 5
            else 0
        )

        base_demand = calculate_base_demand(
            hour,
            is_weekend
        )

        target_occupied = int(
            TOTAL_SLOTS * base_demand
        )

        noise = np.random.normal(
            loc=0,
            scale=3
        )

        occupied_slots = int(
            round(
                0.65 * previous_occupied
                + 0.35 * target_occupied
                + noise
            )
        )

        occupied_slots = max(
            0,
            min(
                TOTAL_SLOTS,
                occupied_slots
            )
        )

        occupancy_change = (
            occupied_slots
            - previous_occupied
        )

        if occupancy_change >= 0:
            total_entries = (
                occupancy_change
                + np.random.randint(0, 4)
            )

            total_exits = np.random.randint(
                0,
                3
            )

        else:
            total_entries = np.random.randint(
                0,
                3
            )

            total_exits = (
                abs(occupancy_change)
                + np.random.randint(0, 4)
            )

        available_slots = (
            TOTAL_SLOTS
            - occupied_slots
        )

        occupancy_percentage = round(
            (
                occupied_slots
                / TOTAL_SLOTS
            ) * 100,
            2
        )

        rows.append({
            "timestamp": timestamp,
            "date": timestamp.date(),
            "hour": hour,
            "minute": timestamp.minute,
            "day_of_week": timestamp.strftime(
                "%A"
            ),
            "day_of_week_number":
                day_of_week_number,
            "is_weekend": is_weekend,
            "total_entries": total_entries,
            "total_exits": total_exits,
            "occupied_slots": occupied_slots,
            "available_slots": available_slots,
            "occupancy_percentage":
                occupancy_percentage
        })

        previous_occupied = occupied_slots

    dataframe = pd.DataFrame(rows)

    dataframe[
        "lag_1_occupancy"
    ] = dataframe[
        "occupied_slots"
    ].shift(1)

    dataframe[
        "lag_2_occupancy"
    ] = dataframe[
        "occupied_slots"
    ].shift(2)

    dataframe[
        "lag_3_occupancy"
    ] = dataframe[
        "occupied_slots"
    ].shift(3)

    dataframe[
        "lag_1_entries"
    ] = dataframe[
        "total_entries"
    ].shift(1)

    dataframe[
        "lag_1_exits"
    ] = dataframe[
        "total_exits"
    ].shift(1)

    dataframe[
        "rolling_mean_3"
    ] = (
        dataframe[
            "occupied_slots"
        ]
        .shift(1)
        .rolling(window=3)
        .mean()
    )

    dataframe[
        "rolling_mean_6"
    ] = (
        dataframe[
            "occupied_slots"
        ]
        .shift(1)
        .rolling(window=6)
        .mean()
    )

    dataframe = (
        dataframe
        .dropna()
        .reset_index(drop=True)
    )

    return dataframe


def main():
    print("\n========================================")
    print("SYNTHETIC PARKING DATASET GENERATOR")
    print("========================================")

    dataframe = generate_dataset()

    dataframe.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nDataset Type       : SYNTHETIC"
    )

    print(
        f"Number of Days     : {NUMBER_OF_DAYS}"
    )

    print(
        f"Total Parking Slots: {TOTAL_SLOTS}"
    )

    print(
        f"Interval           : "
        f"{INTERVAL_MINUTES} minutes"
    )

    print(
        f"Dataset Rows       : "
        f"{len(dataframe)}"
    )

    print(
        f"Dataset Columns    : "
        f"{len(dataframe.columns)}"
    )

    print(
        f"Output File        : "
        f"{OUTPUT_FILE}"
    )

    print("\nDATASET PREVIEW")
    print("----------------------------------------")

    print(
        dataframe
        .head(10)
        .to_string(index=False)
    )

    print("\nIMPORTANT")
    print("----------------------------------------")

    print(
        "This dataset is synthetic and is intended "
        "for ML development/testing only."
    )

    print(
        "Lag and rolling features use only "
        "previous time intervals."
    )

    print("========================================")


if __name__ == "__main__":
    main()