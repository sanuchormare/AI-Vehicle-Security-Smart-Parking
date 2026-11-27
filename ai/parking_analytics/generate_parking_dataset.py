import os
import mysql.connector
import pandas as pd
from dotenv import load_dotenv
from datetime import timedelta

load_dotenv("../final_pipeline/.env")

OUTPUT_FILE = "parking_history_dataset.csv"
INTERVAL_MINUTES = 30


def get_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )


def get_total_slots(cursor):
    cursor.execute("""
        SELECT COUNT(*) AS total_slots
        FROM parking_slots
    """)

    return cursor.fetchone()["total_slots"]


def get_parking_records(cursor):
    cursor.execute("""
        SELECT
            parking_record_id,
            plate_number,
            vehicle_type,
            category,
            slot_id,
            entry_time,
            exit_time,
            parking_status
        FROM parking_records
        ORDER BY entry_time
    """)

    return cursor.fetchall()


def generate_dataset(records, total_slots):
    if not records:
        print("No parking records found.")
        return pd.DataFrame()

    start_time = min(
        record["entry_time"]
        for record in records
    )

    completed_exit_times = [
        record["exit_time"]
        for record in records
        if record["exit_time"] is not None
    ]

    if completed_exit_times:
        end_time = max(
            max(completed_exit_times),
            max(record["entry_time"] for record in records)
        )
    else:
        end_time = max(
            record["entry_time"]
            for record in records
        )

    active_records_exist = any(
        record["exit_time"] is None
        for record in records
    )

    if active_records_exist:
        from datetime import datetime

        current_time = datetime.now()

        if current_time > end_time:
            end_time = current_time

    start_time = start_time.replace(
        minute=(start_time.minute // INTERVAL_MINUTES)
        * INTERVAL_MINUTES,
        second=0,
        microsecond=0
    )

    end_time = end_time.replace(
        second=0,
        microsecond=0
    ) + timedelta(minutes=INTERVAL_MINUTES)

    dataset = []

    current_time = start_time

    while current_time <= end_time:
        interval_end = current_time + timedelta(
            minutes=INTERVAL_MINUTES
        )

        entries = 0
        exits = 0
        occupied_slots = 0
        resident_entries = 0
        guest_entries = 0

        for record in records:

            entry_time = record["entry_time"]
            exit_time = record["exit_time"]

            if current_time <= entry_time < interval_end:
                entries += 1

                if record["category"] == "RESIDENT":
                    resident_entries += 1

                elif record["category"] == "GUEST":
                    guest_entries += 1

            if (
                exit_time is not None
                and current_time <= exit_time < interval_end
            ):
                exits += 1

            if (
                entry_time <= current_time
                and (
                    exit_time is None
                    or exit_time > current_time
                )
            ):
                occupied_slots += 1

        available_slots = max(
            total_slots - occupied_slots,
            0
        )

        if total_slots > 0:
            occupancy_percentage = round(
                (occupied_slots / total_slots) * 100,
                2
            )
        else:
            occupancy_percentage = 0

        dataset.append({
            "timestamp": current_time,
            "date": current_time.date(),
            "hour": current_time.hour,
            "minute": current_time.minute,
            "day_of_week": current_time.strftime("%A"),
            "day_of_week_number": current_time.weekday(),
            "is_weekend": 1
            if current_time.weekday() >= 5
            else 0,
            "total_entries": entries,
            "resident_entries": resident_entries,
            "guest_entries": guest_entries,
            "total_exits": exits,
            "occupied_slots": occupied_slots,
            "available_slots": available_slots,
            "occupancy_percentage": occupancy_percentage
        })

        current_time = interval_end

    return pd.DataFrame(dataset)


def main():
    connection = None
    cursor = None

    try:
        print("\n====================================")
        print("PARKING HISTORY DATASET GENERATOR")
        print("====================================")

        connection = get_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        total_slots = get_total_slots(cursor)

        records = get_parking_records(cursor)

        print(f"\nTotal Parking Slots  : {total_slots}")
        print(f"Parking Records      : {len(records)}")
        print(f"Time Interval        : {INTERVAL_MINUTES} minutes")

        dataframe = generate_dataset(
            records,
            total_slots
        )

        if dataframe.empty:
            print("\nDataset was not generated.")
            return

        dataframe.to_csv(
            OUTPUT_FILE,
            index=False
        )

        print("\n====================================")
        print("DATASET GENERATED SUCCESSFULLY")
        print("====================================")

        print(f"Dataset Rows         : {len(dataframe)}")
        print(f"Dataset Columns      : {len(dataframe.columns)}")
        print(f"Output File          : {OUTPUT_FILE}")

        print("\nDATASET PREVIEW")
        print("------------------------------------")

        print(
            dataframe.head(10).to_string(
                index=False
            )
        )

        print("\n====================================")

    except mysql.connector.Error as error:
        print(f"\nDatabase Error: {error}")
        raise

    finally:
        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


if __name__ == "__main__":
    main()