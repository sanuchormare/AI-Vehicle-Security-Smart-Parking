import os
import mysql.connector
from dotenv import load_dotenv

load_dotenv("../final_pipeline/.env")


def get_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )


def get_parking_analytics():
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        analytics = {}

        cursor.execute("""
            SELECT COUNT(*) AS total_slots
            FROM parking_slots
        """)
        analytics["total_slots"] = cursor.fetchone()["total_slots"]

        cursor.execute("""
            SELECT COUNT(*) AS occupied_slots
            FROM parking_slots
            WHERE status = 'OCCUPIED'
        """)
        analytics["occupied_slots"] = cursor.fetchone()["occupied_slots"]

        cursor.execute("""
            SELECT COUNT(*) AS available_slots
            FROM parking_slots
            WHERE status = 'AVAILABLE'
        """)
        analytics["available_slots"] = cursor.fetchone()["available_slots"]

        if analytics["total_slots"] > 0:
            analytics["occupancy_percentage"] = round(
                (analytics["occupied_slots"] / analytics["total_slots"]) * 100,
                2
            )
        else:
            analytics["occupancy_percentage"] = 0

        cursor.execute("""
            SELECT COUNT(*) AS total_visits
            FROM parking_records
        """)
        analytics["total_visits"] = cursor.fetchone()["total_visits"]

        cursor.execute("""
            SELECT COUNT(*) AS active_vehicles
            FROM parking_records
            WHERE parking_status = 'ACTIVE'
        """)
        analytics["active_vehicles"] = cursor.fetchone()["active_vehicles"]

        cursor.execute("""
            SELECT COUNT(*) AS completed_visits
            FROM parking_records
            WHERE parking_status = 'COMPLETED'
        """)
        analytics["completed_visits"] = cursor.fetchone()["completed_visits"]

        cursor.execute("""
            SELECT COUNT(*) AS resident_visits
            FROM parking_records
            WHERE category = 'RESIDENT'
        """)
        analytics["resident_visits"] = cursor.fetchone()["resident_visits"]

        cursor.execute("""
            SELECT COUNT(*) AS guest_visits
            FROM parking_records
            WHERE category = 'GUEST'
        """)
        analytics["guest_visits"] = cursor.fetchone()["guest_visits"]

        cursor.execute("""
            SELECT AVG(
                TIMESTAMPDIFF(
                    SECOND,
                    entry_time,
                    exit_time
                )
            ) AS avg_duration_seconds
            FROM parking_records
            WHERE parking_status = 'COMPLETED'
              AND exit_time IS NOT NULL
        """)

        result = cursor.fetchone()

        avg_seconds = result["avg_duration_seconds"]

        if avg_seconds is None:
            analytics["avg_duration_seconds"] = 0
            analytics["avg_duration_minutes"] = 0
        else:
            analytics["avg_duration_seconds"] = round(float(avg_seconds), 2)
            analytics["avg_duration_minutes"] = round(
                float(avg_seconds) / 60,
                2
            )

        return analytics

    except mysql.connector.Error as error:
        print(f"Database Error: {error}")
        raise

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


def display_analytics(analytics):
    print("\n====================================")
    print("SMART PARKING ANALYTICS")
    print("====================================")

    print("\nPARKING SLOT STATUS")
    print("------------------------------------")
    print(f"Total Slots          : {analytics['total_slots']}")
    print(f"Occupied Slots       : {analytics['occupied_slots']}")
    print(f"Available Slots      : {analytics['available_slots']}")
    print(f"Occupancy Percentage : {analytics['occupancy_percentage']:.2f}%")

    print("\nPARKING VISIT HISTORY")
    print("------------------------------------")
    print(f"Total Visits         : {analytics['total_visits']}")
    print(f"Active Vehicles      : {analytics['active_vehicles']}")
    print(f"Completed Visits     : {analytics['completed_visits']}")
    print(f"Resident Visits      : {analytics['resident_visits']}")
    print(f"Guest Visits         : {analytics['guest_visits']}")

    print("\nPARKING DURATION")
    print("------------------------------------")
    print(
        f"Average Duration     : "
        f"{analytics['avg_duration_minutes']:.2f} minutes"
    )

    print("\n====================================")


if __name__ == "__main__":
    print("\nLoading parking analytics...")

    analytics = get_parking_analytics()

    display_analytics(analytics)