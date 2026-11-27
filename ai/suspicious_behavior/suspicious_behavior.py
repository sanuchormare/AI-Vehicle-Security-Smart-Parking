import os
import mysql.connector
from dotenv import load_dotenv

# ---------------------------------------------------------
# ENVIRONMENT / DATABASE CONFIGURATION
# ---------------------------------------------------------

load_dotenv()

DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "port": int(os.getenv("DB_PORT", 3306)),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME"),
}


# ---------------------------------------------------------
# DATABASE CONNECTION
# ---------------------------------------------------------

def get_connection():
    return mysql.connector.connect(**DB_CONFIG)


# ---------------------------------------------------------
# GET ALL VEHICLE PLATES FROM DATABASE
# ---------------------------------------------------------

def get_all_vehicle_plates():
    connection = get_connection()
    cursor = connection.cursor()

    query = """
        SELECT DISTINCT plate_number
        FROM (
            SELECT plate_number
            FROM parking_records
            WHERE plate_number IS NOT NULL

            UNION

            SELECT plate_number
            FROM guest_requests
            WHERE plate_number IS NOT NULL

            UNION

            SELECT plate_number
            FROM parking_violations
            WHERE plate_number IS NOT NULL
        ) AS vehicles
        ORDER BY plate_number;
    """

    cursor.execute(query)

    plates = [row[0] for row in cursor.fetchall()]

    cursor.close()
    connection.close()

    return plates


# ---------------------------------------------------------
# EXTRACT BEHAVIOR FEATURES FOR ONE VEHICLE
# ---------------------------------------------------------

def get_vehicle_behavior(plate_number):
    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    # -----------------------------
    # Parking history
    # -----------------------------

    cursor.execute(
        """
        SELECT
            COUNT(*) AS total_visits,

            SUM(
                CASE
                    WHEN parking_status = 'ACTIVE'
                    THEN 1 ELSE 0
                END
            ) AS active_parking_records,

            SUM(
                CASE
                    WHEN category = 'RESIDENT'
                    THEN 1 ELSE 0
                END
            ) AS resident_visits,

            SUM(
                CASE
                    WHEN category = 'GUEST'
                    THEN 1 ELSE 0
                END
            ) AS guest_visits

        FROM parking_records
        WHERE plate_number = %s
        """,
        (plate_number,),
    )

    parking = cursor.fetchone()

    # -----------------------------
    # Guest request history
    # -----------------------------

    cursor.execute(
        """
        SELECT
            COUNT(*) AS total_guest_requests,

            SUM(
                CASE
                    WHEN approval_status = 'APPROVED'
                    THEN 1 ELSE 0
                END
            ) AS approved_requests,

            SUM(
                CASE
                    WHEN approval_status = 'REJECTED'
                    THEN 1 ELSE 0
                END
            ) AS rejected_requests,

            SUM(
                CASE
                    WHEN approval_status = 'PENDING'
                    THEN 1 ELSE 0
                END
            ) AS pending_requests,

            COUNT(DISTINCT guest_phone) AS unique_phone_numbers,

            COUNT(DISTINCT guest_name) AS unique_guest_names,

            COUNT(DISTINCT visiting_flat) AS unique_flats_visited

        FROM guest_requests
        WHERE plate_number = %s
        """,
        (plate_number,),
    )

    guest = cursor.fetchone()

    # -----------------------------
    # Parking violation history
    # -----------------------------

    cursor.execute(
        """
        SELECT
            COUNT(*) AS total_violations,

            SUM(
                CASE
                    WHEN violation_type = 'WRONG_SLOT'
                    THEN 1 ELSE 0
                END
            ) AS wrong_slot_count,

            SUM(
                CASE
                    WHEN violation_type = 'WRONG_PARKING_CATEGORY'
                    THEN 1 ELSE 0
                END
            ) AS wrong_category_count,

            SUM(
                CASE
                    WHEN violation_type = 'OUTSIDE_BOUNDARY'
                    THEN 1 ELSE 0
                END
            ) AS outside_boundary_count,

            SUM(
                CASE
                    WHEN violation_type =
                    'WRONG_SLOT_AND_OUTSIDE_BOUNDARY'
                    THEN 1 ELSE 0
                END
            ) AS wrong_slot_boundary_count,

            SUM(
                CASE
                    WHEN violation_type =
                    'WRONG_PARKING_CATEGORY_AND_OUTSIDE_BOUNDARY'
                    THEN 1 ELSE 0
                END
            ) AS wrong_category_boundary_count

        FROM parking_violations
        WHERE plate_number = %s
        """,
        (plate_number,),
    )

    violations = cursor.fetchone()

    cursor.close()
    connection.close()

    # MySQL SUM() can return None when there are no matching rows.
    def safe_int(value):
        return int(value) if value is not None else 0

    behavior = {
        "plate_number": plate_number,

        "total_visits":
            safe_int(parking["total_visits"]),

        "active_parking_records":
            safe_int(parking["active_parking_records"]),

        "resident_visits":
            safe_int(parking["resident_visits"]),

        "guest_visits":
            safe_int(parking["guest_visits"]),

        "total_guest_requests":
            safe_int(guest["total_guest_requests"]),

        "approved_requests":
            safe_int(guest["approved_requests"]),

        "rejected_requests":
            safe_int(guest["rejected_requests"]),

        "pending_requests":
            safe_int(guest["pending_requests"]),

        "unique_phone_numbers":
            safe_int(guest["unique_phone_numbers"]),

        "unique_guest_names":
            safe_int(guest["unique_guest_names"]),

        "unique_flats_visited":
            safe_int(guest["unique_flats_visited"]),

        "total_violations":
            safe_int(violations["total_violations"]),

        "wrong_slot_count":
            safe_int(violations["wrong_slot_count"]),

        "wrong_category_count":
            safe_int(violations["wrong_category_count"]),

        "outside_boundary_count":
            safe_int(violations["outside_boundary_count"]),

        "wrong_slot_boundary_count":
            safe_int(violations["wrong_slot_boundary_count"]),

        "wrong_category_boundary_count":
            safe_int(violations["wrong_category_boundary_count"]),
    }

    return behavior


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print()
    print("=" * 60)
    print("AI VEHICLE SECURITY - BEHAVIOR FEATURE EXTRACTION")
    print("=" * 60)

    try:
        plates = get_all_vehicle_plates()

        print(f"Unique Vehicle Plates Found : {len(plates)}")

        if not plates:
            print("No vehicle records found in database.")
            return

        for index, plate in enumerate(plates, start=1):

            behavior = get_vehicle_behavior(plate)

            print()
            print("-" * 60)
            print(f"VEHICLE #{index}")
            print("-" * 60)

            print(f"Plate Number               : {behavior['plate_number']}")
            print(f"Total Parking Visits       : {behavior['total_visits']}")
            print(f"Active Parking Records     : {behavior['active_parking_records']}")
            print(f"Resident Visits            : {behavior['resident_visits']}")
            print(f"Guest Visits               : {behavior['guest_visits']}")

            print()
            print("GUEST BEHAVIOR")
            print(f"Guest Requests             : {behavior['total_guest_requests']}")
            print(f"Approved Requests          : {behavior['approved_requests']}")
            print(f"Rejected Requests          : {behavior['rejected_requests']}")
            print(f"Pending Requests           : {behavior['pending_requests']}")
            print(f"Unique Guest Names         : {behavior['unique_guest_names']}")
            print(f"Unique Phone Numbers       : {behavior['unique_phone_numbers']}")
            print(f"Unique Flats Visited       : {behavior['unique_flats_visited']}")

            print()
            print("PARKING BEHAVIOR")
            print(f"Total Violations           : {behavior['total_violations']}")
            print(f"Wrong Slot                 : {behavior['wrong_slot_count']}")
            print(f"Wrong Category             : {behavior['wrong_category_count']}")
            print(f"Outside Boundary           : {behavior['outside_boundary_count']}")
            print(
                "Wrong Slot + Boundary       : "
                f"{behavior['wrong_slot_boundary_count']}"
            )
            print(
                "Wrong Category + Boundary   : "
                f"{behavior['wrong_category_boundary_count']}"
            )

        print()
        print("=" * 60)
        print("FEATURE EXTRACTION COMPLETED")
        print("=" * 60)

    except mysql.connector.Error as error:

        print()
        print("DATABASE ERROR")
        print(error)

    except Exception as error:

        print()
        print("SYSTEM ERROR")
        print(error)


if __name__ == "__main__":
    main()