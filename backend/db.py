import os
import sys
import hashlib
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AI_DATABASE_PATH = os.path.join(
    PROJECT_ROOT,
    "ai",
    "final_pipeline"
)

if AI_DATABASE_PATH not in sys.path:
    sys.path.insert(0, AI_DATABASE_PATH)

from database import get_connection


# ============================================================
# TEST DATABASE CONNECTION
# ============================================================

def test_database_connection():
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute("SELECT DATABASE()")
        result = cursor.fetchone()

        return {
            "success": True,
            "database": result[0]
        }

    except Exception as error:
        print("Database Connection Error:", error)

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ============================================================
# DASHBOARD STATISTICS
# ============================================================

def get_dashboard_stats():
    """
    Return dashboard statistics using live parking records as the
    source of truth for current slot occupancy.

    The parking_slots.status field can become stale if a camera pipeline
    updates parking_records but does not update the slot status. Therefore,
    current occupancy is calculated from active parking records rather than
    trusting the stored slot status alone.
    """
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        # Keep resident and registered-vehicle totals based on their active
        # records, as before.
        queries = {
            "total_residents": """
                SELECT COUNT(*) AS count
                FROM residents
                WHERE status = 'ACTIVE'
            """,
            "registered_vehicles": """
                SELECT COUNT(*) AS count
                FROM resident_vehicles
                WHERE status = 'ACTIVE'
            """,
            "vehicles_inside": """
                SELECT COUNT(*) AS count
                FROM parking_records
                WHERE parking_status = 'ACTIVE'
            """,
            # Count distinct physical slots assigned to currently active
            # parking records. This prevents duplicate active records for a
            # slot from inflating the dashboard's occupied-slot count.
            "occupied_slots": """
                SELECT COUNT(DISTINCT slot_id) AS count
                FROM parking_records
                WHERE parking_status = 'ACTIVE'
                  AND slot_id IS NOT NULL
            """,
            "total_slots": """
                SELECT COUNT(*) AS count
                FROM parking_slots
            """,
            "today_entries": """
                SELECT COUNT(*) AS count
                FROM parking_records
                WHERE DATE(entry_time) = CURDATE()
            """,
            "today_exits": """
                SELECT COUNT(*) AS count
                FROM parking_records
                WHERE exit_time IS NOT NULL
                  AND DATE(exit_time) = CURDATE()
            """,
            "pending_guest_requests": """
                SELECT COUNT(*) AS count
                FROM guest_requests
                WHERE approval_status = 'PENDING'
            """,
            "parking_violations": """
                SELECT COUNT(*) AS count
                FROM parking_violations
            """,
        }

        stats = {}
        for key, query in queries.items():
            try:
                cursor.execute(query)
                result = cursor.fetchone()
                stats[key] = int(result["count"] if result else 0)
            except Exception as error:
                print(f"Dashboard query error for {key}:", error)
                connection.rollback()
                stats[key] = 0

        # Available slots are derived from total slots minus currently
        # occupied physical slots, keeping the two dashboard cards aligned.
        total_slots = stats.pop("total_slots", 0)
        occupied_slots = stats.get("occupied_slots", 0)
        stats["available_slots"] = max(total_slots - occupied_slots, 0)

        return {
            "success": True,
            "stats": stats,
        }

    except Exception as error:
        print("Dashboard Database Error:", error)
        return {
            "success": False,
            "error": str(error),
        }

    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


# ============================================================
# AVAILABLE RESIDENT SLOTS
# ============================================================

def get_available_resident_slots():
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT
                ps.slot_id,
                ps.slot_number,
                ps.slot_type,
                ps.slot_category,
                ps.status
            FROM parking_slots ps
            WHERE ps.slot_category = 'RESIDENT'
              AND ps.status = 'AVAILABLE'
              AND NOT EXISTS (
                  SELECT 1
                  FROM resident_vehicles rv
                  WHERE rv.parking_slot_id = ps.slot_id
                    AND rv.status = 'ACTIVE'
              )
            ORDER BY ps.slot_id
        """

        cursor.execute(query)

        return {
            "success": True,
            "slots": cursor.fetchall()
        }

    except Exception as error:
        print("Resident Slots Database Error:", error)

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ============================================================
# ADD RESIDENT
#
# Optional fields are kept compatible with the existing DB
# and with the new app.py.
# ============================================================

def add_resident(
    name,
    flat_number,
    phone_number,
    plate_number,
    vehicle_type,
    parking_slot_id,
    email=None,
    vehicle_model=None,
    vehicle_color=None
):
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        # ----------------------------------------------------
        # CHECK DUPLICATE VEHICLE
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT vehicle_id
            FROM resident_vehicles
            WHERE plate_number = %s
              AND status = 'ACTIVE'
            LIMIT 1
            """,
            (plate_number,)
        )

        existing_vehicle = cursor.fetchone()

        if existing_vehicle:
            return {
                "success": False,
                "error": "This vehicle number is already registered."
            }

        # ----------------------------------------------------
        # CHECK DUPLICATE FLAT
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT resident_id
            FROM residents
            WHERE flat_number = %s
            LIMIT 1
            """,
            (flat_number,)
        )

        existing_resident = cursor.fetchone()

        if existing_resident:
            return {
                "success": False,
                "error": "This flat number is already registered."
            }

        # ----------------------------------------------------
        # CHECK PARKING SLOT
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT
                ps.slot_id,
                ps.slot_number,
                ps.slot_category,
                ps.status
            FROM parking_slots ps
            WHERE ps.slot_id = %s
              AND ps.slot_category = 'RESIDENT'
              AND ps.status = 'AVAILABLE'
              AND NOT EXISTS (
                  SELECT 1
                  FROM resident_vehicles rv
                  WHERE rv.parking_slot_id = ps.slot_id
                    AND rv.status = 'ACTIVE'
              )
            LIMIT 1
            """,
            (parking_slot_id,)
        )

        parking_slot = cursor.fetchone()

        if not parking_slot:
            return {
                "success": False,
                "error": "Selected parking slot is not available."
            }

        # ----------------------------------------------------
        # INSERT RESIDENT
        # ----------------------------------------------------

        cursor.execute(
            """
            INSERT INTO residents
            (
                resident_name,
                flat_number,
                phone_number,
                email
            )
            VALUES
            (
                %s,
                %s,
                %s,
                %s
            )
            """,
            (
                name,
                flat_number,
                phone_number,
                email if email else None
            )
        )

        resident_id = cursor.lastrowid

        # ----------------------------------------------------
        # INSERT VEHICLE
        # ----------------------------------------------------

        cursor.execute(
            """
            INSERT INTO resident_vehicles
            (
                resident_id,
                plate_number,
                vehicle_type,
                vehicle_model,
                vehicle_color,
                parking_slot_id,
                status
            )
            VALUES
            (
                %s,
                %s,
                %s,
                %s,
                %s,
                %s,
                'ACTIVE'
            )
            """,
            (
                resident_id,
                plate_number,
                vehicle_type.upper(),
                vehicle_model if vehicle_model else None,
                vehicle_color if vehicle_color else None,
                parking_slot_id
            )
        )

        vehicle_id = cursor.lastrowid

        # ----------------------------------------------------
        # COMMIT
        # ----------------------------------------------------

        connection.commit()

        return {
            "success": True,
            "resident_id": resident_id,
            "vehicle_id": vehicle_id,
            "parking_slot_id": parking_slot["slot_id"],
            "parking_slot_number": parking_slot["slot_number"],
            "message": "Resident added successfully."
        }

    except Exception as error:

        if connection:
            connection.rollback()

        print("Add Resident Database Error:", error)

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ============================================================
# GET ALL RESIDENTS
# ============================================================

def get_all_residents(search=""):
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT
                r.resident_id,
                r.resident_name,
                r.flat_number,
                r.phone_number,
                r.email,
                r.created_at,

                rv.vehicle_id,
                rv.plate_number,
                rv.vehicle_type,
                rv.vehicle_model,
                rv.vehicle_color,
                rv.parking_slot_id,
                rv.status AS vehicle_status,

                ps.slot_number

            FROM residents r

            LEFT JOIN resident_vehicles rv
                ON r.resident_id = rv.resident_id

            LEFT JOIN parking_slots ps
                ON rv.parking_slot_id = ps.slot_id
        """

        parameters = []

        if search:
            query += """
                WHERE
                    r.resident_name LIKE %s
                    OR r.flat_number LIKE %s
                    OR r.phone_number LIKE %s
                    OR rv.plate_number LIKE %s
            """

            search_value = f"%{search}%"

            parameters = [
                search_value,
                search_value,
                search_value,
                search_value
            ]

        query += """
            ORDER BY r.resident_id DESC
        """

        cursor.execute(query, parameters)

        return {
            "success": True,
            "residents": cursor.fetchall()
        }

    except Exception as error:
        print("Get Residents Database Error:", error)

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ============================================================
# DEACTIVATE RESIDENT VEHICLE
#
# The existing system passes vehicle_id.
# ============================================================

def deactivate_resident(vehicle_id):
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute(
            """
            SELECT
                vehicle_id,
                resident_id,
                plate_number,
                status
            FROM resident_vehicles
            WHERE vehicle_id = %s
            """,
            (vehicle_id,)
        )

        vehicle = cursor.fetchone()

        if not vehicle:
            return {
                "success": False,
                "error": "Vehicle record not found."
            }

        if vehicle["status"] != "ACTIVE":
            return {
                "success": False,
                "error": "This resident vehicle is already inactive."
            }

        # ----------------------------------------------------
        # DO NOT DEACTIVATE VEHICLE WHILE INSIDE
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT parking_record_id
            FROM parking_records
            WHERE plate_number = %s
              AND parking_status = 'ACTIVE'
            LIMIT 1
            """,
            (vehicle["plate_number"],)
        )

        active_record = cursor.fetchone()

        if active_record:
            return {
                "success": False,
                "error": (
                    "Cannot deactivate a vehicle while it is "
                    "currently inside the parking area."
                )
            }

        # ----------------------------------------------------
        # DEACTIVATE VEHICLE
        # ----------------------------------------------------

        cursor.execute(
            """
            UPDATE resident_vehicles
            SET status = 'INACTIVE'
            WHERE vehicle_id = %s
            """,
            (vehicle_id,)
        )

        connection.commit()

        return {
            "success": True,
            "vehicle_id": vehicle_id,
            "message": "Resident vehicle deactivated successfully."
        }

    except Exception as error:

        if connection:
            connection.rollback()

        print("Deactivate Vehicle Database Error:", error)

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ============================================================
# GET ALL VEHICLES
# ============================================================

def get_all_vehicles(search=""):
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT
                rv.vehicle_id,
                rv.resident_id,
                rv.plate_number,
                rv.vehicle_type,
                rv.vehicle_model,
                rv.vehicle_color,
                rv.parking_slot_id,
                rv.status AS vehicle_status,
                rv.created_at,

                r.resident_name,
                r.flat_number,
                r.phone_number,

                ps.slot_number

            FROM resident_vehicles rv

            INNER JOIN residents r
                ON rv.resident_id = r.resident_id

            LEFT JOIN parking_slots ps
                ON rv.parking_slot_id = ps.slot_id
        """

        parameters = []

        if search:
            query += """
                WHERE
                    rv.plate_number LIKE %s
                    OR rv.vehicle_model LIKE %s
                    OR r.resident_name LIKE %s
                    OR r.flat_number LIKE %s
            """

            search_value = f"%{search}%"

            parameters = [
                search_value,
                search_value,
                search_value,
                search_value
            ]

        query += """
            ORDER BY rv.vehicle_id DESC
        """

        cursor.execute(query, parameters)

        return {
            "success": True,
            "vehicles": cursor.fetchall()
        }

    except Exception as error:
        print("Get Vehicles Database Error:", error)

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ============================================================
# GET ALL GUEST REQUESTS
# ============================================================

def get_all_guest_requests():
    connection = None
    cursor = None

    try:
        connection = get_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        query = """
            SELECT
                gr.guest_request_id,
                gr.plate_number,
                gr.guest_name,
                gr.guest_phone,
                gr.visiting_flat,
                gr.resident_id,
                gr.approval_status,
                gr.approval_time,
                gr.remarks,

                r.resident_name,
                r.flat_number

            FROM guest_requests gr

            LEFT JOIN residents r
                ON gr.resident_id = r.resident_id

            ORDER BY
                gr.guest_request_id DESC
        """

        cursor.execute(query)

        guest_requests = cursor.fetchall()

        return {
            "success": True,
            "guest_requests": guest_requests,
            "requests": guest_requests
        }

    except Exception as error:

        print(
            "Guest Requests Database Error:",
            error
        )

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


# ============================================================
# GET CURRENTLY PARKED VEHICLES
# ============================================================

def get_active_parking_vehicles():
    connection = None
    cursor = None

    try:
        connection = get_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        query = """
            SELECT
                pr.parking_record_id,
                pr.plate_number,
                pr.vehicle_type,
                pr.category,
                pr.slot_id,
                pr.entry_time,
                pr.parking_status,

                ps.slot_number,
                ps.slot_type,
                ps.slot_category,

                rv.vehicle_id,
                rv.resident_id,
                rv.vehicle_model,
                rv.vehicle_color,

                r.resident_name,
                r.flat_number,
                r.phone_number,

                gr.guest_name,
                gr.guest_phone,
                gr.visiting_flat

            FROM parking_records pr

            LEFT JOIN parking_slots ps
                ON pr.slot_id = ps.slot_id

            LEFT JOIN resident_vehicles rv
                ON pr.plate_number = rv.plate_number
                AND rv.status = 'ACTIVE'

            LEFT JOIN residents r
                ON rv.resident_id = r.resident_id

            LEFT JOIN guest_requests gr
                ON gr.guest_request_id = (
                    SELECT gr2.guest_request_id
                    FROM guest_requests gr2
                    WHERE gr2.plate_number = pr.plate_number
                      AND gr2.approval_status = 'APPROVED'
                    ORDER BY gr2.guest_request_id DESC
                    LIMIT 1
                )

            WHERE pr.parking_status = 'ACTIVE'

            ORDER BY
                pr.entry_time DESC
        """

        cursor.execute(query)

        vehicles = cursor.fetchall()

        return {
            "success": True,
            "vehicles": vehicles
        }

    except Exception as error:

        print(
            "Active Parking Database Error:",
            error
        )

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


# ============================================================
# PARKING MANAGEMENT
# ============================================================

def get_parking_management_data():
    connection = None
    cursor = None

    try:
        connection = get_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        query = """
            SELECT
                ps.slot_id,
                ps.slot_number,
                ps.slot_type,
                ps.slot_category,
                ps.status,

                pr.parking_record_id,
                pr.plate_number,
                pr.vehicle_type,
                pr.category AS vehicle_category,
                pr.entry_time

            FROM parking_slots ps

            LEFT JOIN parking_records pr
                ON ps.slot_id = pr.slot_id
                AND pr.exit_time IS NULL

            ORDER BY
                ps.slot_id ASC
        """

        cursor.execute(query)

        slots = cursor.fetchall()

        total_slots = len(slots)

        available_slots = sum(
            1
            for slot in slots
            if str(
                slot.get("status", "")
            ).upper() == "AVAILABLE"
        )

        occupied_slots = sum(
            1
            for slot in slots
            if str(
                slot.get("status", "")
            ).upper() == "OCCUPIED"
        )

        resident_slots = sum(
            1
            for slot in slots
            if str(
                slot.get("slot_category", "")
            ).upper() == "RESIDENT"
        )

        guest_slots = sum(
            1
            for slot in slots
            if str(
                slot.get("slot_category", "")
            ).upper() == "GUEST"
        )

        return {
            "success": True,

            "summary": {
                "total_slots": total_slots,
                "available_slots": available_slots,
                "occupied_slots": occupied_slots,
                "resident_slots": resident_slots,
                "guest_slots": guest_slots
            },

            "slots": slots
        }

    except Exception as error:

        print(
            "Parking Management Database Error:",
            error
        )

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


# ============================================================
# ENTRY / EXIT RECORDS
# ============================================================

def get_entry_exit_records(search=""):
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT
                pr.parking_record_id,
                pr.plate_number,
                pr.vehicle_type,
                pr.category,
                pr.slot_id,
                pr.entry_time,
                pr.exit_time,
                pr.parking_status,

                ps.slot_number,
                ps.slot_type,
                ps.slot_category,

                rv.vehicle_model,
                rv.vehicle_color,

                r.resident_name,
                r.flat_number,

                gr.guest_name,
                gr.guest_phone,
                gr.visiting_flat

            FROM parking_records pr

            LEFT JOIN parking_slots ps
                ON pr.slot_id = ps.slot_id

            LEFT JOIN resident_vehicles rv
                ON pr.plate_number = rv.plate_number
                AND rv.status = 'ACTIVE'

            LEFT JOIN residents r
                ON rv.resident_id = r.resident_id

            LEFT JOIN guest_requests gr
                ON gr.guest_request_id = (
                    SELECT gr2.guest_request_id
                    FROM guest_requests gr2
                    WHERE gr2.plate_number = pr.plate_number
                      AND gr2.approval_status = 'APPROVED'
                    ORDER BY gr2.guest_request_id DESC
                    LIMIT 1
                )
        """

        parameters = []

        if search:
            query += """
                WHERE
                    pr.plate_number LIKE %s
                    OR r.resident_name LIKE %s
                    OR r.flat_number LIKE %s
                    OR gr.guest_name LIKE %s
            """

            search_value = f"%{search}%"

            parameters = [
                search_value,
                search_value,
                search_value,
                search_value
            ]

        query += """
            ORDER BY
                pr.parking_record_id DESC
        """

        cursor.execute(
            query,
            parameters
        )

        records = cursor.fetchall()

        return {
            "success": True,
            "records": records
        }

    except Exception as error:

        print(
            "Entry Exit Records Database Error:",
            error
        )

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


# ============================================================
# PARKING VIOLATIONS
# ============================================================
def get_parking_violations(search="", status=""):
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        # existing code below...

        query = """
            SELECT *
            FROM parking_violations
        """

        parameters = []

        if search:
            query += """
                WHERE
                    CAST(violation_id AS CHAR) LIKE %s
                    OR plate_number LIKE %s
                    OR violation_type LIKE %s
                    OR status LIKE %s
            """

            search_value = f"%{search}%"

            parameters = [
                search_value,
                search_value,
                search_value,
                search_value
            ]

        query += """
            ORDER BY violation_id DESC
        """

        cursor.execute(
            query,
            parameters
        )

        violations = cursor.fetchall()

        return {
            "success": True,
            "violations": violations
        }

    except Exception as error:

        print(
            "Parking Violations Database Error:",
            error
        )

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


# ============================================================
# RESOLVE PARKING VIOLATION
# ============================================================

def resolve_parking_violation(
    violation_id,
    remarks=None
):
    connection = None
    cursor = None

    try:
        connection = get_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        # ----------------------------------------------------
        # CHECK VIOLATION
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT *
            FROM parking_violations
            WHERE violation_id = %s
            LIMIT 1
            """,
            (violation_id,)
        )

        violation = cursor.fetchone()

        if not violation:
            return {
                "success": False,
                "error": "Parking violation not found."
            }

        # ----------------------------------------------------
        # RESOLVE
        # ----------------------------------------------------

        cursor.execute(
            """
            UPDATE parking_violations
            SET
                status = 'RESOLVED',
                remarks = %s,
                resolved_at = NOW()
            WHERE violation_id = %s
            """,
            (
                remarks,
                violation_id
            )
        )

        connection.commit()

        return {
            "success": True,
            "message": "Parking violation resolved successfully.",
            "violation_id": violation_id
        }

    except Exception as error:

        if connection:
            connection.rollback()

        print(
            "Resolve Violation Database Error:",
            error
        )

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


# ============================================================
# ANALYTICS
# ============================================================

def get_analytics_data():
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        # ----------------------------------------------------
        # TOTAL ENTRIES
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT
                COUNT(*) AS total_entries
            FROM parking_records
            """
        )

        total_entries_result = cursor.fetchone()

        total_entries = (
            total_entries_result["total_entries"]
            if total_entries_result
            else 0
        )

        # ----------------------------------------------------
        # TOTAL EXITS
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT
                COUNT(*) AS total_exits
            FROM parking_records
            WHERE exit_time IS NOT NULL
            """
        )

        total_exits_result = cursor.fetchone()

        total_exits = (
            total_exits_result["total_exits"]
            if total_exits_result
            else 0
        )

        # ----------------------------------------------------
        # ACTIVE VEHICLES
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT
                COUNT(*) AS active_vehicles
            FROM parking_records
            WHERE parking_status = 'ACTIVE'
            """
        )

        active_result = cursor.fetchone()

        active_vehicles = (
            active_result["active_vehicles"]
            if active_result
            else 0
        )

        # ----------------------------------------------------
        # VEHICLE CATEGORY
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT
                category,
                COUNT(*) AS count
            FROM parking_records
            GROUP BY category
            ORDER BY count DESC
            """
        )

        category_data = cursor.fetchall()

        # ----------------------------------------------------
        # DAILY PARKING ACTIVITY
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT
                DATE(entry_time) AS date,
                COUNT(*) AS entries
            FROM parking_records
            WHERE entry_time >= DATE_SUB(
                CURDATE(),
                INTERVAL 30 DAY
            )
            GROUP BY DATE(entry_time)
            ORDER BY date ASC
            """
        )

        daily_entries = cursor.fetchall()

        cursor.execute(
            """
            SELECT
                DATE(exit_time) AS date,
                COUNT(*) AS exits
            FROM parking_records
            WHERE exit_time IS NOT NULL
              AND exit_time >= DATE_SUB(
                  CURDATE(),
                  INTERVAL 30 DAY
              )
            GROUP BY DATE(exit_time)
            ORDER BY date ASC
            """
        )

        daily_exits = cursor.fetchall()

        return {
            "success": True,

            "summary": {
                "total_entries": total_entries,
                "total_exits": total_exits,
                "active_vehicles": active_vehicles
            },

            "categories": category_data,

            "daily_entries": daily_entries,

            "daily_exits": daily_exits
        }

    except Exception as error:

        print(
            "Analytics Database Error:",
            error
        )

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


# ============================================================
# REPORT DATA
# ============================================================

def get_report_data(
    report_type="parking",
    from_date=None,
    to_date=None
):
    connection = None
    cursor = None

    try:
        connection = get_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        # ----------------------------------------------------
        # DEFAULT DATES
        # ----------------------------------------------------

        if not from_date:
            from_date = datetime.now().strftime(
                "%Y-%m-%d"
            )

        if not to_date:
            to_date = datetime.now().strftime(
                "%Y-%m-%d"
            )

        # ----------------------------------------------------
        # PARKING REPORT
        # ----------------------------------------------------

        if report_type == "parking":

            query = """
                SELECT
                    pr.parking_record_id,
                    pr.plate_number,
                    pr.vehicle_type,
                    pr.category,
                    pr.entry_time,
                    pr.exit_time,
                    pr.parking_status,
                    ps.slot_number,

                    r.resident_name,
                    r.flat_number,

                    gr.guest_name,
                    gr.visiting_flat

                FROM parking_records pr

                LEFT JOIN parking_slots ps
                    ON pr.slot_id = ps.slot_id

                LEFT JOIN resident_vehicles rv
                    ON pr.plate_number = rv.plate_number

                LEFT JOIN residents r
                    ON rv.resident_id = r.resident_id

                LEFT JOIN guest_requests gr
                    ON gr.guest_request_id = (
                        SELECT gr2.guest_request_id
                        FROM guest_requests gr2
                        WHERE gr2.plate_number = pr.plate_number
                          AND gr2.approval_status = 'APPROVED'
                        ORDER BY gr2.guest_request_id DESC
                        LIMIT 1
                    )

                WHERE DATE(pr.entry_time)
                    BETWEEN %s AND %s

                ORDER BY pr.entry_time DESC
            """

            cursor.execute(
                query,
                (
                    from_date,
                    to_date
                )
            )

            rows = cursor.fetchall()

        # ----------------------------------------------------
        # VIOLATION REPORT
        # ----------------------------------------------------

        elif report_type == "violations":

            query = """
                SELECT *
                FROM parking_violations
                WHERE DATE(created_at)
                    BETWEEN %s AND %s
                ORDER BY created_at DESC
            """

            cursor.execute(
                query,
                (
                    from_date,
                    to_date
                )
            )

            rows = cursor.fetchall()

        # ----------------------------------------------------
        # ENTRY / EXIT REPORT
        # ----------------------------------------------------

        elif report_type in (
            "entry_exit",
            "entry-exit",
            "entries"
        ):

            query = """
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
                WHERE DATE(entry_time)
                    BETWEEN %s AND %s
                ORDER BY entry_time DESC
            """

            cursor.execute(
                query,
                (
                    from_date,
                    to_date
                )
            )

            rows = cursor.fetchall()

        # ----------------------------------------------------
        # DEFAULT REPORT
        # ----------------------------------------------------

        else:

            query = """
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
                WHERE DATE(entry_time)
                    BETWEEN %s AND %s
                ORDER BY entry_time DESC
            """

            cursor.execute(
                query,
                (
                    from_date,
                    to_date
                )
            )

            rows = cursor.fetchall()

        return {
            "success": True,
            "report_type": report_type,
            "from_date": from_date,
            "to_date": to_date,
            "count": len(rows),
            "records": rows,
            "data": rows
        }

    except Exception as error:

        print(
            "Report Database Error:",
            error
        )

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


# ============================================================
# ADMIN PASSWORD
# ============================================================

def _hash_password(password):
    """
    SHA-256 helper used only if the admin table stores
    SHA-256 password hashes.
    """
    return hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()


def change_admin_password(
    current_password,
    new_password
):
    connection = None
    cursor = None

    try:
        connection = get_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        # ----------------------------------------------------
        # FIND ADMIN TABLE
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT *
            FROM admins
            LIMIT 1
            """
        )

        admin = cursor.fetchone()

        if not admin:
            return {
                "success": False,
                "error": "Admin account not found."
            }

        # ----------------------------------------------------
        # FIND PASSWORD COLUMN
        # ----------------------------------------------------

        password_column = None

        for column in (
            "password",
            "password_hash",
            "admin_password"
        ):
            if column in admin:
                password_column = column
                break

        if not password_column:
            return {
                "success": False,
                "error": "Admin password column was not found."
            }

        stored_password = admin.get(
            password_column
        )

        # ----------------------------------------------------
        # CHECK CURRENT PASSWORD
        #
        # First try plain comparison.
        # Then try SHA-256 comparison.
        # ----------------------------------------------------

        password_valid = (
            stored_password == current_password
            or
            stored_password == _hash_password(
                current_password
            )
        )

        if not password_valid:
            return {
                "success": False,
                "error": "Current password is incorrect."
            }

        # ----------------------------------------------------
        # KEEP SAME PASSWORD FORMAT
        # ----------------------------------------------------

        if stored_password == _hash_password(
            current_password
        ):
            password_to_store = _hash_password(
                new_password
            )
        else:
            password_to_store = new_password

        # ----------------------------------------------------
        # FIND PRIMARY KEY
        # ----------------------------------------------------

        primary_key = None

        for column in (
            "admin_id",
            "id",
            "admin_user_id"
        ):
            if column in admin:
                primary_key = column
                break

        if primary_key:

            cursor.execute(
                f"""
                UPDATE admins
                SET `{password_column}` = %s
                WHERE `{primary_key}` = %s
                """,
                (
                    password_to_store,
                    admin[primary_key]
                )
            )

        else:

            cursor.execute(
                f"""
                UPDATE admins
                SET `{password_column}` = %s
                LIMIT 1
                """,
                (
                    password_to_store,
                )
            )

        connection.commit()

        return {
            "success": True,
            "message": "Admin password changed successfully."
        }

    except Exception as error:

        if connection:
            connection.rollback()

        print(
            "Change Admin Password Database Error:",
            error
        )

        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()