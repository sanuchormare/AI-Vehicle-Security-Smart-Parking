import os

import mysql.connector

from dotenv import load_dotenv



load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# Database connection settings loaded from the .env file.
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "")

if not DB_NAME:
    raise RuntimeError(
        "DB_NAME is not configured. Set DB_NAME in the .env file next to database.py."
    )





def get_connection():
    """Create a MySQL connection using settings from the local .env file."""
    return mysql.connector.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME,
    )


def find_resident_by_plate(plate_number):

    connection = None

    cursor = None



    try:

        connection = get_connection()

        cursor = connection.cursor(dictionary=True)



        query = """

        SELECT

            rv.vehicle_id,

            rv.plate_number,

            rv.vehicle_type,

            rv.vehicle_model,

            rv.vehicle_color,

            rv.status,

            rv.parking_slot_id,



            r.resident_id,

            r.resident_name,

            r.flat_number,

            r.phone_number,

            r.email,



            ps.slot_number AS resident_slot_number,

            ps.slot_type AS resident_slot_type,

            ps.slot_category AS resident_slot_category,

            ps.status AS resident_slot_status



        FROM resident_vehicles rv



        JOIN residents r

            ON rv.resident_id = r.resident_id



        LEFT JOIN parking_slots ps

            ON rv.parking_slot_id = ps.slot_id



        WHERE rv.plate_number = %s

          AND rv.status = 'ACTIVE'



        LIMIT 1

        """



        cursor.execute(

            query,

            (plate_number,)

        )



        return cursor.fetchone()



    except mysql.connector.Error as error:

        print("Database Error:", error)

        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def get_resident_parking_slot(plate_number):

    connection = None

    cursor = None



    try:

        connection = get_connection()

        cursor = connection.cursor(dictionary=True)



        query = """

        SELECT

            rv.vehicle_id,

            rv.plate_number,

            rv.parking_slot_id,



            ps.slot_number,

            ps.slot_type,

            ps.slot_category,

            ps.status



        FROM resident_vehicles rv



        JOIN parking_slots ps

            ON rv.parking_slot_id = ps.slot_id



        WHERE rv.plate_number = %s

          AND rv.status = 'ACTIVE'

          AND ps.slot_category = 'RESIDENT'



        LIMIT 1

        """



        cursor.execute(

            query,

            (plate_number,)

        )



        return cursor.fetchone()



    except mysql.connector.Error as error:

        print("Database Error:", error)

        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def find_resident_by_flat(flat_number):

    connection = None

    cursor = None



    try:

        connection = get_connection()

        cursor = connection.cursor(dictionary=True)



        query = """

        SELECT

            resident_id,

            resident_name,

            flat_number,

            phone_number,

            email

        FROM residents

        WHERE flat_number = %s

        LIMIT 1

        """



        cursor.execute(

            query,

            (flat_number,)

        )



        return cursor.fetchone()



    except mysql.connector.Error as error:

        print("Database Error:", error)

        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def create_guest_request(

    plate_number,

    guest_name,

    guest_phone,

    visiting_flat,

    resident_id

):

    connection = None

    cursor = None



    try:

        connection = get_connection()

        cursor = connection.cursor()



        query = """

        INSERT INTO guest_requests (

            plate_number,

            guest_name,

            guest_phone,

            visiting_flat,

            resident_id,

            approval_status

        )

        VALUES (%s, %s, %s, %s, %s, 'PENDING')

        """



        cursor.execute(

            query,

            (

                plate_number,

                guest_name,

                guest_phone,

                visiting_flat,

                resident_id

            )

        )



        connection.commit()



        return cursor.lastrowid



    except mysql.connector.Error as error:

        if connection:

            connection.rollback()



        print("Database Error:", error)

        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def update_guest_request_status(

    guest_request_id,

    approval_status,

    remarks=None

):

    connection = None

    cursor = None



    try:

        connection = get_connection()

        cursor = connection.cursor()



        query = """

        UPDATE guest_requests

        SET

            approval_status = %s,

            approval_time = CURRENT_TIMESTAMP,

            remarks = %s

        WHERE guest_request_id = %s

        """



        cursor.execute(

            query,

            (

                approval_status,

                remarks,

                guest_request_id

            )

        )



        connection.commit()



        return cursor.rowcount > 0



    except mysql.connector.Error as error:

        if connection:

            connection.rollback()



        print("Database Error:", error)

        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def get_available_guest_parking_slot(vehicle_type):

    connection = None

    cursor = None



    try:

        connection = get_connection()

        cursor = connection.cursor(dictionary=True)



        query = """

        SELECT

            slot_id,

            slot_number,

            slot_type,

            slot_category,

            status

        FROM parking_slots

        WHERE status = 'AVAILABLE'

          AND slot_category = 'GUEST'

          AND UPPER(slot_type) = UPPER(%s)

        ORDER BY slot_id

        LIMIT 1

        """



        cursor.execute(

            query,

            (vehicle_type,)

        )



        return cursor.fetchone()



    except mysql.connector.Error as error:



        print(

            "Database Error:",

            error

        )



        raise



    finally:



        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def create_parking_entry(

    plate_number,

    vehicle_type,

    category,

    slot_id,

    vehicle_confidence,

    plate_confidence,

    ocr_confidence

):

    connection = None

    cursor = None



    try:

        connection = get_connection()

        connection.start_transaction()



        cursor = connection.cursor(

            dictionary=True

        )



        check_query = """

        SELECT

            parking_record_id,

            plate_number,

            slot_id

        FROM parking_records

        WHERE plate_number = %s

          AND parking_status = 'ACTIVE'

        LIMIT 1

        FOR UPDATE

        """



        cursor.execute(

            check_query,

            (plate_number,)

        )



        active_record = cursor.fetchone()



        if active_record:

            connection.rollback()



            return {

                "success": False,

                "reason": "ALREADY_INSIDE",

                "parking_record_id":

                    active_record["parking_record_id"],

                "slot_id":

                    active_record["slot_id"]

            }



        slot_check_query = """

        SELECT

            slot_id,

            slot_number,

            slot_type,

            slot_category,

            status

        FROM parking_slots

        WHERE slot_id = %s

        FOR UPDATE

        """



        cursor.execute(

            slot_check_query,

            (slot_id,)

        )



        slot = cursor.fetchone()



        if not slot:

            connection.rollback()



            return {

                "success": False,

                "reason": "SLOT_NOT_FOUND"

            }



        if slot["status"] != "AVAILABLE":

            connection.rollback()



            return {

                "success": False,

                "reason": "SLOT_NOT_AVAILABLE",

                "slot_number":

                    slot["slot_number"]

            }



        normalized_category = category.upper()



        if normalized_category == "RESIDENT":

            expected_slot_category = "RESIDENT"



        elif normalized_category == "GUEST":

            expected_slot_category = "GUEST"



        else:

            connection.rollback()



            return {

                "success": False,

                "reason": "INVALID_VEHICLE_CATEGORY"

            }



        if (

            slot["slot_category"]

            != expected_slot_category

        ):

            connection.rollback()



            return {

                "success": False,

                "reason": "INVALID_SLOT_CATEGORY",

                "expected_slot_category":

                    expected_slot_category,

                "actual_slot_category":

                    slot["slot_category"]

            }



        if (

            slot["slot_type"].upper()

            != vehicle_type.upper()

        ):

            connection.rollback()



            return {

                "success": False,

                "reason": "INVALID_SLOT_TYPE",

                "expected_vehicle_type":

                    vehicle_type.upper(),

                "actual_slot_type":

                    slot["slot_type"]

            }



        if normalized_category == "RESIDENT":

            resident_slot_query = """

            SELECT

                parking_slot_id

            FROM resident_vehicles

            WHERE plate_number = %s

              AND status = 'ACTIVE'

            LIMIT 1

            """



            cursor.execute(

                resident_slot_query,

                (plate_number,)

            )



            resident_vehicle = cursor.fetchone()



            if not resident_vehicle:

                connection.rollback()



                return {

                    "success": False,

                    "reason":

                        "RESIDENT_VEHICLE_NOT_FOUND"

                }



            assigned_slot_id = (

                resident_vehicle[

                    "parking_slot_id"

                ]

            )



            if assigned_slot_id is None:

                connection.rollback()



                return {

                    "success": False,

                    "reason":

                        "RESIDENT_SLOT_NOT_ASSIGNED"

                }



            if assigned_slot_id != slot_id:

                connection.rollback()



                return {

                    "success": False,

                    "reason":

                        "WRONG_RESIDENT_SLOT",

                    "assigned_slot_id":

                        assigned_slot_id,

                    "requested_slot_id":

                        slot_id

                }



        insert_query = """

        INSERT INTO parking_records (

            plate_number,

            vehicle_type,

            category,

            slot_id,

            parking_status,

            vehicle_confidence,

            plate_confidence,

            ocr_confidence

        )

        VALUES (

            %s,

            %s,

            %s,

            %s,

            'ACTIVE',

            %s,

            %s,

            %s

        )

        """



        cursor.execute(

            insert_query,

            (

                plate_number,

                vehicle_type,

                normalized_category,

                slot_id,

                vehicle_confidence,

                plate_confidence,

                ocr_confidence

            )

        )



        parking_record_id = cursor.lastrowid



        update_slot_query = """

        UPDATE parking_slots

        SET status = 'OCCUPIED'

        WHERE slot_id = %s

        """



        cursor.execute(

            update_slot_query,

            (slot_id,)

        )



        connection.commit()



        return {

            "success": True,

            "parking_record_id":

                parking_record_id,

            "slot_id":

                slot["slot_id"],

            "slot_number":

                slot["slot_number"],

            "slot_category":

                slot["slot_category"]

        }



    except mysql.connector.Error as error:

        if connection:

            connection.rollback()



        print(

            "Database Error:",

            error

        )



        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def get_all_active_parking_records():
    """Return active parking records for cautious OCR mismatch resolution.

    This is used only when OCR has no exact active-record match. The caller
    must require a unique, very-close plate match before using a result.
    """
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
                ps.status AS slot_status
            FROM parking_records pr
            LEFT JOIN parking_slots ps ON pr.slot_id = ps.slot_id
            WHERE pr.parking_status = 'ACTIVE'
              AND pr.exit_time IS NULL
            ORDER BY pr.entry_time DESC
        """
        cursor.execute(query)
        return cursor.fetchall()
    except mysql.connector.Error as error:
        print("Database Error while loading active parking records:", error)
        raise
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


def get_active_parking_record(

    plate_number

):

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

            pr.exit_time,

            pr.parking_status,



            ps.slot_number,

            ps.slot_type,

            ps.slot_category,

            ps.status AS slot_status



        FROM parking_records pr



        LEFT JOIN parking_slots ps

            ON pr.slot_id = ps.slot_id



        WHERE pr.plate_number = %s

          AND pr.parking_status = 'ACTIVE'



        ORDER BY pr.entry_time DESC



        LIMIT 1

        """



        cursor.execute(

            query,

            (plate_number,)

        )



        return cursor.fetchone()



    except mysql.connector.Error as error:

        print(

            "Database Error:",

            error

        )

        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def close_parking_record(

    parking_record_id,

    slot_id

):

    connection = None

    cursor = None



    try:

        connection = get_connection()

        connection.start_transaction()



        cursor = connection.cursor(

            dictionary=True

        )



        select_query = """

        SELECT

            parking_record_id,

            plate_number,

            slot_id,

            entry_time

        FROM parking_records

        WHERE parking_record_id = %s

          AND parking_status = 'ACTIVE'

        FOR UPDATE

        """



        cursor.execute(

            select_query,

            (parking_record_id,)

        )



        active_record = cursor.fetchone()



        if not active_record:

            connection.rollback()



            return {

                "success": False,

                "reason":

                    "ACTIVE_RECORD_NOT_FOUND"

            }



        if active_record["slot_id"] != slot_id:

            connection.rollback()



            return {

                "success": False,

                "reason":

                    "SLOT_MISMATCH"

            }



        update_record_query = """

        UPDATE parking_records

        SET

            exit_time = CURRENT_TIMESTAMP,

            parking_status = 'COMPLETED'

        WHERE parking_record_id = %s

          AND parking_status = 'ACTIVE'

        """



        cursor.execute(

            update_record_query,

            (parking_record_id,)

        )



        if cursor.rowcount == 0:

            connection.rollback()



            return {

                "success": False,

                "reason":

                    "ACTIVE_RECORD_NOT_FOUND"

            }



        update_slot_query = """

        UPDATE parking_slots

        SET status = 'AVAILABLE'

        WHERE slot_id = %s

        """



        cursor.execute(

            update_slot_query,

            (slot_id,)

        )



        exit_details_query = """

        SELECT

            parking_record_id,

            plate_number,

            vehicle_type,

            category,

            slot_id,

            entry_time,

            exit_time,

            parking_status,



            TIMESTAMPDIFF(

                SECOND,

                entry_time,

                exit_time

            ) AS duration_seconds,



            TIMESTAMPDIFF(

                MINUTE,

                entry_time,

                exit_time

            ) AS duration_minutes



        FROM parking_records



        WHERE parking_record_id = %s



        LIMIT 1

        """



        cursor.execute(

            exit_details_query,

            (parking_record_id,)

        )



        exit_details = cursor.fetchone()



        connection.commit()



        return {

            "success": True,



            "parking_record_id":

                exit_details[

                    "parking_record_id"

                ],



            "plate_number":

                exit_details[

                    "plate_number"

                ],



            "vehicle_type":

                exit_details[

                    "vehicle_type"

                ],



            "category":

                exit_details[

                    "category"

                ],



            "slot_id":

                exit_details[

                    "slot_id"

                ],



            "entry_time":

                exit_details[

                    "entry_time"

                ],



            "exit_time":

                exit_details[

                    "exit_time"

                ],



            "parking_status":

                exit_details[

                    "parking_status"

                ],



            "duration_seconds":

                exit_details[

                    "duration_seconds"

                ],



            "duration_minutes":

                exit_details[

                    "duration_minutes"

                ]

        }



    except mysql.connector.Error as error:

        if connection:

            connection.rollback()



        print(

            "Database Error:",

            error

        )



        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def find_previous_guest_by_plate(

    plate_number

):

    connection = None

    cursor = None



    try:

        connection = get_connection()



        cursor = connection.cursor(

            dictionary=True

        )



        query = """

        SELECT

            guest_request_id,

            plate_number,

            guest_name,

            guest_phone,

            visiting_flat,

            resident_id,

            approval_status,

            request_time,

            approval_time



        FROM guest_requests



        WHERE plate_number = %s



        ORDER BY request_time DESC



        LIMIT 1

        """



        cursor.execute(

            query,

            (plate_number,)

        )



        return cursor.fetchone()



    except mysql.connector.Error as error:

        print(

            "Database Error:",

            error

        )

        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def get_assigned_slot_for_plate(plate_number):

    connection = None

    cursor = None



    try:

        connection = get_connection()

        cursor = connection.cursor(dictionary=True)



        query = """

        SELECT

            pr.parking_record_id,

            pr.plate_number,

            pr.category,

            pr.slot_id AS assigned_slot_id,

            ps.slot_number AS assigned_slot_number,

            ps.slot_category,

            pr.entry_time

        FROM parking_records pr

        JOIN parking_slots ps

            ON pr.slot_id = ps.slot_id

        WHERE pr.plate_number = %s

          AND pr.parking_status = 'ACTIVE'

        ORDER BY pr.parking_record_id DESC

        LIMIT 1

        """



        cursor.execute(

            query,

            (plate_number,)

        )



        return cursor.fetchone()



    except mysql.connector.Error as error:

        print(

            "Database Error:",

            error

        )

        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()





def create_parking_violation(

    parking_record_id,

    plate_number,

    assigned_slot_id,

    actual_slot_id,

    violation_type,

    boundary_coverage=None,

    confidence=None

):

    connection = None

    cursor = None



    try:

        connection = get_connection()

        cursor = connection.cursor()



        query = """

        INSERT INTO parking_violations (

            parking_record_id,

            plate_number,

            assigned_slot_id,

            actual_slot_id,

            violation_type,

            boundary_coverage,

            confidence

        )

        VALUES (%s, %s, %s, %s, %s, %s, %s)

        """



        cursor.execute(

            query,

            (

                parking_record_id,

                plate_number,

                assigned_slot_id,

                actual_slot_id,

                violation_type,

                boundary_coverage,

                confidence

            )

        )



        connection.commit()



        return cursor.lastrowid



    except mysql.connector.Error as error:

        if connection:

            connection.rollback()



        print(

            "Database Error:",

            error

        )

        raise



    finally:

        if cursor:

            cursor.close()



        if connection and connection.is_connected():

            connection.close()
