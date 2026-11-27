import os
import sys

from flask import Flask, jsonify, request, render_template
from flask_cors import CORS

# ============================================================
# PROJECT PATHS
# ============================================================

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BACKEND_DIR)
FRONTEND_DIR = os.path.join(PROJECT_DIR, "frontend")
TEMPLATE_DIR = os.path.join(FRONTEND_DIR, "templates")
STATIC_DIR = os.path.join(FRONTEND_DIR, "static")

print("\n==============================================")
print(" SMART PARKING FRONTEND PATH")
print("==============================================")
print("Backend:", BACKEND_DIR)
print("Project:", PROJECT_DIR)
print("Frontend:", FRONTEND_DIR)
print("Templates:", TEMPLATE_DIR)
print("Static:", STATIC_DIR)
print("dashboard.html:", os.path.exists(os.path.join(TEMPLATE_DIR, "dashboard.html")))
print("dashboard.css:", os.path.exists(os.path.join(STATIC_DIR, "dashboard.css")))
print("dashboard.js:", os.path.exists(os.path.join(STATIC_DIR, "dashboard.js")))
print("==============================================\n")

# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=STATIC_DIR,
)
CORS(app)

# ============================================================
# DATABASE MODULE PATH
# ============================================================

AI_DATABASE_PATH = os.path.join(PROJECT_DIR, "ai", "final_pipeline")
if AI_DATABASE_PATH not in sys.path:
    sys.path.insert(0, AI_DATABASE_PATH)

from db import (
    test_database_connection,
    get_dashboard_stats,
    get_available_resident_slots,
    add_resident,
    get_all_residents,
    deactivate_resident,
    get_all_vehicles,
    get_all_guest_requests,
    get_active_parking_vehicles,
    get_parking_management_data,
    get_entry_exit_records,
)
from db import get_connection

# ============================================================
# HOME / DASHBOARD
# ============================================================

@app.route("/")
def home():
    return render_template("dashboard.html")

# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "success": True,
        "message": "Smart Parking Backend is running.",
    }), 200

# ============================================================
# DATABASE TEST
# ============================================================

@app.route("/api/database-test", methods=["GET"])
@app.route("/api/test-database", methods=["GET"])
def database_test():
    result = test_database_connection()
    return jsonify(result), 200 if result.get("success") else 500

# ============================================================
# DASHBOARD STATISTICS
# ============================================================

@app.route("/api/dashboard/stats", methods=["GET"])
def dashboard_stats():
    """Return live dashboard statistics from MySQL."""
    connection = None
    cursor = None

    try:
        result = get_dashboard_stats()

        if not result.get("success"):
            return jsonify({
                "success": False,
                "message": result.get(
                    "error",
                    "Unable to load dashboard statistics.",
                ),
            }), 500

        stats = dict(result.get("stats", {}))

        # IMPORTANT:
        # Read resident count directly from the residents table.
        # No hardcoded value is used.
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute("SELECT COUNT(*) AS total_residents FROM residents")
        resident_result = cursor.fetchone() or {}
        stats["total_residents"] = int(
            resident_result.get("total_residents", 0) or 0
        )

        normalized_stats = {
            "total_residents": int(stats.get("total_residents", 0) or 0),
            "registered_vehicles": int(stats.get("registered_vehicles", 0) or 0),
            "vehicles_inside": int(stats.get("vehicles_inside", 0) or 0),
            "available_slots": int(stats.get("available_slots", 0) or 0),
            "occupied_slots": int(stats.get("occupied_slots", 0) or 0),
            "today_entries": int(stats.get("today_entries", 0) or 0),
            "today_exits": int(stats.get("today_exits", 0) or 0),
            "pending_guest_requests": int(
                stats.get("pending_guest_requests", 0) or 0
            ),
            "parking_violations": int(stats.get("parking_violations", 0) or 0),
        }

        # Return both formats so old and new dashboard.js versions work.
        return jsonify({
            "success": True,
            "stats": normalized_stats,
            **normalized_stats,
        }), 200

    except Exception as error:
        print("Dashboard Statistics Error:", error)
        return jsonify({
            "success": False,
            "message": str(error),
        }), 500

    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()

# ============================================================
# CURRENTLY PARKED VEHICLES
# ============================================================

@app.route("/api/active-parking", methods=["GET"])
def active_parking():
    result = get_active_parking_vehicles()
    if result.get("success"):
        return jsonify(result.get("vehicles", [])), 200
    return jsonify({
        "success": False,
        "message": result.get(
            "error", "Unable to load active parking vehicles."
        ),
    }), 500

# ============================================================
# AVAILABLE RESIDENT PARKING SLOTS
# ============================================================

@app.route("/api/resident-slots", methods=["GET"])
def resident_slots():
    result = get_available_resident_slots()
    return jsonify(result), 200 if result.get("success") else 500

# ============================================================
# GET ALL RESIDENTS
# ============================================================

@app.route("/api/residents", methods=["GET"])
def residents():
    result = get_all_residents()
    return jsonify(result), 200 if result.get("success") else 500

# ============================================================
# ADD RESIDENT
# ============================================================

@app.route("/api/residents", methods=["POST"])
def create_resident():
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                "success": False,
                "message": "Request body is required.",
            }), 400

        name = data.get("name", data.get("resident_name"))
        flat_number = data.get("flat_number")
        phone_number = data.get("phone_number")
        email = data.get("email")
        plate_number = data.get("plate_number")
        vehicle_type = data.get("vehicle_type")
        vehicle_model = data.get("vehicle_model")
        vehicle_color = data.get("vehicle_color")
        parking_slot_id = data.get("parking_slot_id")

        required_fields = {
            "name": name,
            "flat_number": flat_number,
            "phone_number": phone_number,
            "plate_number": plate_number,
            "vehicle_type": vehicle_type,
            "parking_slot_id": parking_slot_id,
        }

        missing_fields = [
            field
            for field, value in required_fields.items()
            if value is None or str(value).strip() == ""
        ]

        if missing_fields:
            return jsonify({
                "success": False,
                "message": "Missing required fields: " + ", ".join(missing_fields),
            }), 400

        result = add_resident(
            name=name,
            flat_number=flat_number,
            phone_number=phone_number,
            email=email,
            plate_number=plate_number,
            vehicle_type=vehicle_type,
            vehicle_model=vehicle_model,
            vehicle_color=vehicle_color,
            parking_slot_id=parking_slot_id,
        )

        return jsonify(result), 201 if result.get("success") else 400

    except Exception as error:
        print("Add Resident Error:", error)
        return jsonify({
            "success": False,
            "message": str(error),
        }), 500

# ============================================================
# DEACTIVATE RESIDENT VEHICLE
# ============================================================

@app.route("/api/residents/<int:vehicle_id>/deactivate", methods=["POST", "PUT"])
def deactivate_resident_vehicle(vehicle_id):
    try:
        result = deactivate_resident(vehicle_id)
        return jsonify(result), 200 if result.get("success") else 400
    except Exception as error:
        print("Deactivate Resident Error:", error)
        return jsonify({
            "success": False,
            "message": str(error),
        }), 500

# ============================================================
# GET ALL VEHICLES
# ============================================================

@app.route("/api/vehicles", methods=["GET"])
def vehicles():
    result = get_all_vehicles()
    return jsonify(result), 200 if result.get("success") else 500

# ============================================================
# GET ALL GUEST REQUESTS
# ============================================================

@app.route("/api/guest-requests", methods=["GET"])
def guest_requests():
    result = get_all_guest_requests()
    return jsonify(result), 200 if result.get("success") else 500

# ============================================================
# PARKING MANAGEMENT
# ============================================================

@app.route("/api/parking-management", methods=["GET"])
def parking_management():
    result = get_parking_management_data()
    return jsonify(result), 200 if result.get("success") else 500

# ============================================================
# ENTRY / EXIT RECORDS
# ============================================================

@app.route("/api/entry-exit", methods=["GET"])
def entry_exit_records():
    search = request.args.get("search", "").strip()
    result = get_entry_exit_records(search)

    if result.get("success"):
        return jsonify(result), 200

    return jsonify({
        "success": False,
        "message": result.get(
            "error", "Unable to load entry and exit records."
        ),
    }), 500

# ============================================================
# PARKING VIOLATIONS
# ============================================================

@app.route("/api/parking-violations", methods=["GET"])
def parking_violations():
    try:
        from db import get_parking_violations

        result = get_parking_violations(
            search=request.args.get("search"),
            status=request.args.get("status"),
        )

        return jsonify(result), 200 if result.get("success") else 500

    except ImportError:
        return jsonify({
            "success": False,
            "message": "Parking violations database function is not implemented yet.",
        }), 501

    except Exception as error:
        print("Parking Violations Error:", error)
        return jsonify({
            "success": False,
            "message": str(error),
        }), 500

# ============================================================
# RESOLVE PARKING VIOLATION
# ============================================================

@app.route("/api/parking-violations/<int:violation_id>/resolve", methods=["POST", "PUT"])
def resolve_parking_violation_route(violation_id):
    try:
        from db import resolve_parking_violation

        data = request.get_json(silent=True) or {}
        remarks = data.get("remarks")
        result = resolve_parking_violation(violation_id, remarks)

        return jsonify(result), 200 if result.get("success") else 400

    except ImportError:
        return jsonify({
            "success": False,
            "message": "Violation resolve function is not implemented yet.",
        }), 501

    except Exception as error:
        print("Resolve Violation Error:", error)
        return jsonify({
            "success": False,
            "message": str(error),
        }), 500

# ============================================================
# ANALYTICS
# ============================================================

@app.route("/api/analytics", methods=["GET"])
def analytics():
    try:
        from db import get_analytics_data
        result = get_analytics_data()
        return jsonify(result), 200 if result.get("success") else 500

    except ImportError:
        return jsonify({
            "success": False,
            "message": "Analytics database function is not implemented yet.",
        }), 501

    except Exception as error:
        print("Analytics Error:", error)
        return jsonify({
            "success": False,
            "message": str(error),
        }), 500

# ============================================================
# REPORTS
# ============================================================

@app.route("/api/reports", methods=["GET"])
def reports():
    try:
        from db import get_report_data

        report_type = request.args.get("type", "all")
        from_date = request.args.get("from_date")
        to_date = request.args.get("to_date")

        result = get_report_data(report_type, from_date, to_date)
        return jsonify(result), 200 if result.get("success") else 500

    except ImportError:
        return jsonify({
            "success": False,
            "message": "Report database function is not implemented yet.",
        }), 501

    except Exception as error:
        print("Reports Error:", error)
        return jsonify({
            "success": False,
            "message": str(error),
        }), 500

# ============================================================
# CHANGE ADMIN PASSWORD
# ============================================================

@app.route("/api/admin/change-password", methods=["POST", "PUT"])
def change_password():
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                "success": False,
                "message": "Request body is required.",
            }), 400

        current_password = data.get("current_password")
        new_password = data.get("new_password")
        confirm_password = data.get("confirm_password", new_password)

        if not current_password:
            return jsonify({"success": False, "message": "Current password is required."}), 400
        if not new_password:
            return jsonify({"success": False, "message": "New password is required."}), 400
        if not confirm_password:
            return jsonify({"success": False, "message": "Confirm password is required."}), 400
        if new_password != confirm_password:
            return jsonify({
                "success": False,
                "message": "New password and confirm password do not match.",
            }), 400
        if current_password == new_password:
            return jsonify({
                "success": False,
                "message": "New password must be different from current password.",
            }), 400

        from db import change_admin_password
        result = change_admin_password(current_password, new_password)
        return jsonify(result), 200 if result.get("success") else 400

    except ImportError:
        return jsonify({
            "success": False,
            "message": "Change password database function is not implemented yet.",
        }), 501

    except Exception as error:
        print("Change Password Error:", error)
        return jsonify({
            "success": False,
            "message": str(error),
        }), 500

# ============================================================
# ADMIN LOGOUT
# ============================================================

@app.route("/api/admin/logout", methods=["POST"])
def admin_logout():
    return jsonify({
        "success": True,
        "message": "Logout successful.",
    }), 200

# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def page_not_found(error):
    return jsonify({
        "success": False,
        "message": "Endpoint not found.",
    }), 404

@app.errorhandler(500)
def internal_server_error(error):
    return jsonify({
        "success": False,
        "message": "Internal server error.",
    }), 500

# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    print("\n==============================================")
    print(" AI VEHICLE SECURITY & SMART PARKING SYSTEM")
    print("==============================================")
    print("Backend running on:")
    print("http://127.0.0.1:5000")
    print("==============================================\n")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
    )
