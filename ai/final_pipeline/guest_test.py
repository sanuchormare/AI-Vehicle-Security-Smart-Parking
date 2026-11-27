from database import (
    find_resident_by_flat,
    create_guest_request,
    update_guest_request_status
)


def process_guest_verification(plate_number):

    print("\n================================")
    print("GUEST VERIFICATION")
    print("================================")

    print(
        f"Detected Plate : {plate_number}"
    )

    guest_name = input(
        "Enter Guest Name: "
    ).strip()

    guest_phone = input(
        "Enter Guest Phone: "
    ).strip()

    visiting_flat = input(
        "Enter Visiting Flat: "
    ).strip().upper()


    resident = find_resident_by_flat(
        visiting_flat
    )


    if not resident:

        print(
            "\nInvalid flat number."
        )

        print(
            "Category : UNAUTHORIZED"
        )

        print(
            "Access   : DENIED"
        )

        return {
            "category": "UNAUTHORIZED",
            "access": "DENIED",
            "status": "INVALID_FLAT"
        }


    print(
        "\nResident Found"
    )

    print(
        f"Resident Name : "
        f"{resident['resident_name']}"
    )

    print(
        f"Flat Number   : "
        f"{resident['flat_number']}"
    )


    guest_request_id = create_guest_request(
        plate_number=plate_number,
        guest_name=guest_name,
        guest_phone=guest_phone,
        visiting_flat=visiting_flat,
        resident_id=resident["resident_id"]
    )


    print(
        f"\nGuest Request ID : "
        f"{guest_request_id}"
    )

    print(
        "Approval Status  : PENDING"
    )


    approval = input(
        "\nResident Approval "
        "(APPROVE/REJECT): "
    ).strip().upper()


    if approval == "APPROVE":

        update_guest_request_status(
            guest_request_id,
            "APPROVED",
            "Approved by resident"
        )

        print(
            "\nCategory : GUEST"
        )

        print(
            "Access   : ALLOWED"
        )

        print(
            "Status   : APPROVED"
        )

        return {
            "category": "GUEST",
            "access": "ALLOWED",
            "status": "APPROVED",
            "guest_request_id":
                guest_request_id,
            "guest_name":
                guest_name,
            "guest_phone":
                guest_phone,
            "visiting_flat":
                visiting_flat,
            "host_name":
                resident["resident_name"],
            "resident_id":
                resident["resident_id"]
        }


    elif approval == "REJECT":

        update_guest_request_status(
            guest_request_id,
            "REJECTED",
            "Rejected by resident"
        )

        print(
            "\nCategory : UNAUTHORIZED"
        )

        print(
            "Access   : DENIED"
        )

        print(
            "Status   : REJECTED"
        )

        return {
            "category": "UNAUTHORIZED",
            "access": "DENIED",
            "status": "REJECTED",
            "guest_request_id":
                guest_request_id
        }


    else:

        print(
            "\nInvalid approval input."
        )

        print(
            "Request remains PENDING."
        )

        return {
            "category": "GUEST",
            "access": "PENDING",
            "status": "PENDING",
            "guest_request_id":
                guest_request_id
        }