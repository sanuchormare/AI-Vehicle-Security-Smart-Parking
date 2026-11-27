from ultralytics import YOLO

from database import (
    find_resident_by_plate,
    find_resident_by_flat,
    create_guest_request,
    update_guest_request_status,
    get_resident_parking_slot,
    get_available_guest_parking_slot,
    create_parking_entry,
    get_active_parking_record,
    close_parking_record
)

import cv2
import easyocr
import re
import os


VEHICLE_MODEL_PATH = "../vehicle_detection/yolo11n.pt"
PLATE_MODEL_PATH = "../plate_detection/license-plate-finetune-v1n.pt"

IMAGE_PATH = "MH11.png"
OUTPUT_PATH = "final_pipeline_output.jpg"

CAMERA_MODE = "ENTRY"

VEHICLE_CONFIDENCE_THRESHOLD = 0.15
PLATE_CONFIDENCE_THRESHOLD = 0.20
DUPLICATE_IOU_THRESHOLD = 0.50


VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


def clean_text(text):

    return re.sub(
        r'[^A-Za-z0-9]',
        '',
        text
    ).upper()


def is_valid_indian_plate(text):

    text = clean_text(text)

    standard_pattern = re.compile(
        r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$'
    )

    bh_pattern = re.compile(
        r'^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$'
    )

    return bool(
        standard_pattern.fullmatch(text)
        or
        bh_pattern.fullmatch(text)
    )


def correct_standard_plate(text):

    text = clean_text(text)

    letter_to_digit = {
        'O': '0',
        'I': '1',
        'L': '1',
        'Z': '2',
        'S': '5',
        'B': '8',
        'G': '6'
    }

    digit_to_letter = {
        '0': 'O',
        '1': 'I',
        '2': 'Z',
        '5': 'S',
        '8': 'B',
        '6': 'G'
    }

    chars = list(text)

    if len(chars) < 8 or len(chars) > 10:
        return text

    for i in range(
        min(
            2,
            len(chars)
        )
    ):

        if chars[i].isdigit():

            if chars[i] in digit_to_letter:

                chars[i] = digit_to_letter[
                    chars[i]
                ]

    start = max(
        0,
        len(chars) - 4
    )

    for i in range(
        start,
        len(chars)
    ):

        if chars[i].isalpha():

            if chars[i] in letter_to_digit:

                chars[i] = letter_to_digit[
                    chars[i]
                ]

    return ''.join(
        chars
    )


def correct_bh_plate(text):

    text = clean_text(text)

    letter_to_digit = {
        'O': '0',
        'I': '1',
        'L': '1',
        'Z': '2',
        'S': '5',
        'B': '8',
        'G': '6'
    }

    digit_to_letter = {
        '0': 'O',
        '1': 'I',
        '2': 'Z',
        '5': 'S',
        '8': 'B',
        '6': 'G'
    }

    chars = list(text)

    if len(chars) < 9 or len(chars) > 10:
        return text

    for i in range(
        0,
        min(
            2,
            len(chars)
        )
    ):

        if chars[i].isalpha():

            if chars[i] in letter_to_digit:

                chars[i] = letter_to_digit[
                    chars[i]
                ]

    if len(chars) >= 4:

        if chars[2].isdigit():

            if chars[2] in digit_to_letter:

                chars[2] = digit_to_letter[
                    chars[2]
                ]

        if chars[3].isdigit():

            if chars[3] in digit_to_letter:

                chars[3] = digit_to_letter[
                    chars[3]
                ]

    for i in range(
        4,
        min(
            8,
            len(chars)
        )
    ):

        if chars[i].isalpha():

            if chars[i] in letter_to_digit:

                chars[i] = letter_to_digit[
                    chars[i]
                ]

    for i in range(
        8,
        len(chars)
    ):

        if chars[i].isdigit():

            if chars[i] in digit_to_letter:

                chars[i] = digit_to_letter[
                    chars[i]
                ]

    return ''.join(
        chars
    )


def correct_ocr_plate(text):

    text = clean_text(text)

    if is_valid_indian_plate(
        text
    ):
        return text

    standard_candidate = correct_standard_plate(
        text
    )

    if is_valid_indian_plate(
        standard_candidate
    ):
        return standard_candidate

    bh_candidate = correct_bh_plate(
        text
    )

    if is_valid_indian_plate(
        bh_candidate
    ):
        return bh_candidate

    return text


def generate_plate_candidates(text):

    text = clean_text(text)

    if not text:
        return []

    candidates = {
        text
    }

    if len(text) > 10:

        for length in range(
            8,
            11
        ):

            for start in range(
                0,
                len(text) - length + 1
            ):

                candidate = text[
                    start:
                    start + length
                ]

                candidates.add(
                    candidate
                )

    return list(
        candidates
    )


def calculate_iou(
    box1,
    box2
):

    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    intersection_x1 = max(
        x1_1,
        x1_2
    )

    intersection_y1 = max(
        y1_1,
        y1_2
    )

    intersection_x2 = min(
        x2_1,
        x2_2
    )

    intersection_y2 = min(
        y2_1,
        y2_2
    )

    intersection_width = max(
        0,
        intersection_x2
        -
        intersection_x1
    )

    intersection_height = max(
        0,
        intersection_y2
        -
        intersection_y1
    )

    intersection_area = (
        intersection_width
        *
        intersection_height
    )

    box1_area = (
        max(
            0,
            x2_1 - x1_1
        )
        *
        max(
            0,
            y2_1 - y1_1
        )
    )

    box2_area = (
        max(
            0,
            x2_2 - x1_2
        )
        *
        max(
            0,
            y2_2 - y1_2
        )
    )

    union_area = (
        box1_area
        +
        box2_area
        -
        intersection_area
    )

    if union_area <= 0:
        return 0.0

    return (
        intersection_area
        /
        union_area
    )


def remove_duplicate_vehicles(
    detections,
    iou_threshold=0.50
):

    if not detections:
        return []

    detections = sorted(
        detections,
        key=lambda x:
        x["confidence"],
        reverse=True
    )

    filtered_detections = []

    for detection in detections:

        duplicate = False

        for accepted in filtered_detections:

            iou = calculate_iou(
                detection["box"],
                accepted["box"]
            )

            if iou >= iou_threshold:

                duplicate = True

                print(
                    "\nDuplicate vehicle detection removed:"
                )

                print(
                    f"Removed Type       : "
                    f"{detection['vehicle_type']}"
                )

                print(
                    f"Removed Confidence : "
                    f"{detection['confidence']:.2f}"
                )

                print(
                    f"Kept Type          : "
                    f"{accepted['vehicle_type']}"
                )

                print(
                    f"Kept Confidence    : "
                    f"{accepted['confidence']:.2f}"
                )

                print(
                    f"IoU                 : "
                    f"{iou:.2f}"
                )

                break

        if not duplicate:

            filtered_detections.append(
                detection
            )

    return filtered_detections


def run_ocr(
    reader,
    plate_image
):

    versions = []

    versions.append(
        (
            "ORIGINAL",
            plate_image
        )
    )

    enlarged = cv2.resize(
        plate_image,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC
    )

    versions.append(
        (
            "ENLARGED COLOR",
            enlarged
        )
    )

    gray = cv2.cvtColor(
        enlarged,
        cv2.COLOR_BGR2GRAY
    )

    versions.append(
        (
            "GRAYSCALE",
            gray
        )
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(
        gray
    )

    versions.append(
        (
            "CLAHE",
            enhanced
        )
    )

    _, otsu = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY
        +
        cv2.THRESH_OTSU
    )

    versions.append(
        (
            "OTSU",
            otsu
        )
    )

    adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7
    )

    versions.append(
        (
            "ADAPTIVE",
            adaptive
        )
    )

    valid_candidates = []

    print(
        "\n--------------------------------"
    )

    print(
        "OCR CANDIDATES"
    )

    print(
        "--------------------------------"
    )

    for method_name, processed_image in versions:

        ocr_results = reader.readtext(
            processed_image,
            detail=1,
            paragraph=False,
            decoder="beamsearch",
            beamWidth=10,
            text_threshold=0.4,
            low_text=0.3,
            link_threshold=0.3,
            allowlist=(
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789"
            )
        )

        if not ocr_results:

            print(
                f"{method_name:<15} : "
                f"NO TEXT DETECTED"
            )

            continue

        for detection in ocr_results:

            bbox, text, confidence = detection

            cleaned = clean_text(
                text
            )

            print(
                f"\n{method_name}"
            )

            print(
                f"Raw        : "
                f"{text}"
            )

            print(
                f"Cleaned    : "
                f"{cleaned}"
            )

            print(
                f"Confidence : "
                f"{confidence:.2f}"
            )

            generated_candidates = (
                generate_plate_candidates(
                    cleaned
                )
            )

            method_valid_candidates = set()

            for candidate in generated_candidates:

                corrected = correct_ocr_plate(
                    candidate
                )

                if is_valid_indian_plate(
                    corrected
                ):

                    method_valid_candidates.add(
                        corrected
                    )

            if not method_valid_candidates:

                print(
                    "Valid Candidate : NONE"
                )

                continue

            for corrected in sorted(
                method_valid_candidates
            ):

                print(
                    f"Valid Candidate : "
                    f"{corrected}"
                )

                valid_candidates.append(
                    {
                        "plate": corrected,
                        "confidence":
                            float(
                                confidence
                            ),
                        "method":
                            method_name,
                        "raw_text":
                            cleaned
                    }
                )

    print(
        "\n--------------------------------"
    )

    if not valid_candidates:

        print(
            "No valid Indian plate candidate found."
        )

        return None

    plate_groups = {}

    for candidate in valid_candidates:

        plate = candidate[
            "plate"
        ]

        if plate not in plate_groups:

            plate_groups[
                plate
            ] = {
                "plate":
                    plate,
                "methods":
                    set(),
                "confidence_sum":
                    0.0,
                "confidence_count":
                    0,
                "best_confidence":
                    0.0,
                "best_method":
                    None
            }

        plate_groups[
            plate
        ][
            "methods"
        ].add(
            candidate[
                "method"
            ]
        )

        plate_groups[
            plate
        ][
            "confidence_sum"
        ] += candidate[
            "confidence"
        ]

        plate_groups[
            plate
        ][
            "confidence_count"
        ] += 1

        if (
            candidate[
                "confidence"
            ]
            >
            plate_groups[
                plate
            ][
                "best_confidence"
            ]
        ):

            plate_groups[
                plate
            ][
                "best_confidence"
            ] = candidate[
                "confidence"
            ]

            plate_groups[
                plate
            ][
                "best_method"
            ] = candidate[
                "method"
            ]

    ranked_candidates = []

    for plate, data in plate_groups.items():

        average_confidence = (
            data[
                "confidence_sum"
            ]
            /
            data[
                "confidence_count"
            ]
        )

        method_votes = len(
            data[
                "methods"
            ]
        )

        score = (
            method_votes * 2
            +
            data[
                "best_confidence"
            ]
            +
            average_confidence
        )

        ranked_candidates.append(
            {
                "plate":
                    plate,
                "votes":
                    method_votes,
                "average_confidence":
                    average_confidence,
                "best_confidence":
                    data[
                        "best_confidence"
                    ],
                "method":
                    data[
                        "best_method"
                    ],
                "score":
                    score
            }
        )

    ranked_candidates.sort(
        key=lambda x: (
            x["votes"],
            x["best_confidence"],
            x["average_confidence"]
        ),
        reverse=True
    )

    print(
        "VALID PLATE RANKING"
    )

    print(
        "--------------------------------"
    )

    for candidate in ranked_candidates:

        print(
            f"{candidate['plate']} | "
            f"Votes={candidate['votes']} | "
            f"AvgConf="
            f"{candidate['average_confidence']:.2f} | "
            f"BestConf="
            f"{candidate['best_confidence']:.2f} | "
            f"Method="
            f"{candidate['method']}"
        )

    best = ranked_candidates[
        0
    ]

    print(
        "\nBest OCR Candidate : "
        f"{best['plate']}"
    )

    print(
        "Candidate Votes    : "
        f"{best['votes']}"
    )

    print(
        "OCR Confidence     : "
        f"{best['best_confidence']:.2f}"
    )

    print(
        "OCR Method         : "
        f"{best['method']}"
    )

    return {
        "plate":
            best[
                "plate"
            ],
        "confidence":
            best[
                "best_confidence"
            ],
        "method":
            best[
                "method"
            ],
        "votes":
            best[
                "votes"
            ]
    }


def verify_vehicle(
    plate_number
):

    try:

        resident = find_resident_by_plate(
            plate_number
        )

    except Exception as error:

        return {
            "category":
                "SYSTEM_ERROR",
            "access":
                "DENIED",
            "message":
                str(error)
        }

    if resident:

        return {
            "category":
                "RESIDENT",
            "access":
                "ALLOWED",
            "resident_id":
                resident[
                    "resident_id"
                ],
            "vehicle_id":
                resident[
                    "vehicle_id"
                ],
            "owner_name":
                resident[
                    "resident_name"
                ],
            "flat_number":
                resident[
                    "flat_number"
                ],
            "phone_number":
                resident[
                    "phone_number"
                ],
            "registered_vehicle_type":
                resident[
                    "vehicle_type"
                ],
            "vehicle_model":
                resident[
                    "vehicle_model"
                ],
            "vehicle_color":
                resident[
                    "vehicle_color"
                ]
        }

    return {
        "category":
            "GUEST",
        "access":
            "PENDING",
        "verification":
            "REQUIRED"
    }


def process_guest_verification(
    plate_number
):

    print(
        "\n================================"
    )

    print(
        "GUEST VERIFICATION"
    )

    print(
        "================================"
    )

    print(
        f"Detected Plate : "
        f"{plate_number}"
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

    if not guest_name:

        print(
            "Guest name is required."
        )

        return {
            "category":
                "UNAUTHORIZED",
            "access":
                "DENIED",
            "status":
                "INVALID_GUEST_DETAILS"
        }

    if not visiting_flat:

        print(
            "Visiting flat is required."
        )

        return {
            "category":
                "UNAUTHORIZED",
            "access":
                "DENIED",
            "status":
                "INVALID_FLAT"
        }

    try:

        resident = find_resident_by_flat(
            visiting_flat
        )

    except Exception as error:

        return {
            "category":
                "SYSTEM_ERROR",
            "access":
                "DENIED",
            "message":
                str(error)
        }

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
            "category":
                "UNAUTHORIZED",
            "access":
                "DENIED",
            "status":
                "INVALID_FLAT"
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

    try:

        guest_request_id = create_guest_request(
            plate_number=plate_number,
            guest_name=guest_name,
            guest_phone=guest_phone,
            visiting_flat=visiting_flat,
            resident_id=resident[
                "resident_id"
            ]
        )

    except Exception as error:

        return {
            "category":
                "SYSTEM_ERROR",
            "access":
                "DENIED",
            "message":
                str(error)
        }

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

        try:

            update_guest_request_status(
                guest_request_id,
                "APPROVED",
                "Approved by resident"
            )

        except Exception as error:

            return {
                "category":
                    "SYSTEM_ERROR",
                "access":
                    "DENIED",
                "message":
                    str(error)
            }

        return {
            "category":
                "GUEST",
            "access":
                "ALLOWED",
            "status":
                "APPROVED",
            "guest_request_id":
                guest_request_id,
            "guest_name":
                guest_name,
            "guest_phone":
                guest_phone,
            "visiting_flat":
                visiting_flat,
            "host_name":
                resident[
                    "resident_name"
                ],
            "resident_id":
                resident[
                    "resident_id"
                ]
        }

    if approval == "REJECT":

        try:

            update_guest_request_status(
                guest_request_id,
                "REJECTED",
                "Rejected by resident"
            )

        except Exception as error:

            return {
                "category":
                    "SYSTEM_ERROR",
                "access":
                    "DENIED",
                "message":
                    str(error)
            }

        return {
            "category":
                "UNAUTHORIZED",
            "access":
                "DENIED",
            "status":
                "REJECTED",
            "guest_request_id":
                guest_request_id
        }

    return {
        "category":
            "GUEST",
        "access":
            "PENDING",
        "status":
            "PENDING",
        "guest_request_id":
            guest_request_id,
        "guest_name":
            guest_name,
        "guest_phone":
            guest_phone,
        "visiting_flat":
            visiting_flat,
        "host_name":
            resident[
                "resident_name"
            ]
    }


def process_parking_entry(
    plate_number,
    vehicle_type,
    category,
    vehicle_confidence,
    plate_confidence,
    ocr_confidence
):

    print(
        "\n================================"
    )

    print(
        "SMART PARKING ENTRY"
    )

    print(
        "================================"
    )

    try:

        active_record = get_active_parking_record(
            plate_number
        )

    except Exception as error:

        print(
            f"Parking Database Error : "
            f"{error}"
        )

        return {
            "success": False,
            "reason": "DATABASE_ERROR",
            "message": str(error)
        }

    if active_record:

        print(
            "Parking Status : VEHICLE ALREADY INSIDE"
        )

        print(
            f"Current Slot   : "
            f"{active_record['slot_number']}"
        )

        print(
            f"Entry Time     : "
            f"{active_record['entry_time']}"
        )

        print(
            "No new parking record created."
        )

        return {
            "success": False,
            "reason": "ALREADY_INSIDE",
            "slot_number":
                active_record[
                    "slot_number"
                ]
        }

    category = category.upper()

    if category == "RESIDENT":

        print(
            "Parking Type   : RESIDENT PERMANENT PARKING"
        )

        try:

            selected_slot = get_resident_parking_slot(
                plate_number
            )

        except Exception as error:

            print(
                f"Parking Database Error : "
                f"{error}"
            )

            return {
                "success": False,
                "reason": "DATABASE_ERROR",
                "message": str(error)
            }

        if not selected_slot:

            print(
                "Parking Status : RESIDENT SLOT NOT ASSIGNED"
            )

            print(
                f"Plate Number   : "
                f"{plate_number}"
            )

            return {
                "success": False,
                "reason": "RESIDENT_SLOT_NOT_ASSIGNED"
            }

        if selected_slot[
            "status"
        ] != "AVAILABLE":

            print(
                "Parking Status : RESIDENT SLOT OCCUPIED"
            )

            print(
                f"Assigned Slot  : "
                f"{selected_slot['slot_number']}"
            )

            return {
                "success": False,
                "reason": "RESIDENT_SLOT_NOT_AVAILABLE",
                "slot_number":
                    selected_slot[
                        "slot_number"
                    ]
            }

        print(
            f"Permanent Slot : "
            f"{selected_slot['slot_number']}"
        )

    elif category == "GUEST":

        print(
            "Parking Type   : GUEST PARKING"
        )

        try:

            selected_slot = (
                get_available_guest_parking_slot(
                    vehicle_type
                )
            )

        except Exception as error:

            print(
                f"Parking Database Error : "
                f"{error}"
            )

            return {
                "success": False,
                "reason": "DATABASE_ERROR",
                "message": str(error)
            }

        if not selected_slot:

            print(
                "Parking Status : NO AVAILABLE GUEST SLOT"
            )

            print(
                f"Vehicle Type   : "
                f"{vehicle_type.upper()}"
            )

            return {
                "success": False,
                "reason": "NO_AVAILABLE_GUEST_SLOT"
            }

        print(
            f"Guest Slot     : "
            f"{selected_slot['slot_number']}"
        )

    else:

        print(
            f"Parking Status : "
            f"INVALID CATEGORY ({category})"
        )

        return {
            "success": False,
            "reason": "INVALID_VEHICLE_CATEGORY"
        }

    selected_slot_id = (
        selected_slot.get("slot_id")
        or
        selected_slot.get("parking_slot_id")
    )

    if not selected_slot_id:

        print(
            "Parking Status : SLOT ID NOT FOUND"
        )

        return {
            "success": False,
            "reason": "SLOT_ID_NOT_FOUND"
        }

    try:

        parking_result = create_parking_entry(
            plate_number=plate_number,
            vehicle_type=vehicle_type,
            category=category,
            slot_id=selected_slot_id,
            vehicle_confidence=
                vehicle_confidence,
            plate_confidence=
                plate_confidence,
            ocr_confidence=
                ocr_confidence
        )

    except Exception as error:

        print(
            f"Parking Database Error : "
            f"{error}"
        )

        return {
            "success": False,
            "reason": "DATABASE_ERROR",
            "message": str(error)
        }

    if parking_result[
        "success"
    ]:

        print(
            "Parking Status : ENTRY RECORDED"
        )

        print(
            f"Plate Number   : "
            f"{plate_number}"
        )

        print(
            f"Category       : "
            f"{category}"
        )

        print(
            f"Allocated Slot : "
            f"{selected_slot['slot_number']}"
        )

        print(
            f"Slot Category  : "
            f"{selected_slot['slot_category']}"
        )

        print(
            f"Parking Record : "
            f"{parking_result['parking_record_id']}"
        )

        return {
            "success": True,
            "parking_record_id":
                parking_result[
                    "parking_record_id"
                ],
            "slot_id":
                selected_slot_id,
            "slot_number":
                selected_slot[
                    "slot_number"
                ],
            "slot_category":
                selected_slot[
                    "slot_category"
                ]
        }

    reason = parking_result.get(
        "reason",
        "UNKNOWN_ERROR"
    )

    print(
        f"Parking Status : FAILED ({reason})"
    )

    return parking_result


def process_parking_exit(
    plate_number
):

    print(
        "\n================================"
    )

    print(
        "SMART PARKING EXIT"
    )

    print(
        "================================"
    )

    try:

        active_record = get_active_parking_record(
            plate_number
        )

    except Exception as error:

        print(
            f"Parking Database Error : "
            f"{error}"
        )

        return {
            "success": False,
            "reason": "DATABASE_ERROR",
            "message": str(error)
        }

    if not active_record:

        print(
            "Exit Status      : NO ACTIVE PARKING RECORD"
        )

        print(
            f"Plate Number     : "
            f"{plate_number}"
        )

        print(
            "Action Required  : MANUAL SECURITY CHECK"
        )

        return {
            "success": False,
            "reason": "NO_ACTIVE_RECORD"
        }

    print(
        f"Plate Number     : "
        f"{active_record['plate_number']}"
    )

    print(
        f"Category         : "
        f"{active_record['category']}"
    )

    print(
        f"Parking Slot     : "
        f"{active_record['slot_number']}"
    )

    print(
        f"Entry Time       : "
        f"{active_record['entry_time']}"
    )

    try:

        exit_result = close_parking_record(
            parking_record_id=
                active_record[
                    "parking_record_id"
                ],
            slot_id=
                active_record[
                    "slot_id"
                ]
        )

    except Exception as error:

        print(
            f"Parking Database Error : "
            f"{error}"
        )

        return {
            "success": False,
            "reason": "DATABASE_ERROR",
            "message": str(error)
        }

    if not exit_result.get(
        "success"
    ):

        reason = exit_result.get(
            "reason",
            "UNKNOWN_ERROR"
        )

        print(
            f"Exit Status      : FAILED ({reason})"
        )

        return exit_result

    print(
        "\nExit Status      : EXIT RECORDED"
    )

    print(
        f"Parking Record   : "
        f"{exit_result['parking_record_id']}"
    )

    print(
        f"Entry Time       : "
        f"{exit_result['entry_time']}"
    )

    print(
        f"Exit Time        : "
        f"{exit_result['exit_time']}"
    )

    print(
        f"Duration Seconds : "
        f"{exit_result['duration_seconds']}"
    )

    print(
        f"Duration Minutes : "
        f"{exit_result['duration_minutes']}"
    )

    print(
        f"Released Slot    : "
        f"{active_record['slot_number']}"
    )

    print(
        "Slot Status      : AVAILABLE"
    )

    return {
        "success": True,
        "parking_record_id":
            exit_result[
                "parking_record_id"
            ],
        "slot_id":
            active_record[
                "slot_id"
            ],
        "slot_number":
            active_record[
                "slot_number"
            ],
        "category":
            active_record[
                "category"
            ],
        "entry_time":
            exit_result[
                "entry_time"
            ],
        "exit_time":
            exit_result[
                "exit_time"
            ],
        "duration_seconds":
            exit_result[
                "duration_seconds"
            ],
        "duration_minutes":
            exit_result[
                "duration_minutes"
            ]
    }


CAMERA_MODE = CAMERA_MODE.strip().upper()

if CAMERA_MODE not in (
    "ENTRY",
    "EXIT"
):

    print(
        "ERROR: CAMERA_MODE must be ENTRY or EXIT."
    )

    exit()


if not os.path.exists(
    VEHICLE_MODEL_PATH
):

    print(
        "ERROR: Vehicle detection model not found."
    )

    print(
        VEHICLE_MODEL_PATH
    )

    exit()


if not os.path.exists(
    PLATE_MODEL_PATH
):

    print(
        "ERROR: License plate model not found."
    )

    print(
        PLATE_MODEL_PATH
    )

    exit()


if not os.path.exists(
    IMAGE_PATH
):

    print(
        f"ERROR: Input image not found: "
        f"{IMAGE_PATH}"
    )

    exit()


print(
    "\n================================"
)

print(
    "AI VEHICLE SECURITY SYSTEM"
)

print(
    "================================"
)

print(
    f"Camera Mode : "
    f"{CAMERA_MODE}"
)

print(
    f"Input Image : "
    f"{IMAGE_PATH}"
)

print(
    "================================"
)


print(
    "\nLoading vehicle detection model..."
)

vehicle_model = YOLO(
    VEHICLE_MODEL_PATH
)


print(
    "Loading license plate model..."
)

plate_model = YOLO(
    PLATE_MODEL_PATH
)


print(
    "Loading EasyOCR..."
)

ocr_reader = easyocr.Reader(
    ['en'],
    gpu=False
)


print(
    "All AI models loaded successfully."
)


image = cv2.imread(
    IMAGE_PATH
)


if image is None:

    print(
        f"ERROR: Unable to read input image: "
        f"{IMAGE_PATH}"
    )

    exit()


output_image = image.copy()


print(
    "\nRunning vehicle detection..."
)


vehicle_results = vehicle_model(
    image,
    conf=VEHICLE_CONFIDENCE_THRESHOLD
)


raw_vehicle_detections = []


for result in vehicle_results:

    for box in result.boxes:

        class_id = int(
            box.cls[0]
        )

        if class_id not in VEHICLE_CLASSES:

            continue

        vehicle_type = VEHICLE_CLASSES[
            class_id
        ]

        vehicle_confidence = float(
            box.conf[0]
        )

        vx1, vy1, vx2, vy2 = map(
            int,
            box.xyxy[0]
        )

        raw_vehicle_detections.append(
            {
                "class_id":
                    class_id,
                "vehicle_type":
                    vehicle_type,
                "confidence":
                    vehicle_confidence,
                "box": (
                    vx1,
                    vy1,
                    vx2,
                    vy2
                )
            }
        )


print(
    "\n--------------------------------"
)

print(
    f"Raw Vehicle Detections : "
    f"{len(raw_vehicle_detections)}"
)

print(
    "--------------------------------"
)


vehicle_detections = remove_duplicate_vehicles(
    raw_vehicle_detections,
    DUPLICATE_IOU_THRESHOLD
)


print(
    "\n--------------------------------"
)

print(
    f"Vehicles After Duplicate Filter : "
    f"{len(vehicle_detections)}"
)

print(
    "--------------------------------"
)


vehicle_count = 0
successful_anpr = 0

resident_count = 0
guest_count = 0
unauthorized_count = 0
unverified_count = 0
system_error_count = 0

parking_allocated_count = 0
parking_full_count = 0
already_inside_count = 0
parking_error_count = 0

exit_success_count = 0
no_active_record_count = 0


for vehicle in vehicle_detections:

    vehicle_count += 1

    vehicle_type = vehicle[
        "vehicle_type"
    ]

    vehicle_confidence = vehicle[
        "confidence"
    ]

    vx1, vy1, vx2, vy2 = vehicle[
        "box"
    ]

    print(
        "\n================================"
    )

    print(
        f"VEHICLE #{vehicle_count}"
    )

    print(
        "================================"
    )

    print(
        f"Vehicle Type       : "
        f"{vehicle_type}"
    )

    print(
        f"Vehicle Confidence : "
        f"{vehicle_confidence:.2f}"
    )


    vehicle_crop = image[
        max(
            0,
            vy1
        ):
        min(
            image.shape[0],
            vy2
        ),

        max(
            0,
            vx1
        ):
        min(
            image.shape[1],
            vx2
        )
    ]


    if vehicle_crop.size == 0:

        print(
            "Invalid vehicle crop."
        )

        unverified_count += 1

        continue


    plate_results = plate_model(
        vehicle_crop,
        verbose=False,
        conf=PLATE_CONFIDENCE_THRESHOLD
    )


    best_plate_box = None
    best_plate_confidence = 0.0


    for plate_result in plate_results:

        for plate_box in plate_result.boxes:

            plate_confidence = float(
                plate_box.conf[0]
            )

            if (
                plate_confidence
                >
                best_plate_confidence
            ):

                best_plate_confidence = (
                    plate_confidence
                )

                best_plate_box = (
                    plate_box
                )


    if best_plate_box is None:

        unverified_count += 1

        print(
            "Plate Number       : NOT DETECTED"
        )

        print(
            "Category           : UNVERIFIED"
        )

        print(
            "Access             : DENIED / MANUAL CHECK"
        )

        if CAMERA_MODE == "ENTRY":

            print(
                "Parking            : NOT ALLOCATED"
            )

        else:

            print(
                "Exit               : NOT PROCESSED"
            )

        cv2.rectangle(
            output_image,
            (
                vx1,
                vy1
            ),
            (
                vx2,
                vy2
            ),
            (
                0,
                0,
                255
            ),
            3
        )

        label = (
            f"{vehicle_type.upper()} | "
            f"UNVERIFIED"
        )

        cv2.putText(
            output_image,
            label,
            (
                vx1,
                max(
                    25,
                    vy1 - 10
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (
                0,
                0,
                255
            ),
            2
        )

        continue


    print(
        f"Plate Confidence   : "
        f"{best_plate_confidence:.2f}"
    )


    px1, py1, px2, py2 = map(
        int,
        best_plate_box.xyxy[0]
    )


    padding_x = 8
    padding_y = 8


    crop_x1 = max(
        0,
        px1 - padding_x
    )

    crop_y1 = max(
        0,
        py1 - padding_y
    )

    crop_x2 = min(
        vehicle_crop.shape[1],
        px2 + padding_x
    )

    crop_y2 = min(
        vehicle_crop.shape[0],
        py2 + padding_y
    )


    plate_crop = vehicle_crop[
        crop_y1:
        crop_y2,

        crop_x1:
        crop_x2
    ]


    if plate_crop.size == 0:

        print(
            "Plate crop is empty."
        )

        unverified_count += 1

        continue


    plate_crop_path = (
        f"vehicle_{vehicle_count}_plate.jpg"
    )


    cv2.imwrite(
        plate_crop_path,
        plate_crop
    )


    best_ocr = run_ocr(
        ocr_reader,
        plate_crop
    )


    if best_ocr is None:

        unverified_count += 1

        print(
            "Plate Number       : "
            "OCR FAILED / INVALID FORMAT"
        )

        print(
            "Category           : UNVERIFIED"
        )

        print(
            "Access             : "
            "DENIED / MANUAL CHECK"
        )

        if CAMERA_MODE == "ENTRY":

            print(
                "Parking            : NOT ALLOCATED"
            )

        else:

            print(
                "Exit               : NOT PROCESSED"
            )

        cv2.rectangle(
            output_image,
            (
                vx1,
                vy1
            ),
            (
                vx2,
                vy2
            ),
            (
                0,
                0,
                255
            ),
            3
        )

        label = (
            f"{vehicle_type.upper()} | "
            f"UNVERIFIED"
        )

        cv2.putText(
            output_image,
            label,
            (
                vx1,
                max(
                    25,
                    vy1 - 10
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (
                0,
                0,
                255
            ),
            2
        )

        continue


    successful_anpr += 1


    plate_number = best_ocr[
        "plate"
    ]

    ocr_confidence = best_ocr[
        "confidence"
    ]

    ocr_method = best_ocr[
        "method"
    ]

    candidate_votes = best_ocr[
        "votes"
    ]


    print(
        f"Plate Number       : "
        f"{plate_number}"
    )

    print(
        f"OCR Confidence     : "
        f"{ocr_confidence:.2f}"
    )

    print(
        f"OCR Method         : "
        f"{ocr_method}"
    )

    print(
        f"OCR Candidate Votes: "
        f"{candidate_votes}"
    )


    global_px1 = (
        vx1
        +
        px1
    )

    global_py1 = (
        vy1
        +
        py1
    )

    global_px2 = (
        vx1
        +
        px2
    )

    global_py2 = (
        vy1
        +
        py2
    )


    if CAMERA_MODE == "ENTRY":

        try:

            active_record = get_active_parking_record(
                plate_number
            )

        except Exception as error:

            print(
                f"Parking Database Error : "
                f"{error}"
            )

            parking_error_count += 1
            system_error_count += 1

            cv2.rectangle(
                output_image,
                (
                    vx1,
                    vy1
                ),
                (
                    vx2,
                    vy2
                ),
                (
                    0,
                    0,
                    255
                ),
                3
            )

            label = (
                f"{vehicle_type.upper()} | "
                f"{plate_number} | "
                f"SYSTEM ERROR"
            )

            cv2.putText(
                output_image,
                label,
                (
                    vx1,
                    max(
                        25,
                        vy1 - 10
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (
                    0,
                    0,
                    255
                ),
                2
            )

            continue

        if active_record:

            print(
                "\n================================"
            )

            print(
                "ENTRY CHECK"
            )

            print(
                "================================"
            )

            print(
                "Parking Status : VEHICLE ALREADY INSIDE"
            )

            print(
                f"Plate Number   : "
                f"{plate_number}"
            )

            print(
                f"Current Slot   : "
                f"{active_record['slot_number']}"
            )

            print(
                f"Entry Time     : "
                f"{active_record['entry_time']}"
            )

            print(
                "Guest/Resident verification skipped."
            )

            print(
                "No new guest request created."
            )

            print(
                "No new parking record created."
            )

            already_inside_count += 1

            cv2.rectangle(
                output_image,
                (
                    vx1,
                    vy1
                ),
                (
                    vx2,
                    vy2
                ),
                (
                    0,
                    255,
                    255
                ),
                3
            )

            cv2.rectangle(
                output_image,
                (
                    global_px1,
                    global_py1
                ),
                (
                    global_px2,
                    global_py2
                ),
                (
                    255,
                    0,
                    0
                ),
                2
            )

            label = (
                f"{vehicle_type.upper()} | "
                f"{plate_number} | "
                f"ALREADY INSIDE | "
                f"{active_record['slot_number']}"
            )

            cv2.putText(
                output_image,
                label,
                (
                    vx1,
                    max(
                        25,
                        vy1 - 10
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (
                    0,
                    255,
                    255
                ),
                2
            )

            continue


    if CAMERA_MODE == "EXIT":

        exit_result = process_parking_exit(
            plate_number
        )

        if exit_result.get(
            "success"
        ):

            exit_success_count += 1

            category = exit_result[
                "category"
            ]

            released_slot = exit_result[
                "slot_number"
            ]

            box_color = (
                0,
                255,
                0
            )

            label = (
                f"{vehicle_type.upper()} | "
                f"{plate_number} | "
                f"EXITED | "
                f"{released_slot}"
            )

        else:

            exit_reason = exit_result.get(
                "reason"
            )

            if (
                exit_reason
                ==
                "NO_ACTIVE_RECORD"
            ):

                no_active_record_count += 1

            elif (
                exit_reason
                ==
                "DATABASE_ERROR"
            ):

                parking_error_count += 1
                system_error_count += 1

            box_color = (
                0,
                0,
                255
            )

            label = (
                f"{vehicle_type.upper()} | "
                f"{plate_number} | "
                f"EXIT CHECK"
            )


        cv2.rectangle(
            output_image,
            (
                vx1,
                vy1
            ),
            (
                vx2,
                vy2
            ),
            box_color,
            3
        )


        cv2.rectangle(
            output_image,
            (
                global_px1,
                global_py1
            ),
            (
                global_px2,
                global_py2
            ),
            (
                255,
                0,
                0
            ),
            2
        )


        cv2.putText(
            output_image,
            label,
            (
                vx1,
                max(
                    25,
                    vy1 - 10
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            box_color,
            2
        )

        continue


    verification = verify_vehicle(
        plate_number
    )


    if (
        verification[
            "category"
        ]
        ==
        "GUEST"
    ):

        verification = process_guest_verification(
            plate_number
        )


    category = verification[
        "category"
    ]

    access = verification[
        "access"
    ]


    print(
        "\n================================"
    )

    print(
        "VEHICLE VERIFICATION"
    )

    print(
        "================================"
    )

    print(
        f"Plate Number : "
        f"{plate_number}"
    )

    print(
        f"Vehicle Type : "
        f"{vehicle_type}"
    )

    print(
        f"Category     : "
        f"{category}"
    )

    print(
        f"Access       : "
        f"{access}"
    )


    if category == "RESIDENT":

        resident_count += 1

        print(
            f"Resident ID  : "
            f"{verification['resident_id']}"
        )

        print(
            f"Owner Name   : "
            f"{verification['owner_name']}"
        )

        print(
            f"Flat Number  : "
            f"{verification['flat_number']}"
        )

        print(
            f"Phone Number : "
            f"{verification['phone_number']}"
        )

        if verification[
            "registered_vehicle_type"
        ]:

            print(
                f"Registered Vehicle Type : "
                f"{verification['registered_vehicle_type']}"
            )

        if verification[
            "vehicle_model"
        ]:

            print(
                f"Vehicle Model : "
                f"{verification['vehicle_model']}"
            )

        if verification[
            "vehicle_color"
        ]:

            print(
                f"Vehicle Color : "
                f"{verification['vehicle_color']}"
            )


    elif category == "GUEST":

        guest_count += 1

        print(
            f"Guest Name    : "
            f"{verification.get('guest_name', 'N/A')}"
        )

        print(
            f"Guest Phone   : "
            f"{verification.get('guest_phone', 'N/A')}"
        )

        print(
            f"Visiting Flat : "
            f"{verification.get('visiting_flat', 'N/A')}"
        )

        print(
            f"Host Name     : "
            f"{verification.get('host_name', 'N/A')}"
        )

        print(
            f"Status        : "
            f"{verification.get('status', 'PENDING')}"
        )


    elif category == "UNAUTHORIZED":

        unauthorized_count += 1

        print(
            f"Status        : "
            f"{verification.get('status', 'DENIED')}"
        )

        print(
            "Warning       : "
            "Vehicle access denied."
        )


    elif category == "SYSTEM_ERROR":

        system_error_count += 1

        print(
            f"Error         : "
            f"{verification.get('message', 'Unknown error')}"
        )


    print(
        "================================"
    )


    parking_result = None
    allocated_slot_number = None


    if (
        access == "ALLOWED"
        and
        category in (
            "RESIDENT",
            "GUEST"
        )
    ):

        parking_result = process_parking_entry(
            plate_number=plate_number,
            vehicle_type=vehicle_type,
            category=category,
            vehicle_confidence=
                vehicle_confidence,
            plate_confidence=
                best_plate_confidence,
            ocr_confidence=
                ocr_confidence
        )

        if parking_result.get(
            "success"
        ):

            parking_allocated_count += 1

            allocated_slot_number = (
                parking_result[
                    "slot_number"
                ]
            )

        else:

            parking_reason = (
                parking_result.get(
                    "reason"
                )
            )

            if parking_reason in (
                "NO_AVAILABLE_SLOT",
                "NO_AVAILABLE_GUEST_SLOT",
                "RESIDENT_SLOT_NOT_AVAILABLE"
            ):

                parking_full_count += 1

            elif (
                parking_reason
                ==
                "ALREADY_INSIDE"
            ):

                already_inside_count += 1

            elif (
                parking_reason
                ==
                "DATABASE_ERROR"
            ):

                parking_error_count += 1

    else:

        print(
            "\nParking Allocation : NOT ALLOWED"
        )


    if access == "ALLOWED":

        box_color = (
            0,
            255,
            0
        )

    elif access == "PENDING":

        box_color = (
            0,
            255,
            255
        )

    else:

        box_color = (
            0,
            0,
            255
        )


    cv2.rectangle(
        output_image,
        (
            vx1,
            vy1
        ),
        (
            vx2,
            vy2
        ),
        box_color,
        3
    )


    cv2.rectangle(
        output_image,
        (
            global_px1,
            global_py1
        ),
        (
            global_px2,
            global_py2
        ),
        (
            255,
            0,
            0
        ),
        2
    )


    if allocated_slot_number:

        label = (
            f"{vehicle_type.upper()} | "
            f"{plate_number} | "
            f"{category} | "
            f"{allocated_slot_number}"
        )

    else:

        label = (
            f"{vehicle_type.upper()} | "
            f"{plate_number} | "
            f"{category}"
        )


    cv2.putText(
        output_image,
        label,
        (
            vx1,
            max(
                25,
                vy1 - 10
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        box_color,
        2
    )


failed_anpr = (
    vehicle_count
    -
    successful_anpr
)


print(
    "\n================================"
)

print(
    "FINAL PIPELINE RESULT"
)

print(
    "================================"
)

print(
    f"Camera Mode                : "
    f"{CAMERA_MODE}"
)

print(
    f"Raw Vehicle Detections     : "
    f"{len(raw_vehicle_detections)}"
)

print(
    f"After Duplicate Filtering  : "
    f"{len(vehicle_detections)}"
)

print(
    f"Total Vehicles Detected    : "
    f"{vehicle_count}"
)

print(
    f"Successful ANPR            : "
    f"{successful_anpr}"
)

print(
    f"Failed / Unverified ANPR   : "
    f"{failed_anpr}"
)

print(
    f"Unverified Vehicles        : "
    f"{unverified_count}"
)

print(
    f"System Errors              : "
    f"{system_error_count}"
)


if CAMERA_MODE == "ENTRY":

    print(
        f"Resident Vehicles          : "
        f"{resident_count}"
    )

    print(
        f"Guest Vehicles             : "
        f"{guest_count}"
    )

    print(
        f"Unauthorized Vehicles      : "
        f"{unauthorized_count}"
    )

    print(
        "\n--------------------------------"
    )

    print(
        "SMART PARKING ENTRY RESULT"
    )

    print(
        "--------------------------------"
    )

    print(
        f"Parking Slots Allocated    : "
        f"{parking_allocated_count}"
    )

    print(
        f"No Available Slot          : "
        f"{parking_full_count}"
    )

    print(
        f"Vehicles Already Inside    : "
        f"{already_inside_count}"
    )

    print(
        f"Parking Database Errors    : "
        f"{parking_error_count}"
    )


else:

    print(
        "\n--------------------------------"
    )

    print(
        "SMART PARKING EXIT RESULT"
    )

    print(
        "--------------------------------"
    )

    print(
        f"Successful Exits           : "
        f"{exit_success_count}"
    )

    print(
        f"No Active Parking Record   : "
        f"{no_active_record_count}"
    )

    print(
        f"Parking Database Errors    : "
        f"{parking_error_count}"
    )


cv2.imwrite(
    OUTPUT_PATH,
    output_image
)


print(
    f"\nOutput saved as: "
    f"{OUTPUT_PATH}"
)


cv2.imshow(
    f"AI Vehicle Security System - {CAMERA_MODE}",
    output_image
)


cv2.waitKey(0)

cv2.destroyAllWindows()