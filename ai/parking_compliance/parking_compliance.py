from ultralytics import YOLO
import cv2
import numpy as np
import easyocr
import sys
import os
import re
from collections import Counter

from parking_slots import PARKING_SLOTS

sys.path.append(
    os.path.abspath("../final_pipeline")
)

from database import (
    get_assigned_slot_for_plate,
    create_parking_violation,
    get_connection
)


SEGMENTATION_MODEL_PATH = "yolo11n-seg.pt"
PLATE_MODEL_PATH = "../plate_detection/license-plate-finetune-v1n.pt"

IMAGE_PATH = "parkingMH11.png"
OUTPUT_PATH = "outputs/parking_compliance_output.jpg"


VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


MIN_VEHICLE_CONFIDENCE = 0.20
DUPLICATE_IOU_THRESHOLD = 0.50
MIN_PLATE_CONFIDENCE = 0.20

MIN_OCR_CONFIDENCE = 0.60
MIN_OCR_VOTES = 2

MAX_ACTIVE_PLATE_EDIT_DISTANCE = 3
MIN_ACTIVE_PLATE_SIMILARITY = 0.65
MIN_ACTIVE_MATCH_MARGIN = 0.10

VEHICLE_CROP_SCALES = (1.0, 1.5, 2.0, 3.0)
PLATE_PADDING_RATIO = 0.18

ANPR_RECOVERY_SCALES = (2.0, 3.0, 4.0, 5.0)
ANPR_RECOVERY_MIN_PLATE_CONFIDENCE = 0.10

MIN_BOUNDARY_COVERAGE = 85.0
GROUND_FOOTPRINT_FRACTION = 0.35


INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR",
    "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH",
    "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ",
    "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TR", "TS",
    "UK", "UP", "WB"
}


def calculate_box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection_x1 = max(ax1, bx1)
    intersection_y1 = max(ay1, by1)
    intersection_x2 = min(ax2, bx2)
    intersection_y2 = min(ay2, by2)

    intersection_width = max(0.0, intersection_x2 - intersection_x1)
    intersection_height = max(0.0, intersection_y2 - intersection_y1)
    intersection_area = intersection_width * intersection_height

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def get_non_duplicate_vehicle_indices(result):
    candidates = []

    for box_index, box in enumerate(result.boxes):
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        if class_id not in VEHICLE_CLASSES:
            continue
        if confidence < MIN_VEHICLE_CONFIDENCE:
            continue

        x1, y1, x2, y2 = map(float, box.xyxy[0])
        candidates.append({
            "box_index": box_index,
            "confidence": confidence,
            "bbox": (x1, y1, x2, y2)
        })

    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    kept = []

    for candidate in candidates:
        duplicate = False
        for kept_candidate in kept:
            if calculate_box_iou(candidate["bbox"], kept_candidate["bbox"]) >= DUPLICATE_IOU_THRESHOLD:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)

    return {item["box_index"] for item in kept}


def point_inside_polygon(point, polygon):

    polygon_np = np.array(
        polygon,
        dtype=np.int32
    )

    result = cv2.pointPolygonTest(
        polygon_np,
        point,
        False
    )

    return result >= 0


def calculate_boundary_coverage(
    image_shape,
    vehicle_mask_polygon,
    slot_polygon
):

    if (
        vehicle_mask_polygon is None
        or len(vehicle_mask_polygon) < 3
    ):
        return None

    height, width = image_shape[:2]

    vehicle_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    slot_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    vehicle_polygon = np.array(
        vehicle_mask_polygon,
        dtype=np.int32
    )

    slot_polygon_np = np.array(
        slot_polygon,
        dtype=np.int32
    )

    cv2.fillPoly(
        vehicle_mask,
        [vehicle_polygon],
        255
    )

    cv2.fillPoly(
        slot_mask,
        [slot_polygon_np],
        255
    )

    ys, xs = np.where(
        vehicle_mask > 0
    )

    if len(ys) == 0:
        return None

    min_y = int(
        ys.min()
    )

    max_y = int(
        ys.max()
    )

    vehicle_height = max(
        1,
        max_y - min_y + 1
    )

    footprint_start_y = int(
        max_y
        - (
            vehicle_height
            * GROUND_FOOTPRINT_FRACTION
        )
    )

    footprint_start_y = max(
        0,
        min(
            footprint_start_y,
            height - 1
        )
    )

    ground_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    ground_mask[
        footprint_start_y:max_y + 1,
        :
    ] = vehicle_mask[
        footprint_start_y:max_y + 1,
        :
    ]

    ground_area = cv2.countNonZero(
        ground_mask
    )

    if ground_area == 0:
        return None

    intersection = cv2.bitwise_and(
        ground_mask,
        slot_mask
    )

    inside_area = cv2.countNonZero(
        intersection
    )

    coverage = (
        inside_area
        / ground_area
    ) * 100.0

    return round(
        float(coverage),
        2
    )

def clean_text(text):

    text = text.upper()

    text = re.sub(
        r"[^A-Z0-9]",
        "",
        text
    )

    return text


def is_valid_indian_plate(text):

    text = clean_text(text)

    bh_pattern = re.fullmatch(
        r"\d{2}BH\d{4}[A-Z]{1,2}",
        text
    )

    if bh_pattern:
        return True

    standard_pattern = re.fullmatch(
        r"([A-Z]{2})"
        r"(\d{1,2})"
        r"([A-Z]{1,3})"
        r"(\d{4})",
        text
    )

    if not standard_pattern:
        return False

    state_code = standard_pattern.group(1)

    return (
        state_code
        in INDIAN_STATE_CODES
    )


def correct_plate_text(text):

    text = clean_text(text)

    digit_corrections = {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "Z": "2",
        "S": "5",
        "G": "6",
        "B": "8"
    }

    letter_corrections = {
        "0": "O",
        "1": "I",
        "2": "Z",
        "5": "S",
        "6": "G",
        "8": "B"
    }

    candidates = {
        text
    }

    if len(text) >= 8:

        chars = list(text)

        for index in range(
            min(
                2,
                len(chars)
            )
        ):

            if (
                chars[index]
                in letter_corrections
            ):

                chars[index] = (
                    letter_corrections[
                        chars[index]
                    ]
                )

        for index in range(
            2,
            min(
                4,
                len(chars)
            )
        ):

            if (
                chars[index]
                in digit_corrections
            ):

                chars[index] = (
                    digit_corrections[
                        chars[index]
                    ]
                )

        for index in range(
            max(
                0,
                len(chars) - 4
            ),
            len(chars)
        ):

            if (
                chars[index]
                in digit_corrections
            ):

                chars[index] = (
                    digit_corrections[
                        chars[index]
                    ]
                )

        candidates.add(
            "".join(chars)
        )

    for candidate in candidates:

        if is_valid_indian_plate(
            candidate
        ):

            return candidate

    return text


def generate_plate_candidates(text):

    cleaned = clean_text(
        text
    )

    candidates = {
        cleaned,
        correct_plate_text(
            cleaned
        )
    }

    for start in range(
        len(cleaned)
    ):

        for length in range(
            8,
            11
        ):

            end = (
                start
                + length
            )

            if end > len(cleaned):
                continue

            part = cleaned[
                start:end
            ]

            candidates.add(
                part
            )

            candidates.add(
                correct_plate_text(
                    part
                )
            )

    return list(
        candidates
    )


def prepare_plate_images(
    plate_crop
):

    variants = []

    if (
        plate_crop is None
        or plate_crop.size == 0
    ):
        return variants

    variants.append(
        (
            "ORIGINAL",
            plate_crop
        )
    )

    enlarged = cv2.resize(
        plate_crop,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC
    )

    variants.append(
        (
            "ENLARGED_4X",
            enlarged
        )
    )

    denoised = cv2.bilateralFilter(
        enlarged,
        7,
        55,
        55
    )

    variants.append(
        (
            "DENOISED",
            denoised
        )
    )

    gaussian = cv2.GaussianBlur(
        denoised,
        (0, 0),
        1.2
    )

    sharpened = cv2.addWeighted(
        denoised,
        1.8,
        gaussian,
        -0.8,
        0
    )

    variants.append(
        (
            "SHARPENED",
            sharpened
        )
    )

    gray = cv2.cvtColor(
        sharpened,
        cv2.COLOR_BGR2GRAY
    )

    variants.append(
        (
            "GRAYSCALE",
            gray
        )
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    )

    clahe_image = clahe.apply(
        gray
    )

    variants.append(
        (
            "CLAHE",
            clahe_image
        )
    )

    _, otsu = cv2.threshold(
        clahe_image,
        0,
        255,
        cv2.THRESH_BINARY
        + cv2.THRESH_OTSU
    )

    variants.append(
        (
            "OTSU",
            otsu
        )
    )

    adaptive = cv2.adaptiveThreshold(
        clahe_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    variants.append(
        (
            "ADAPTIVE",
            adaptive
        )
    )

    inverted_otsu = cv2.bitwise_not(
        otsu
    )

    variants.append(
        (
            "INVERTED_OTSU",
            inverted_otsu
        )
    )

    return variants

def run_ocr(
    plate_crop,
    reader
):

    valid_results = []

    variants = prepare_plate_images(
        plate_crop
    )

    for (
        method_name,
        variant
    ) in variants:

        results = reader.readtext(
            variant,
            detail=1,
            paragraph=False
        )

        for result in results:

            if len(result) < 3:
                continue

            raw_text = result[1]

            confidence = float(
                result[2]
            )

            candidates = generate_plate_candidates(
                raw_text
            )

            for candidate in candidates:

                if is_valid_indian_plate(
                    candidate
                ):

                    valid_results.append(
                        {
                            "plate_number":
                                candidate,
                            "confidence":
                                confidence,
                            "method":
                                method_name
                        }
                    )

    if not valid_results:
        return None

    votes = Counter(
        item["plate_number"]
        for item in valid_results
    )

    best_plate, vote_count = (
        votes.most_common(1)[0]
    )

    matching_results = [
        item
        for item in valid_results
        if (
            item["plate_number"]
            == best_plate
        )
    ]

    best_result = max(
        matching_results,
        key=lambda item:
            item["confidence"]
    )

    return {
        "plate_number":
            best_plate,
        "ocr_confidence":
            best_result[
                "confidence"
            ],
        "ocr_method":
            best_result[
                "method"
            ],
        "ocr_votes":
            vote_count
    }


def enhance_vehicle_crop(
    vehicle_crop
):

    denoised = cv2.bilateralFilter(
        vehicle_crop,
        7,
        45,
        45
    )

    blurred = cv2.GaussianBlur(
        denoised,
        (0, 0),
        1.0
    )

    sharpened = cv2.addWeighted(
        denoised,
        1.6,
        blurred,
        -0.6,
        0
    )

    return sharpened


def detect_plate(
    vehicle_crop,
    plate_model,
    reader
):

    if (
        vehicle_crop is None
        or vehicle_crop.size == 0
    ):
        return None

    candidates = []

    base_height, base_width = (
        vehicle_crop.shape[:2]
    )

    for scale in VEHICLE_CROP_SCALES:

        if scale == 1.0:

            scaled_crop = (
                vehicle_crop.copy()
            )

        else:

            scaled_crop = cv2.resize(
                vehicle_crop,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC
            )

        enhanced_crop = (
            enhance_vehicle_crop(
                scaled_crop
            )
        )

        detection_inputs = [
            (
                f"SCALE_{scale:.1f}_ORIGINAL",
                scaled_crop
            ),
            (
                f"SCALE_{scale:.1f}_ENHANCED",
                enhanced_crop
            )
        ]

        for (
            crop_method,
            detection_crop
        ) in detection_inputs:

            results = plate_model(
                detection_crop,
                verbose=False
            )

            for result in results:

                for box in result.boxes:

                    plate_confidence = float(
                        box.conf[0]
                    )

                    if (
                        plate_confidence
                        < MIN_PLATE_CONFIDENCE
                    ):
                        continue

                    px1, py1, px2, py2 = map(
                        int,
                        box.xyxy[0]
                    )

                    height, width = (
                        detection_crop.shape[:2]
                    )

                    plate_width = max(
                        1,
                        px2 - px1
                    )

                    plate_height = max(
                        1,
                        py2 - py1
                    )

                    pad_x = int(
                        plate_width
                        * PLATE_PADDING_RATIO
                    )

                    pad_y = int(
                        plate_height
                        * PLATE_PADDING_RATIO
                    )

                    px1 = max(
                        0,
                        px1 - pad_x
                    )

                    py1 = max(
                        0,
                        py1 - pad_y
                    )

                    px2 = min(
                        width,
                        px2 + pad_x
                    )

                    py2 = min(
                        height,
                        py2 + pad_y
                    )

                    if (
                        px2 <= px1
                        or py2 <= py1
                    ):
                        continue

                    plate_crop = detection_crop[
                        py1:py2,
                        px1:px2
                    ].copy()

                    if (
                        plate_crop is None
                        or plate_crop.size == 0
                    ):
                        continue

                    ocr_result = run_ocr(
                        plate_crop,
                        reader
                    )

                    if not ocr_result:
                        continue

                    ocr_result[
                        "plate_confidence"
                    ] = (
                        plate_confidence
                    )

                    ocr_result[
                        "vehicle_crop_scale"
                    ] = (
                        scale
                    )

                    ocr_result[
                        "plate_detection_method"
                    ] = (
                        crop_method
                    )

                    candidates.append(
                        ocr_result
                    )

    if not candidates:
        return None

    grouped = {}

    for candidate in candidates:

        plate_number = (
            candidate[
                "plate_number"
            ]
        )

        if (
            plate_number
            not in grouped
        ):
            grouped[
                plate_number
            ] = {
                "total_votes": 0,
                "best_candidate": (
                    candidate
                )
            }

        grouped[
            plate_number
        ]["total_votes"] += (
            candidate[
                "ocr_votes"
            ]
        )

        current_best = (
            grouped[
                plate_number
            ]["best_candidate"]
        )

        current_score = (
            current_best[
                "ocr_confidence"
            ],
            current_best[
                "plate_confidence"
            ]
        )

        candidate_score = (
            candidate[
                "ocr_confidence"
            ],
            candidate[
                "plate_confidence"
            ]
        )

        if (
            candidate_score
            > current_score
        ):
            grouped[
                plate_number
            ]["best_candidate"] = (
                candidate
            )

    ranked = []

    for (
        plate_number,
        plate_data
    ) in grouped.items():

        best_candidate = dict(
            plate_data[
                "best_candidate"
            ]
        )

        best_candidate[
            "ocr_votes"
        ] = (
            plate_data[
                "total_votes"
            ]
        )

        ranked.append(
            best_candidate
        )

    ranked.sort(
        key=lambda item: (
            item[
                "ocr_votes"
            ],
            item[
                "ocr_confidence"
            ],
            item[
                "plate_confidence"
            ]
        ),
        reverse=True
    )

    return ranked[0]



def run_ocr_recovery(
    image_crop,
    reader
):

    if (
        image_crop is None
        or image_crop.size == 0
    ):
        return []

    results_found = []

    enlarged = cv2.resize(
        image_crop,
        None,
        fx=5,
        fy=5,
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.cvtColor(
        enlarged,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )

    clahe_image = clahe.apply(
        gray
    )

    blurred = cv2.GaussianBlur(
        clahe_image,
        (0, 0),
        1.0
    )

    sharpened = cv2.addWeighted(
        clahe_image,
        2.0,
        blurred,
        -1.0,
        0
    )

    _, otsu = cv2.threshold(
        sharpened,
        0,
        255,
        cv2.THRESH_BINARY
        + cv2.THRESH_OTSU
    )

    variants = [
        ("RECOVERY_GRAY", gray),
        ("RECOVERY_CLAHE", clahe_image),
        ("RECOVERY_SHARP", sharpened),
        ("RECOVERY_OTSU", otsu),
        (
            "RECOVERY_OTSU_INV",
            cv2.bitwise_not(otsu)
        )
    ]

    for method_name, variant in variants:

        ocr_results = reader.readtext(
            variant,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )

        for result in ocr_results:

            if len(result) < 3:
                continue

            raw_text = clean_text(
                result[1]
            )

            confidence = float(
                result[2]
            )

            if len(raw_text) < 6:
                continue

            results_found.append(
                {
                    "raw_text":
                        raw_text,
                    "confidence":
                        confidence,
                    "method":
                        method_name
                }
            )

    return results_found


def detect_plate_recovery(
    vehicle_crop,
    plate_model,
    reader
):

    if (
        vehicle_crop is None
        or vehicle_crop.size == 0
    ):
        return []

    recovered = []

    for scale in ANPR_RECOVERY_SCALES:

        scaled = cv2.resize(
            vehicle_crop,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

        enhanced = enhance_vehicle_crop(
            scaled
        )

        for detection_method, detection_crop in [
            (
                f"RECOVERY_{scale:.1f}X_ORIGINAL",
                scaled
            ),
            (
                f"RECOVERY_{scale:.1f}X_ENHANCED",
                enhanced
            )
        ]:

            results = plate_model(
                detection_crop,
                verbose=False
            )

            for result in results:

                for box in result.boxes:

                    plate_confidence = float(
                        box.conf[0]
                    )

                    if (
                        plate_confidence
                        < ANPR_RECOVERY_MIN_PLATE_CONFIDENCE
                    ):
                        continue

                    px1, py1, px2, py2 = map(
                        int,
                        box.xyxy[0]
                    )

                    height, width = (
                        detection_crop.shape[:2]
                    )

                    plate_width = max(
                        1,
                        px2 - px1
                    )

                    plate_height = max(
                        1,
                        py2 - py1
                    )

                    pad_x = int(
                        plate_width * 0.30
                    )

                    pad_y = int(
                        plate_height * 0.30
                    )

                    px1 = max(
                        0,
                        px1 - pad_x
                    )

                    py1 = max(
                        0,
                        py1 - pad_y
                    )

                    px2 = min(
                        width,
                        px2 + pad_x
                    )

                    py2 = min(
                        height,
                        py2 + pad_y
                    )

                    if (
                        px2 <= px1
                        or py2 <= py1
                    ):
                        continue

                    plate_crop = detection_crop[
                        py1:py2,
                        px1:px2
                    ].copy()

                    ocr_candidates = (
                        run_ocr_recovery(
                            plate_crop,
                            reader
                        )
                    )

                    for candidate in ocr_candidates:

                        candidate[
                            "plate_confidence"
                        ] = plate_confidence

                        candidate[
                            "plate_detection_method"
                        ] = detection_method

                        recovered.append(
                            candidate
                        )

    return recovered


def resolve_recovery_candidates_from_active_database(
    recovery_candidates
):

    if not recovery_candidates:
        return None

    active_records = (
        get_active_plate_candidates()
    )

    if not active_records:
        return None

    ranked = []

    for candidate in recovery_candidates:

        raw_text = clean_text(
            candidate[
                "raw_text"
            ]
        )

        for record in active_records:

            db_plate = clean_text(
                record[
                    "plate_number"
                ]
            )

            distance = (
                levenshtein_distance(
                    raw_text,
                    db_plate
                )
            )

            similarity = (
                normalized_plate_similarity(
                    raw_text,
                    db_plate
                )
            )

            ranked.append(
                {
                    "raw_plate":
                        raw_text,
                    "resolved_plate":
                        db_plate,
                    "record":
                        record,
                    "edit_distance":
                        distance,
                    "similarity":
                        similarity,
                    "ocr_confidence":
                        candidate[
                            "confidence"
                        ],
                    "plate_confidence":
                        candidate[
                            "plate_confidence"
                        ],
                    "ocr_method":
                        candidate[
                            "method"
                        ],
                    "plate_detection_method":
                        candidate[
                            "plate_detection_method"
                        ]
                }
            )

    ranked.sort(
        key=lambda item: (
            item[
                "edit_distance"
            ],
            -item[
                "similarity"
            ],
            -item[
                "ocr_confidence"
            ],
            -item[
                "plate_confidence"
            ]
        )
    )

    best = ranked[0]

    different_plate_scores = [
        item
        for item in ranked
        if (
            item[
                "resolved_plate"
            ]
            != best[
                "resolved_plate"
            ]
        )
    ]

    second_similarity = 0.0

    if different_plate_scores:

        second_similarity = max(
            item[
                "similarity"
            ]
            for item
            in different_plate_scores
        )

    margin = (
        best[
            "similarity"
        ]
        - second_similarity
    )

    accepted = (
        best[
            "edit_distance"
        ]
        <= MAX_ACTIVE_PLATE_EDIT_DISTANCE
        and
        best[
            "similarity"
        ]
        >= MIN_ACTIVE_PLATE_SIMILARITY
        and
        margin
        >= MIN_ACTIVE_MATCH_MARGIN
    )

    if not accepted:
        return None

    best[
        "similarity_margin"
    ] = margin

    return best


def levenshtein_distance(
    text_a,
    text_b
):

    text_a = clean_text(
        text_a
    )

    text_b = clean_text(
        text_b
    )

    previous_row = list(
        range(
            len(text_b) + 1
        )
    )

    for i, char_a in enumerate(
        text_a,
        start=1
    ):

        current_row = [
            i
        ]

        for j, char_b in enumerate(
            text_b,
            start=1
        ):

            insert_cost = (
                current_row[
                    j - 1
                ]
                + 1
            )

            delete_cost = (
                previous_row[
                    j
                ]
                + 1
            )

            replace_cost = (
                previous_row[
                    j - 1
                ]
                + (
                    0
                    if char_a == char_b
                    else 1
                )
            )

            current_row.append(
                min(
                    insert_cost,
                    delete_cost,
                    replace_cost
                )
            )

        previous_row = (
            current_row
        )

    return previous_row[-1]


def normalized_plate_similarity(
    text_a,
    text_b
):

    text_a = clean_text(
        text_a
    )

    text_b = clean_text(
        text_b
    )

    max_length = max(
        len(text_a),
        len(text_b)
    )

    if max_length == 0:
        return 0.0

    distance = (
        levenshtein_distance(
            text_a,
            text_b
        )
    )

    similarity = (
        1.0
        - (
            distance
            / max_length
        )
    )

    return max(
        0.0,
        similarity
    )


def get_active_plate_candidates():

    connection = None
    cursor = None

    try:

        connection = get_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        query = """
        SELECT
            parking_record_id,
            plate_number,
            category,
            slot_id
        FROM parking_records
        WHERE parking_status = 'ACTIVE'
          AND exit_time IS NULL
        """

        cursor.execute(
            query
        )

        return (
            cursor.fetchall()
            or []
        )

    finally:

        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


def resolve_plate_from_active_database(
    raw_plate
):

    raw_plate = clean_text(
        raw_plate
    )

    active_records = (
        get_active_plate_candidates()
    )

    if not active_records:
        return {
            "resolved": False,
            "raw_plate": raw_plate,
            "resolved_plate": None,
            "edit_distance": None,
            "similarity": None,
            "reason": "NO_ACTIVE_VEHICLES"
        }

    ranked = []

    for record in active_records:

        db_plate = clean_text(
            record[
                "plate_number"
            ]
        )

        distance = (
            levenshtein_distance(
                raw_plate,
                db_plate
            )
        )

        similarity = (
            normalized_plate_similarity(
                raw_plate,
                db_plate
            )
        )

        ranked.append(
            {
                "record":
                    record,
                "plate_number":
                    db_plate,
                "edit_distance":
                    distance,
                "similarity":
                    similarity
            }
        )

    ranked.sort(
        key=lambda item: (
            item[
                "edit_distance"
            ],
            -item[
                "similarity"
            ]
        )
    )

    best = ranked[0]

    second_similarity = 0.0

    if len(ranked) > 1:

        second_similarity = (
            ranked[1][
                "similarity"
            ]
        )

    similarity_margin = (
        best[
            "similarity"
        ]
        - second_similarity
    )

    accepted = (
        best[
            "edit_distance"
        ]
        <= MAX_ACTIVE_PLATE_EDIT_DISTANCE
        and
        best[
            "similarity"
        ]
        >= MIN_ACTIVE_PLATE_SIMILARITY
        and
        similarity_margin
        >= MIN_ACTIVE_MATCH_MARGIN
    )

    return {
        "resolved":
            accepted,
        "raw_plate":
            raw_plate,
        "resolved_plate":
            (
                best[
                    "plate_number"
                ]
                if accepted
                else None
            ),
        "edit_distance":
            best[
                "edit_distance"
            ],
        "similarity":
            best[
                "similarity"
            ],
        "similarity_margin":
            similarity_margin,
        "candidate_record":
            best[
                "record"
            ],
        "reason":
            (
                "MATCHED_ACTIVE_DATABASE"
                if accepted
                else "NO_SAFE_DATABASE_MATCH"
            )
    }



def get_unique_active_vehicle_by_category(
    category
):

    category = str(
        category
    ).upper().strip()

    active_records = (
        get_active_plate_candidates()
    )

    matches = [
        record
        for record in active_records
        if (
            str(
                record.get(
                    "category",
                    ""
                )
            ).upper().strip()
            == category
        )
    ]

    if len(matches) != 1:
        return None

    return matches[0]


def violation_already_exists(
    parking_record_id,
    plate_number,
    actual_slot_id,
    violation_type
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
            violation_id
        FROM parking_violations
        WHERE parking_record_id = %s
          AND plate_number = %s
          AND actual_slot_id = %s
          AND violation_type = %s
        LIMIT 1
        """

        cursor.execute(
            query,
            (
                parking_record_id,
                plate_number,
                actual_slot_id,
                violation_type
            )
        )

        return (
            cursor.fetchone()
            is not None
        )

    finally:

        if cursor:
            cursor.close()

        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


original_image = cv2.imread(
    IMAGE_PATH
)

if original_image is None:

    raise FileNotFoundError(
        f"Image not found: "
        f"{IMAGE_PATH}"
    )


image = original_image.copy()


os.makedirs(
    os.path.dirname(
        OUTPUT_PATH
    ),
    exist_ok=True
)


print(
    "\n================================"
)

print(
    "AI PARKING COMPLIANCE SYSTEM"
)

print(
    "================================"
)

print(
    f"Input Image       : "
    f"{IMAGE_PATH}"
)

print(
    "Plate             : ANPR"
)

print(
    "Vehicle + Mask    : YOLO SEGMENTATION"
)

print(
    "Actual Slot       : BOTTOM CENTER + POLYGON"
)

print(
    "Boundary Coverage : LOWER VEHICLE FOOTPRINT MASK"
)

print(
    "Assignment        : MYSQL DATABASE"
)

print(
    "================================\n"
)


print(
    "Loading YOLO segmentation model..."
)

vehicle_model = YOLO(
    SEGMENTATION_MODEL_PATH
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

reader = easyocr.Reader(
    ["en"],
    gpu=False
)


print(
    "All AI models loaded successfully.\n"
)


slot_status = {}


for slot_number in PARKING_SLOTS:

    slot_status[
        slot_number
    ] = {
        "status":
            "AVAILABLE",
        "vehicle_type":
            None,
        "vehicle_confidence":
            None,
        "plate_number":
            None,
        "compliance":
            None,
        "boundary_coverage":
            None
    }


results = vehicle_model(
    original_image,
    verbose=True
)


vehicle_count = 0
readable_plates = 0
unreadable_plates = 0
correct_parking_count = 0
wrong_slot_count = 0
wrong_parking_category_count = 0
outside_boundary_count = 0
wrong_slot_and_boundary_count = 0
wrong_category_and_boundary_count = 0
boundary_unknown_count = 0
no_active_record_count = 0
database_error_count = 0
db_assisted_identity_count = 0
duplicate_detections_removed = 0


for result in results:

    kept_vehicle_indices = get_non_duplicate_vehicle_indices(result)

    eligible_vehicle_detections = sum(
        1
        for candidate_box in result.boxes
        if (
            int(candidate_box.cls[0]) in VEHICLE_CLASSES
            and float(candidate_box.conf[0]) >= MIN_VEHICLE_CONFIDENCE
        )
    )

    duplicate_detections_removed += (
        eligible_vehicle_detections - len(kept_vehicle_indices)
    )

    masks_xy = []

    if result.masks is not None:
        masks_xy = result.masks.xy

    for box_index, box in enumerate(
        result.boxes
    ):

        if box_index not in kept_vehicle_indices:
            continue

        class_id = int(
            box.cls[0]
        )

        vehicle_confidence = float(
            box.conf[0]
        )

        if (
            class_id
            not in VEHICLE_CLASSES
        ):
            continue

        if (
            vehicle_confidence
            < MIN_VEHICLE_CONFIDENCE
        ):
            continue


        vehicle_count += 1

        vehicle_type = (
            VEHICLE_CLASSES[
                class_id
            ]
        )


        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0]
        )


        image_height, image_width = (
            original_image.shape[:2]
        )


        x1 = max(
            0,
            min(
                x1,
                image_width - 1
            )
        )

        x2 = max(
            0,
            min(
                x2,
                image_width
            )
        )

        y1 = max(
            0,
            min(
                y1,
                image_height - 1
            )
        )

        y2 = max(
            0,
            min(
                y2,
                image_height
            )
        )


        bottom_center = (
            int(
                (x1 + x2)
                / 2
            ),
            y2
        )


        detected_slot = None


        for (
            slot_number,
            slot_data
        ) in PARKING_SLOTS.items():

            polygon = slot_data[
                "polygon"
            ]

            if point_inside_polygon(
                bottom_center,
                polygon
            ):

                detected_slot = (
                    slot_number
                )

                break


        vehicle_mask_polygon = None

        if box_index < len(
            masks_xy
        ):

            current_mask = (
                masks_xy[
                    box_index
                ]
            )

            if (
                current_mask is not None
                and len(current_mask) >= 3
            ):

                vehicle_mask_polygon = (
                    np.array(
                        current_mask,
                        dtype=np.int32
                    )
                )


        boundary_coverage = None


        if (
            detected_slot
            and vehicle_mask_polygon
            is not None
        ):

            boundary_coverage = (
                calculate_boundary_coverage(
                    original_image.shape,
                    vehicle_mask_polygon,
                    PARKING_SLOTS[
                        detected_slot
                    ]["polygon"]
                )
            )


        print(
            "\n--------------------------------"
        )

        print(
            f"Vehicle #{vehicle_count}"
        )

        print(
            "--------------------------------"
        )

        print(
            f"Vehicle Type       : "
            f"{vehicle_type}"
        )

        print(
            f"Vehicle Confidence : "
            f"{vehicle_confidence:.2f}"
        )

        print(
            f"Bottom Center      : "
            f"{bottom_center}"
        )


        if detected_slot:

            print(
                f"Actual Slot        : "
                f"{detected_slot}"
            )

            slot_status[
                detected_slot
            ]["status"] = (
                "OCCUPIED"
            )

            slot_status[
                detected_slot
            ]["vehicle_type"] = (
                vehicle_type
            )

            slot_status[
                detected_slot
            ][
                "vehicle_confidence"
            ] = (
                vehicle_confidence
            )

            slot_status[
                detected_slot
            ][
                "boundary_coverage"
            ] = (
                boundary_coverage
            )

        else:

            print(
                "Actual Slot        : "
                "OUTSIDE PARKING AREA"
            )


        if boundary_coverage is None:

            print(
                "Boundary Coverage  : "
                "UNKNOWN"
            )

        else:

            print(
                f"Boundary Coverage  : "
                f"{boundary_coverage:.2f}%"
            )


        vehicle_crop = original_image[
            y1:y2,
            x1:x2
        ].copy()


        anpr_result = detect_plate(
            vehicle_crop,
            plate_model,
            reader
        )


        plate_number = None
        compliance_status = None


        if not anpr_result:

            print(
                "Primary ANPR       : "
                "NO VALID PLATE"
            )

            print(
                "ANPR Recovery      : "
                "RUNNING"
            )

            try:

                recovery_candidates = (
                    detect_plate_recovery(
                        vehicle_crop,
                        plate_model,
                        reader
                    )
                )

                recovery_match = (
                    resolve_recovery_candidates_from_active_database(
                        recovery_candidates
                    )
                )

            except Exception as error:

                recovery_match = None

                database_error_count += 1

                print(
                    "ANPR Recovery Error: "
                    f"{error}"
                )


            if recovery_match:

                anpr_result = {
                    "plate_number":
                        recovery_match[
                            "raw_plate"
                        ],
                    "ocr_confidence":
                        recovery_match[
                            "ocr_confidence"
                        ],
                    "ocr_method":
                        recovery_match[
                            "ocr_method"
                        ],
                    "ocr_votes":
                        MIN_OCR_VOTES,
                    "plate_confidence":
                        recovery_match[
                            "plate_confidence"
                        ],
                    "vehicle_crop_scale":
                        5.0,
                    "plate_detection_method":
                        recovery_match[
                            "plate_detection_method"
                        ],
                    "forced_resolved_plate":
                        recovery_match[
                            "resolved_plate"
                        ],
                    "forced_edit_distance":
                        recovery_match[
                            "edit_distance"
                        ],
                    "forced_similarity":
                        recovery_match[
                            "similarity"
                        ]
                }

                print(
                    "ANPR Recovery      : "
                    "SUCCESS"
                )

            else:

                category_fallback = None

                if detected_slot:

                    actual_category_for_fallback = (
                        PARKING_SLOTS[
                            detected_slot
                        ]["category"]
                    )

                    try:

                        category_fallback = (
                            get_unique_active_vehicle_by_category(
                                actual_category_for_fallback
                            )
                        )

                    except Exception as error:

                        database_error_count += 1

                        print(
                            "Category DB Fallback: "
                            f"ERROR - {error}"
                        )


                if category_fallback:

                    unreadable_plates += 1
                    db_assisted_identity_count += 1

                    fallback_plate = clean_text(
                        category_fallback[
                            "plate_number"
                        ]
                    )

                    anpr_result = {
                        "plate_number":
                            fallback_plate,
                        "ocr_confidence":
                            0.0,
                        "ocr_method":
                            "NOT_AVAILABLE",
                        "ocr_votes":
                            0,
                        "plate_confidence":
                            0.0,
                        "vehicle_crop_scale":
                            0.0,
                        "plate_detection_method":
                            "CATEGORY_DB_FALLBACK",
                        "forced_resolved_plate":
                            fallback_plate,
                        "forced_edit_distance":
                            0,
                        "forced_similarity":
                            1.0,
                        "identity_source":
                            "CATEGORY_DB_FALLBACK"
                    }

                    print(
                        "ANPR Recovery      : "
                        "NO SAFE OCR MATCH"
                    )

                    print(
                        "Identity Recovery  : "
                        "UNIQUE ACTIVE VEHICLE IN SLOT CATEGORY"
                    )

                    print(
                        f"Recovered DB Plate : "
                        f"{fallback_plate}"
                    )

                    print(
                        "Identity Source     : "
                        "CATEGORY_DB_FALLBACK"
                    )

                else:

                    unreadable_plates += 1

                    compliance_status = (
                        "PLATE_NOT_READABLE"
                    )

                    print(
                        "ANPR Recovery      : "
                        "NO SAFE ACTIVE DB MATCH"
                    )

                    print(
                        "Plate Number       : "
                        "NOT READABLE"
                    )

                    print(
                        "Compliance         : "
                        "PLATE_NOT_READABLE"
                    )

                    print(
                        "Violation Saved     : NO"
                    )


        if anpr_result:

            raw_plate_number = (
                anpr_result[
                    "plate_number"
                ]
            )

            plate_number = (
                raw_plate_number
            )

            ocr_confidence = (
                anpr_result[
                    "ocr_confidence"
                ]
            )

            ocr_votes = (
                anpr_result[
                    "ocr_votes"
                ]
            )


            if (
                anpr_result.get(
                    "identity_source"
                )
                == "CATEGORY_DB_FALLBACK"
            ):

                print(
                    "Raw OCR Plate      : "
                    "NOT AVAILABLE"
                )

                print(
                    "OCR Reliability    : "
                    "FAILED"
                )

                print(
                    "Identity Source     : "
                    "CATEGORY_DB_FALLBACK"
                )

            else:

                print(
                    f"Raw OCR Plate      : "
                    f"{raw_plate_number}"
                )

                print(
                    f"Plate Confidence   : "
                    f"{anpr_result['plate_confidence']:.2f}"
                )

                print(
                    f"OCR Confidence     : "
                    f"{ocr_confidence:.2f}"
                )

                print(
                    f"OCR Votes          : "
                    f"{ocr_votes}"
                )

                print(
                    f"OCR Method         : "
                    f"{anpr_result['ocr_method']}"
                )

                print(
                    f"Vehicle Crop Scale : "
                    f"{anpr_result.get('vehicle_crop_scale', 1.0):.1f}x"
                )

                print(
                    f"Plate Detect Mode  : "
                    f"{anpr_result.get('plate_detection_method', 'ORIGINAL')}"
                )


            identity_source = (
                anpr_result.get(
                    "identity_source",
                    "ANPR"
                )
            )

            ocr_is_reliable = (
                ocr_confidence
                >= MIN_OCR_CONFIDENCE
                and
                ocr_votes
                >= MIN_OCR_VOTES
            )

            low_confidence_db_resolution = None

            if (
                identity_source == "ANPR"
                and not ocr_is_reliable
                and ocr_votes >= MIN_OCR_VOTES
            ):

                try:

                    low_confidence_db_resolution = (
                        resolve_plate_from_active_database(
                            raw_plate_number
                        )
                    )

                except Exception as error:

                    database_error_count += 1

                    print(
                        "Low-Conf DB Resolve: "
                        f"ERROR - {error}"
                    )


            allow_identity_processing = (
                identity_source
                == "CATEGORY_DB_FALLBACK"
                or ocr_is_reliable
                or (
                    low_confidence_db_resolution
                    and low_confidence_db_resolution[
                        "resolved"
                    ]
                )
            )


            if not allow_identity_processing:

                unreadable_plates += 1

                compliance_status = (
                    "PLATE_NOT_RELIABLE"
                )

                print(
                    "Compliance         : "
                    "PLATE_NOT_RELIABLE"
                )

                print(
                    "Database Lookup    : "
                    "NO SAFE MATCH"
                )

                print(
                    "Violation Saved     : NO"
                )


            else:

                if identity_source == "ANPR":

                    if ocr_is_reliable:

                        readable_plates += 1

                    else:

                        unreadable_plates += 1
                        db_assisted_identity_count += 1

                        print(
                            "Identity Recovery  : "
                            "LOW-CONFIDENCE OCR + ACTIVE DB"
                        )

                try:

                    if (
                        anpr_result.get(
                            "forced_resolved_plate"
                        )
                    ):

                        plate_resolution = {
                            "resolved":
                                True,
                            "raw_plate":
                                raw_plate_number,
                            "resolved_plate":
                                anpr_result[
                                    "forced_resolved_plate"
                                ],
                            "edit_distance":
                                anpr_result[
                                    "forced_edit_distance"
                                ],
                            "similarity":
                                anpr_result[
                                    "forced_similarity"
                                ],
                            "reason":
                                (
                                    anpr_result.get(
                                        "identity_source",
                                        "MATCHED_ACTIVE_DATABASE_RECOVERY"
                                    )
                                )
                        }

                    elif (
                        low_confidence_db_resolution
                        and low_confidence_db_resolution[
                            "resolved"
                        ]
                    ):

                        plate_resolution = (
                            low_confidence_db_resolution
                        )

                    else:

                        plate_resolution = (
                            resolve_plate_from_active_database(
                                raw_plate_number
                            )
                        )

                except Exception as error:

                    plate_resolution = {
                        "resolved":
                            False,
                        "raw_plate":
                            raw_plate_number,
                        "resolved_plate":
                            None,
                        "edit_distance":
                            None,
                        "similarity":
                            None,
                        "reason":
                            "DATABASE_ERROR"
                    }

                    database_error_count += 1

                    print(
                        "Plate DB Resolve   : "
                        f"ERROR - {error}"
                    )


                if (
                    plate_resolution[
                        "resolved"
                    ]
                ):

                    plate_number = (
                        plate_resolution[
                            "resolved_plate"
                        ]
                    )

                    print(
                        f"Resolved DB Plate  : "
                        f"{plate_number}"
                    )

                    print(
                        f"Edit Distance      : "
                        f"{plate_resolution['edit_distance']}"
                    )

                    print(
                        f"DB Match Similarity: "
                        f"{plate_resolution['similarity']:.2f}"
                    )

                    print(
                        "Plate Resolution    : "
                        "MATCHED ACTIVE DATABASE"
                    )

                else:

                    print(
                        "Resolved DB Plate  : "
                        "NOT FOUND"
                    )

                    if (
                        plate_resolution[
                            "edit_distance"
                        ]
                        is not None
                    ):

                        print(
                            f"Best Edit Distance : "
                            f"{plate_resolution['edit_distance']}"
                        )

                    if (
                        plate_resolution[
                            "similarity"
                        ]
                        is not None
                    ):

                        print(
                            f"Best Similarity    : "
                            f"{plate_resolution['similarity']:.2f}"
                        )

                    print(
                        "Plate Resolution    : "
                        "NO SAFE ACTIVE DB MATCH"
                    )


                if not detected_slot:

                    compliance_status = (
                        "OUTSIDE_PARKING_AREA"
                    )

                    print(
                        "Compliance         : "
                        "OUTSIDE_PARKING_AREA"
                    )

                    print(
                        "Violation Saved     : "
                        "NO"
                    )


                elif not plate_resolution["resolved"]:

                    compliance_status = (
                        "PLATE_NOT_MATCHED_TO_ACTIVE_RECORD"
                    )

                    no_active_record_count += 1

                    print(
                        "Assigned Slot      : "
                        "NOT FOUND"
                    )

                    print(
                        "Compliance         : "
                        "PLATE_NOT_MATCHED_TO_ACTIVE_RECORD"
                    )

                    print(
                        "Violation Saved     : "
                        "NO"
                    )


                else:

                    try:

                        assigned_record = (
                            get_assigned_slot_for_plate(
                                plate_number
                            )
                        )

                    except Exception as error:

                        assigned_record = None

                        compliance_status = (
                            "DATABASE_ERROR"
                        )

                        database_error_count += 1

                        print(
                            "Database Error     : "
                            f"{error}"
                        )


                    if (
                        compliance_status
                        != "DATABASE_ERROR"
                    ):

                        if not assigned_record:

                            no_active_record_count += 1

                            compliance_status = (
                                "NO_ACTIVE_PARKING_RECORD"
                            )

                            print(
                                "Assigned Slot      : "
                                "NOT FOUND"
                            )

                            print(
                                "Compliance         : "
                                "NO_ACTIVE_PARKING_RECORD"
                            )

                            print(
                                "Violation Saved     : "
                                "NO"
                            )


                        else:

                            parking_record_id = (
                                assigned_record[
                                    "parking_record_id"
                                ]
                            )

                            category = (
                                assigned_record[
                                    "category"
                                ]
                            )

                            assigned_slot_id = (
                                assigned_record[
                                    "assigned_slot_id"
                                ]
                            )

                            assigned_slot_number = (
                                assigned_record[
                                    "assigned_slot_number"
                                ]
                            )

                            actual_slot_id = (
                                PARKING_SLOTS[
                                    detected_slot
                                ]["slot_id"]
                            )

                            actual_slot_category = (
                                PARKING_SLOTS[
                                    detected_slot
                                ]["category"]
                            )


                            print(
                                f"Database Category  : "
                                f"{category}"
                            )

                            print(
                                f"Parking Record     : "
                                f"{parking_record_id}"
                            )

                            print(
                                f"Assigned Slot      : "
                                f"{assigned_slot_number}"
                            )

                            print(
                                f"Actual Slot        : "
                                f"{detected_slot}"
                            )

                            print(
                                f"Actual Category    : "
                                f"{actual_slot_category}"
                            )


                            category_matches = (
                                str(category).upper()
                                == str(actual_slot_category).upper()
                            )

                            slot_matches = (
                                assigned_slot_number
                                == detected_slot
                            )

                            correct_slot = (
                                category_matches
                                and
                                slot_matches
                            )


                            boundary_known = (
                                boundary_coverage
                                is not None
                            )


                            inside_boundary = (
                                boundary_known
                                and
                                boundary_coverage
                                >= MIN_BOUNDARY_COVERAGE
                            )


                            save_violation = False


                            if not category_matches:

                                if (
                                    boundary_known
                                    and
                                    not inside_boundary
                                ):

                                    compliance_status = (
                                        "WRONG_PARKING_CATEGORY_AND_OUTSIDE_BOUNDARY"
                                    )

                                    wrong_category_and_boundary_count += 1

                                else:

                                    compliance_status = (
                                        "WRONG_PARKING_CATEGORY"
                                    )

                                    wrong_parking_category_count += 1

                                save_violation = True


                            elif not slot_matches:

                                if (
                                    boundary_known
                                    and
                                    not inside_boundary
                                ):

                                    compliance_status = (
                                        "WRONG_SLOT_AND_OUTSIDE_BOUNDARY"
                                    )

                                    wrong_slot_and_boundary_count += 1

                                else:

                                    compliance_status = (
                                        "WRONG_SLOT"
                                    )

                                    wrong_slot_count += 1

                                save_violation = True


                            elif not boundary_known:

                                compliance_status = (
                                    "BOUNDARY_UNKNOWN"
                                )

                                boundary_unknown_count += 1


                            elif not inside_boundary:

                                compliance_status = (
                                    "OUTSIDE_BOUNDARY"
                                )

                                outside_boundary_count += 1

                                save_violation = True


                            else:

                                compliance_status = (
                                    "CORRECT_PARKING"
                                )

                                correct_parking_count += 1


                            print(
                                f"Boundary Threshold : "
                                f"{MIN_BOUNDARY_COVERAGE:.2f}%"
                            )

                            print(
                                f"Compliance         : "
                                f"{compliance_status}"
                            )


                            if (
                                compliance_status
                                == "CORRECT_PARKING"
                            ):

                                print(
                                    "Violation Saved     : "
                                    "NO"
                                )


                            elif (
                                compliance_status
                                == "BOUNDARY_UNKNOWN"
                            ):

                                print(
                                    "Violation Saved     : "
                                    "NO"
                                )


                            elif save_violation:

                                try:

                                    duplicate = (
                                        violation_already_exists(
                                            parking_record_id,
                                            plate_number,
                                            actual_slot_id,
                                            compliance_status
                                        )
                                    )


                                    if duplicate:

                                        print(
                                            "Violation Saved     : "
                                            "ALREADY EXISTS"
                                        )


                                    else:

                                        violation_id = (
                                            create_parking_violation(
                                                parking_record_id,
                                                plate_number,
                                                assigned_slot_id,
                                                actual_slot_id,
                                                compliance_status,
                                                boundary_coverage,
                                                vehicle_confidence
                                            )
                                        )


                                        print(
                                            "Violation Saved     : "
                                            "YES"
                                        )

                                        print(
                                            f"Violation ID        : "
                                            f"{violation_id}"
                                        )


                                except Exception as error:

                                    database_error_count += 1

                                    print(
                                        "Violation Saved     : "
                                        "NO"
                                    )

                                    print(
                                        "Database Error      : "
                                        f"{error}"
                                    )


        if detected_slot:

            slot_status[
                detected_slot
            ]["plate_number"] = (
                plate_number
            )

            slot_status[
                detected_slot
            ]["compliance"] = (
                compliance_status
            )


        if (
            compliance_status
            == "CORRECT_PARKING"
        ):

            box_color = (
                0,
                255,
                0
            )


        elif compliance_status in {
            "WRONG_SLOT",
            "WRONG_PARKING_CATEGORY",
            "OUTSIDE_BOUNDARY",
            "WRONG_SLOT_AND_OUTSIDE_BOUNDARY",
            "WRONG_PARKING_CATEGORY_AND_OUTSIDE_BOUNDARY"
        }:

            box_color = (
                0,
                0,
                255
            )


        else:

            box_color = (
                255,
                0,
                0
            )


        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            box_color,
            2
        )


        cv2.circle(
            image,
            bottom_center,
            7,
            (0, 0, 255),
            -1
        )


        if vehicle_mask_polygon is not None:

            cv2.polylines(
                image,
                [
                    vehicle_mask_polygon
                ],
                True,
                (0, 255, 255),
                2
            )


        label_parts = [
            vehicle_type,
            f"{vehicle_confidence:.2f}"
        ]


        if detected_slot:

            label_parts.append(
                detected_slot
            )


        if plate_number:

            label_parts.append(
                plate_number
            )


        if boundary_coverage is not None:

            label_parts.append(
                f"{boundary_coverage:.1f}%"
            )


        if compliance_status:

            label_parts.append(
                compliance_status
            )


        label = " | ".join(
            label_parts
        )


        cv2.putText(
            image,
            label,
            (
                x1,
                max(
                    y1 - 10,
                    20
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            box_color,
            2
        )


print(
    "\n================================"
)

print(
    "PARKING SLOT STATUS"
)

print(
    "================================"
)


occupied_count = 0
available_count = 0


for (
    slot_number,
    slot_data
) in PARKING_SLOTS.items():

    polygon = np.array(
        slot_data[
            "polygon"
        ],
        dtype=np.int32
    )


    status = (
        slot_status[
            slot_number
        ]["status"]
    )


    if status == "OCCUPIED":

        occupied_count += 1

        line_color = (
            0,
            0,
            255
        )

    else:

        available_count += 1

        line_color = (
            0,
            255,
            0
        )


    cv2.polylines(
        image,
        [polygon],
        True,
        line_color,
        3
    )


    x, y = polygon[0]


    cv2.putText(
        image,
        (
            f"{slot_number} - "
            f"{status}"
        ),
        (
            int(x),
            max(
                int(y) - 10,
                20
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        line_color,
        2
    )


    print(
        f"{slot_number:5} : "
        f"{status}"
    )


print(
    "\n================================"
)

print(
    "PARKING COMPLIANCE SUMMARY"
)

print(
    "================================"
)

print(
    f"Vehicles Detected          : "
    f"{vehicle_count}"
)

print(
    f"Duplicate Detections Removed: "
    f"{duplicate_detections_removed}"
)

print(
    f"Readable Plates            : "
    f"{readable_plates}"
)

print(
    f"Unreadable Plates          : "
    f"{unreadable_plates}"
)

print(
    f"Correct Parking            : "
    f"{correct_parking_count}"
)

print(
    f"Wrong Slot                 : "
    f"{wrong_slot_count}"
)

print(
    f"Wrong Parking Category     : "
    f"{wrong_parking_category_count}"
)

print(
    f"Outside Boundary           : "
    f"{outside_boundary_count}"
)

print(
    f"Wrong Slot + Boundary      : "
    f"{wrong_slot_and_boundary_count}"
)

print(
    f"Wrong Category + Boundary  : "
    f"{wrong_category_and_boundary_count}"
)

print(
    f"Boundary Unknown           : "
    f"{boundary_unknown_count}"
)

print(
    f"No Active Record           : "
    f"{no_active_record_count}"
)

print(
    f"Database Errors            : "
    f"{database_error_count}"
)


print(
    f"DB-Assisted Identities     : "
    f"{db_assisted_identity_count}"
)

print(
    f"Occupied Slots             : "
    f"{occupied_count}"
)

print(
    f"Available Slots            : "
    f"{available_count}"
)

print(
    f"Total Slots                : "
    f"{len(PARKING_SLOTS)}"
)


cv2.imwrite(
    OUTPUT_PATH,
    image
)


print(
    f"\nOutput saved as: "
    f"{OUTPUT_PATH}"
)
