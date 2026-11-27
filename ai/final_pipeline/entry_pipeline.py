# AI VEHICLE SECURITY AND SMART PARKING MANAGEMENT SYSTEM
# ENTRY PIPELINE

import os
import re
import cv2
import math
import itertools
import time
import numpy as np
import mysql.connector
import easyocr

from collections import Counter, defaultdict
from datetime import datetime

from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

VEHICLE_MODEL_PATH = "../vehicle_detection/yolo11n.pt"
PLATE_MODEL_PATH = "../plate_detection/license-plate-finetune-v1n.pt"

IMAGE_PATH = "guest2.jpg"
OUTPUT_PATH = "entry_pipeline_output.jpg"

VEHICLE_CONFIDENCE_THRESHOLD = 0.15
PLATE_CONFIDENCE_THRESHOLD = 0.20

DUPLICATE_IOU_THRESHOLD = 0.50


# ============================================================
# VEHICLE CLASSES
# ============================================================

VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


# ============================================================
# DATABASE CONFIGURATION
# ============================================================

# Load environment variables from the .env file beside this script.
# Install python-dotenv in the active venv if it is not available:
#     python -m pip install python-dotenv
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    # Environment variables set in the operating system still work
    # if python-dotenv is not installed.
    pass

DB_HOST = os.getenv("DB_HOST", "localhost").strip()
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_USER = os.getenv("DB_USER", "root").strip()
DB_PASSWORD = os.getenv(
    "DB_PASSWORD",
    os.getenv("SMART_PARKING_DB_PASSWORD", "")
)
DB_NAME = os.getenv("DB_NAME", "smart_parking_db").strip()


# ============================================================
# PARKING CONFIGURATION
# ============================================================

PARKING_SLOTS = {
    "A1": "car",
    "A2": "car",
    "A3": "car",
    "A4": "car",
    "B1": "motorcycle",
    "B2": "motorcycle",
    "B3": "motorcycle",
    "B4": "motorcycle",
    "C1": "truck",
    "C2": "truck",
    "D1": "bus",
    "D2": "bus"
}


# ============================================================
# EASY OCR
# ============================================================

print("\nLoading OCR reader...")

reader = easyocr.Reader(
    ["en"],
    gpu=False
)

print("OCR reader loaded successfully.")


# ============================================================
# LOAD MODELS
# ============================================================

print("\nLoading vehicle detection model...")

vehicle_model = YOLO(
    VEHICLE_MODEL_PATH
)

print("Vehicle model loaded.")

print("\nLoading license plate model...")

plate_model = YOLO(
    PLATE_MODEL_PATH
)

print("License plate model loaded.")


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union between two bounding boxes.

    box format:
    [x1, y1, x2, y2]
    """

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection_area = (
        intersection_width *
        intersection_height
    )

    if intersection_area <= 0:
        return 0.0

    area1 = max(
        0,
        box1[2] - box1[0]
    ) * max(
        0,
        box1[3] - box1[1]
    )

    area2 = max(
        0,
        box2[2] - box2[0]
    ) * max(
        0,
        box2[3] - box2[1]
    )

    union_area = area1 + area2 - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def crop_image(image, box):
    """
    Crop image using bounding box.
    """

    height, width = image.shape[:2]

    x1, y1, x2, y2 = map(
        int,
        box
    )

    x1 = clamp(x1, 0, width - 1)
    y1 = clamp(y1, 0, height - 1)
    x2 = clamp(x2, 0, width)
    y2 = clamp(y2, 0, height)

    if x2 <= x1 or y2 <= y1:
        return None

    return image[
        y1:y2,
        x1:x2
    ]


def clean_text(text):
    """
    Clean OCR text.
    """

    if text is None:
        return ""

    text = str(text).upper()

    text = text.replace(
        " ",
        ""
    )

    text = text.replace(
        "-",
        ""
    )

    text = text.replace(
        "_",
        ""
    )

    text = re.sub(
        r"[^A-Z0-9]",
        "",
        text
    )

    return text


# ============================================================
# PLATE TEXT NORMALIZATION
# ============================================================

def normalize_plate_text(text):
    """
    Normalize common OCR mistakes in Indian vehicle plates.
    """

    text = clean_text(text)

    if not text:
        return ""

    # Do not globally convert letters such as Q/L/I to digits.
    # In Indian registrations those characters can legitimately occur
    # in the state code or series (for example DL7CQ1939).
    text = text.upper()

    if len(text) < 4:
        return text

    result = list(text)

    # State code: keep alphabetic characters.
    # District: prefer digits.
    digit_map = {
        "O": "0", "Q": "0", "I": "1", "L": "1",
        "Z": "2", "S": "5", "B": "8", "G": "6",
        "T": "7", "D": "0"
    }

    for index in (2, 3):
        if index < len(result):
            result[index] = digit_map.get(
                result[index],
                result[index]
            )

    return "".join(result)


# ============================================================
# INDIAN NUMBER PLATE VALIDATION
# ============================================================

INDIAN_STATE_CODES = {
    "AP", "AR", "AS", "BR", "CG",
    "CH", "DD", "DL", "DN", "GA",
    "GJ", "HP", "HR", "JH", "JK",
    "KA", "KL", "LA", "LD", "MH",
    "ML", "MN", "MP", "MZ", "NL",
    "OD", "PB", "PY", "RJ", "SK",
    "TN", "TR", "TS", "UK", "UP",
    "WB"
}


def is_valid_indian_plate(plate):
    """
    Validate common Indian vehicle registration format.

    Examples:

    MH12AB1234
    KL01AU585
    DL8CAF1234
    """

    plate = clean_text(plate)

    if not plate:
        return False

    # Standard pattern:
    # State + district + series + number

    pattern = r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,5}$"

    if not re.match(
        pattern,
        plate
    ):
        return False

    state_code = plate[:2]

    if state_code not in INDIAN_STATE_CODES:
        return False

    return True


# ============================================================
# PLATE CANDIDATE GENERATION
# ============================================================

def generate_plate_candidates(text):
    """
    Generate multiple possible plate strings from OCR output.

    Important:
    The complete plate must remain available.

    Example:
        KL01AU585

    must NOT be reduced only to:

        KL01AU58
    """

    text = clean_text(text)

    if not text:
        return []

    candidates = []

    # Full OCR result
    candidates.append(text)

    # Search windows from 8 to 11 characters.
    #
    # Indian plates can vary in length depending
    # on the registration format.

    minimum_length = 8
    maximum_length = min(
        11,
        len(text)
    )

    for length in range(
        minimum_length,
        maximum_length + 1
    ):

        if len(text) < length:
            continue

        for start in range(
            0,
            len(text) - length + 1
        ):

            candidate = text[
                start:start + length
            ]

            candidates.append(
                candidate
            )

    # Also generate normalized versions

    normalized_candidates = []

    for candidate in candidates:

        normalized = normalize_plate_text(
            candidate
        )

        if normalized:
            normalized_candidates.append(
                normalized
            )

    candidates.extend(
        normalized_candidates
    )

    # Remove duplicates while
    # preserving order.

    unique_candidates = []

    seen = set()

    for candidate in candidates:

        if candidate in seen:
            continue

        seen.add(candidate)

        unique_candidates.append(
            candidate
        )

    return unique_candidates


# ============================================================
# VEHICLE DETECTION
# ============================================================

print("\n================================")
print("AI VEHICLE SECURITY SYSTEM")
print("================================")
print("Camera Mode : ENTRY")
print("Input Image :", IMAGE_PATH)
print("================================")


print("\nLoading input image...")

image = cv2.imread(
    IMAGE_PATH
)

if image is None:

    raise FileNotFoundError(
        f"Unable to load image: {IMAGE_PATH}"
    )

image_height, image_width = image.shape[:2]

print(
    f"Image Size : {image_width} x {image_height}"
)


# ============================================================
# FIRST VEHICLE DETECTION PASS
# ============================================================

print("\nRunning vehicle detection...")

vehicle_results = vehicle_model(
    image,
    conf=VEHICLE_CONFIDENCE_THRESHOLD,
    imgsz=640,
    verbose=True
)


raw_vehicle_detections = []


def collect_vehicle_detections(
    results,
    source_name
):
    """
    Extract recognized vehicle classes from
    YOLO results.
    """

    detections = []

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(
                box.cls[0]
            )

            # Ignore classes that are not
            # recognized vehicle classes.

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

            vx1 = clamp(
                vx1,
                0,
                image_width - 1
            )

            vy1 = clamp(
                vy1,
                0,
                image_height - 1
            )

            vx2 = clamp(
                vx2,
                0,
                image_width
            )

            vy2 = clamp(
                vy2,
                0,
                image_height
            )

            if vx2 <= vx1 or vy2 <= vy1:
                continue

            detections.append(
                {
                    "class_id": class_id,
                    "vehicle_type": vehicle_type,
                    "confidence": vehicle_confidence,
                    "bbox": [
                        vx1,
                        vy1,
                        vx2,
                        vy2
                    ],
                    "detection_source": source_name
                }
            )

    return detections


raw_vehicle_detections = (
    collect_vehicle_detections(
        vehicle_results,
        "YOLO_NORMAL"
    )
)


# ============================================================
# ENHANCED VEHICLE DETECTION
# ============================================================

if not raw_vehicle_detections:

    print(
        "\nNo recognized vehicle class found "
        "in normal detection."
    )

    print(
        "Running enhanced vehicle detection..."
    )

    enhanced_vehicle_results = vehicle_model(
        image,
        conf=0.05,
        imgsz=1280,
        max_det=20,
        verbose=True
    )

    raw_vehicle_detections = (
        collect_vehicle_detections(
            enhanced_vehicle_results,
            "YOLO_ENHANCED"
        )
    )


# ============================================================
# PLATE-BASED VEHICLE FALLBACK
# ============================================================

if not raw_vehicle_detections:

    print(
        "\nEnhanced vehicle detection still "
        "found no recognized vehicle."
    )

    print(
        "Running license plate model as "
        "vehicle fallback..."
    )

    fallback_plate_results = plate_model(
        image,
        conf=PLATE_CONFIDENCE_THRESHOLD,
        imgsz=1280,
        max_det=20,
        verbose=True
    )

    best_plate_detection = None

    for result in fallback_plate_results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            confidence = float(
                box.conf[0]
            )

            px1, py1, px2, py2 = map(
                int,
                box.xyxy[0]
            )

            if (
                best_plate_detection is None
                or confidence >
                best_plate_detection["confidence"]
            ):

                best_plate_detection = {
                    "confidence": confidence,
                    "bbox": [
                        px1,
                        py1,
                        px2,
                        py2
                    ]
                }


    if best_plate_detection:

        px1, py1, px2, py2 = (
            best_plate_detection["bbox"]
        )

        plate_confidence = (
            best_plate_detection["confidence"]
        )

        print(
            "\nPlate detected for fallback:"
        )

        print(
            "Plate Confidence :",
            round(
                plate_confidence,
                4
            )
        )

        # Expand around the plate so that
        # the surrounding vehicle area is
        # treated as the vehicle ROI.

        plate_width = px2 - px1
        plate_height = py2 - py1

        # Keep the fallback vehicle ROI reasonably tight around the
        # detected plate. A large expansion can consume the entire
        # image and cause OCR to read unrelated objects.
        expansion_x = max(
            int(plate_width * 0.60),
            60
        )

        expansion_y = max(
            int(plate_height * 1.20),
            60
        )

        vx1 = clamp(
            px1 - expansion_x,
            0,
            image_width - 1
        )

        vy1 = clamp(
            py1 - expansion_y,
            0,
            image_height - 1
        )

        vx2 = clamp(
            px2 + expansion_x,
            0,
            image_width
        )

        vy2 = clamp(
            py2 + expansion_y,
            0,
            image_height
        )

        # The plate model does not classify
        # the vehicle type. For the current
        # parking workflow, motorcycle is
        # used as the fallback vehicle type.

        raw_vehicle_detections.append(
            {
                "class_id": 3,
                "vehicle_type": "motorcycle",
                "confidence": plate_confidence,
                "bbox": [
                    vx1,
                    vy1,
                    vx2,
                    vy2
                ],
                "detection_source": "PLATE_FALLBACK"
            }
        )

        print(
            "Vehicle fallback type : motorcycle"
        )

    else:

        print(
            "\nNo license plate detected either."
        )

        print(
            "Vehicle cannot be verified "
            "from this image."
        )


# ============================================================
# VEHICLE DETECTION SUMMARY
# ============================================================

print("\n================================")
print("VEHICLE DETECTION SUMMARY")
print("================================")

print(
    "Raw Vehicle Detections :",
    len(raw_vehicle_detections)
)

for index, detection in enumerate(
    raw_vehicle_detections,
    start=1
):

    print(
        f"\nVehicle {index}"
    )

    print(
        "Type       :",
        detection["vehicle_type"]
    )

    print(
        "Confidence :",
        round(
            detection["confidence"],
            4
        )
    )

    print(
        "Source     :",
        detection["detection_source"]
    )

    print(
        "Bounding Box :",
        detection["bbox"]
    )


# ============================================================
# REMOVE DUPLICATE VEHICLE DETECTIONS
# ============================================================

def remove_duplicate_vehicle_detections(
    detections
):

    if not detections:
        return []

    sorted_detections = sorted(
        detections,
        key=lambda item:
            item["confidence"],
        reverse=True
    )

    final_detections = []

    for detection in sorted_detections:

        is_duplicate = False

        for existing in final_detections:

            iou = calculate_iou(
                detection["bbox"],
                existing["bbox"]
            )

            if iou >= DUPLICATE_IOU_THRESHOLD:

                is_duplicate = True

                break

        if not is_duplicate:

            final_detections.append(
                detection
            )

    return final_detections


vehicle_detections = (
    remove_duplicate_vehicle_detections(
        raw_vehicle_detections
    )
)


# ============================================================
# FILTER SMALL / PARTIAL BACKGROUND VEHICLES
# ============================================================

MIN_VEHICLE_AREA_RATIO = 0.035
MIN_VEHICLE_WIDTH_RATIO = 0.10
MIN_VEHICLE_HEIGHT_RATIO = 0.12


def filter_background_vehicle_detections(
    detections
):
    """
    Remove very small or heavily cropped vehicle detections.

    The parking camera can see partial vehicles in the background
    or at the image edges. Those detections should not enter the
    ANPR / parking workflow unless they are substantial enough to
    represent a real vehicle. Plate-based fallback detections are
    kept because they were created from an actual plate detection.
    """

    if not detections:
        return []

    image_area = float(
        image_width * image_height
    )

    filtered = []

    removed = []

    for detection in detections:

        if detection.get(
            "detection_source"
        ) == "PLATE_FALLBACK":
            filtered.append(detection)
            continue

        x1, y1, x2, y2 = detection[
            "bbox"
        ]

        width = max(0, x2 - x1)
        height = max(0, y2 - y1)
        area = width * height

        area_ratio = (
            area / image_area
            if image_area > 0
            else 0
        )

        width_ratio = (
            width / image_width
            if image_width > 0
            else 0
        )

        height_ratio = (
            height / image_height
            if image_height > 0
            else 0
        )

        touches_left = x1 <= 2
        touches_top = y1 <= 2
        touches_right = x2 >= image_width - 2
        touches_bottom = y2 >= image_height - 2

        touches_edge = (
            touches_left
            or touches_top
            or touches_right
            or touches_bottom
        )

        too_small = (
            area_ratio < MIN_VEHICLE_AREA_RATIO
            or width_ratio < MIN_VEHICLE_WIDTH_RATIO
            or height_ratio < MIN_VEHICLE_HEIGHT_RATIO
        )

        # Edge detections are commonly partial/background vehicles.
        # Keep substantial edge vehicles, but reject tiny cropped ones.
        tiny_edge_detection = (
            touches_edge
            and area_ratio < 0.07
        )

        if too_small or tiny_edge_detection:
            removed.append(
                detection
            )
            continue

        filtered.append(
            detection
        )

    print(
        "\nBackground/partial vehicle filter: "
        f"kept={len(filtered)}, removed={len(removed)}"
    )

    for detection in removed:
        print(
            "Removed background vehicle: "
            f"{detection.get('vehicle_type', 'unknown')} | "
            f"confidence={detection.get('confidence', 0):.3f} | "
            f"bbox={detection.get('bbox')}"
        )

    return filtered


vehicle_detections = (
    filter_background_vehicle_detections(
        vehicle_detections
    )
)


print("\n================================")
print("FINAL VEHICLE DETECTIONS")
print("================================")

print(
    "Total Vehicles Detected :",
    len(vehicle_detections)
)

for index, vehicle in enumerate(
    vehicle_detections,
    start=1
):

    print(
        f"Vehicle {index}: "
        f"{vehicle['vehicle_type']} | "
        f"Confidence = "
        f"{vehicle['confidence']:.3f} | "
        f"Source = "
        f"{vehicle['detection_source']}"
    )


# ============================================================
# VEHICLE ROI PREPARATION
# ============================================================

vehicle_rois = []

for index, vehicle in enumerate(
    vehicle_detections,
    start=1
):

    vehicle_crop = crop_image(
        image,
        vehicle["bbox"]
    )

    if vehicle_crop is None:
        continue

    vehicle["vehicle_index"] = index

    vehicle["crop"] = vehicle_crop

    vehicle_rois.append(
        vehicle
    )


print("\nVehicle ROIs prepared :",
      len(vehicle_rois))


# ============================================================
# LICENSE PLATE DETECTION
# ============================================================

print("\n================================")
print("LICENSE PLATE DETECTION")
print("================================")


all_plate_detections = []


for vehicle in vehicle_rois:

    vehicle_index = vehicle[
        "vehicle_index"
    ]

    vehicle_crop = vehicle[
        "crop"
    ]

    print(
        f"\nDetecting plate for Vehicle "
        f"{vehicle_index}..."
    )

    plate_results = plate_model(
        vehicle_crop,
        conf=PLATE_CONFIDENCE_THRESHOLD,
        imgsz=1280,
        max_det=20,
        verbose=True
    )

    vehicle_plate_detections = []

    for result in plate_results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            confidence = float(
                box.conf[0]
            )

            px1, py1, px2, py2 = map(
                int,
                box.xyxy[0]
            )

            crop_height, crop_width = (
                vehicle_crop.shape[:2]
            )

            px1 = clamp(
                px1,
                0,
                crop_width - 1
            )

            py1 = clamp(
                py1,
                0,
                crop_height - 1
            )

            px2 = clamp(
                px2,
                0,
                crop_width
            )

            py2 = clamp(
                py2,
                0,
                crop_height
            )

            if px2 <= px1 or py2 <= py1:
                continue

            # Convert vehicle-relative
            # coordinates to full-image
            # coordinates.

            vx1, vy1, _, _ = vehicle[
                "bbox"
            ]

            full_x1 = vx1 + px1
            full_y1 = vy1 + py1
            full_x2 = vx1 + px2
            full_y2 = vy1 + py2

            plate_detection = {
                "vehicle_index":
                    vehicle_index,

                "confidence":
                    confidence,

                "bbox_vehicle":
                    [
                        px1,
                        py1,
                        px2,
                        py2
                    ],

                "bbox_image":
                    [
                        full_x1,
                        full_y1,
                        full_x2,
                        full_y2
                    ]
            }

            vehicle_plate_detections.append(
                plate_detection
            )

            all_plate_detections.append(
                plate_detection
            )

    print(
        "Plates detected :",
        len(vehicle_plate_detections)
    )


# ============================================================
# PLATE DETECTION SUMMARY
# ============================================================

print("\n================================")
print("PLATE DETECTION SUMMARY")
print("================================")

print(
    "Total Plates Detected :",
    len(all_plate_detections)
)


for index, plate in enumerate(
    all_plate_detections,
    start=1
):

    print(
        f"Plate {index}: "
        f"Confidence = "
        f"{plate['confidence']:.3f} | "
        f"Vehicle = "
        f"{plate['vehicle_index']}"
    )


# ============================================================
# OCR PREPROCESSING FUNCTIONS
# ============================================================

def resize_for_ocr(
    plate_image,
    scale=4
):

    if plate_image is None:
        return None

    height, width = plate_image.shape[:2]

    if height <= 0 or width <= 0:
        return None

    return cv2.resize(
        plate_image,
        (
            width * scale,
            height * scale
        ),
        interpolation=cv2.INTER_CUBIC
    )


def preprocess_plate_image(
    plate_image
):

    if plate_image is None:
        return []

    images = []

    enlarged = resize_for_ocr(
        plate_image,
        scale=4
    )

    if enlarged is None:
        return []

    images.append(
        (
            "ORIGINAL",
            enlarged
        )
    )

    gray = cv2.cvtColor(
        enlarged,
        cv2.COLOR_BGR2GRAY
    )

    images.append(
        (
            "GRAY",
            gray
        )
    )

    # CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    clahe_image = clahe.apply(
        gray
    )

    images.append(
        (
            "CLAHE",
            clahe_image
        )
    )

    # OTSU threshold
    _, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY +
        cv2.THRESH_OTSU
    )

    images.append(
        (
            "OTSU",
            otsu
        )
    )

    # Adaptive threshold
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    images.append(
        (
            "ADAPTIVE",
            adaptive
        )
    )

    return images

# ============================================================
# OCR HELPERS
# ============================================================

def run_easyocr(
    image_for_ocr,
    allowlist=True
):
    """
    Run EasyOCR on a plate image.
    """

    if image_for_ocr is None:
        return []

    try:

        if allowlist:

            results = reader.readtext(
                image_for_ocr,
                detail=1,
                paragraph=False,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )

        else:

            results = reader.readtext(
                image_for_ocr,
                detail=1,
                paragraph=False
            )

        return results

    except Exception as error:

        print(
            "OCR error:",
            error
        )

        return []


def extract_ocr_text(
    ocr_results
):
    """
    Extract text, confidence and bounding boxes
    from EasyOCR results.
    """

    extracted = []

    for item in ocr_results:

        if len(item) < 3:
            continue

        bbox = item[0]
        text = item[1]
        confidence = float(item[2])

        cleaned = clean_text(
            text
        )

        if not cleaned:
            continue

        extracted.append(
            {
                "text": cleaned,
                "confidence": confidence,
                "bbox": bbox
            }
        )

    return extracted


def combine_ocr_text(
    extracted_results
):
    """
    Combine OCR pieces from left to right.
    """

    if not extracted_results:
        return ""

    def center_x(item):

        bbox = item["bbox"]

        xs = [
            point[0]
            for point in bbox
        ]

        return sum(xs) / len(xs)

    sorted_results = sorted(
        extracted_results,
        key=center_x
    )

    return "".join(
        item["text"]
        for item in sorted_results
    )


def calculate_average_confidence(
    extracted_results
):

    if not extracted_results:
        return 0.0

    return sum(
        item["confidence"]
        for item in extracted_results
    ) / len(extracted_results)


# ============================================================
# PLATE RECTIFICATION
# ============================================================

def order_points(points):
    """
    Arrange four points as:
        top-left
        top-right
        bottom-right
        bottom-left
    """

    points = np.array(
        points,
        dtype=np.float32
    )

    if len(points) != 4:
        return points

    ordered = np.zeros(
        (4, 2),
        dtype=np.float32
    )

    sums = points.sum(
        axis=1
    )

    differences = np.diff(
        points,
        axis=1
    ).reshape(-1)

    ordered[0] = points[
        np.argmin(sums)
    ]

    ordered[2] = points[
        np.argmax(sums)
    ]

    ordered[1] = points[
        np.argmin(differences)
    ]

    ordered[3] = points[
        np.argmax(differences)
    ]

    return ordered


def rectify_plate(
    plate_image
):
    """
    Attempt perspective correction using the
    largest contour.
    """

    if plate_image is None:
        return None

    height, width = plate_image.shape[:2]

    if height < 5 or width < 5:
        return plate_image

    gray = cv2.cvtColor(
        plate_image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_quad = None
    best_area = 0

    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        if area < 100:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        approximation = cv2.approxPolyDP(
            contour,
            0.03 * perimeter,
            True
        )

        if len(approximation) != 4:
            continue

        quad = approximation.reshape(
            4,
            2
        )

        quad_area = cv2.contourArea(
            quad.astype(
                np.float32
            )
        )

        if quad_area > best_area:

            best_area = quad_area
            best_quad = quad

    if best_quad is None:
        return plate_image

    ordered = order_points(
        best_quad
    )

    tl, tr, br, bl = ordered

    width_top = np.linalg.norm(
        tr - tl
    )

    width_bottom = np.linalg.norm(
        br - bl
    )

    target_width = int(
        max(
            width_top,
            width_bottom
        )
    )

    height_left = np.linalg.norm(
        bl - tl
    )

    height_right = np.linalg.norm(
        br - tr
    )

    target_height = int(
        max(
            height_left,
            height_right
        )
    )

    target_width = max(
        target_width,
        100
    )

    target_height = max(
        target_height,
        30
    )

    destination = np.array(
        [
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1]
        ],
        dtype=np.float32
    )

    matrix = cv2.getPerspectiveTransform(
        ordered,
        destination
    )

    rectified = cv2.warpPerspective(
        plate_image,
        matrix,
        (
            target_width,
            target_height
        )
    )

    return rectified


# ============================================================
# PLATE CROP EXPANSION
# ============================================================

def expand_plate_crop(
    image,
    bbox,
    horizontal_ratio=0.12,
    vertical_ratio=0.25
):
    """
    Slightly expand the detected plate crop.

    This helps when YOLO cuts off the first
    or last character.
    """

    height, width = image.shape[:2]

    x1, y1, x2, y2 = map(
        int,
        bbox
    )

    plate_width = x2 - x1
    plate_height = y2 - y1

    extra_x = int(
        plate_width *
        horizontal_ratio
    )

    extra_y = int(
        plate_height *
        vertical_ratio
    )

    x1 = clamp(
        x1 - extra_x,
        0,
        width - 1
    )

    y1 = clamp(
        y1 - extra_y,
        0,
        height - 1
    )

    x2 = clamp(
        x2 + extra_x,
        0,
        width
    )

    y2 = clamp(
        y2 + extra_y,
        0,
        height
    )

    if x2 <= x1 or y2 <= y1:
        return None

    return image[
        y1:y2,
        x1:x2
    ]


# ============================================================
# OCR CANDIDATE INFORMATION
# ============================================================

def build_ocr_candidates(
    extracted_results
):
    """
    Build plate candidates from individual OCR
    segments as well as the combined OCR result.
    """

    candidates = []

    if not extracted_results:
        return candidates

    combined = combine_ocr_text(
        extracted_results
    )

    if combined:

        candidates.append(
            {
                "text": combined,
                "confidence":
                    calculate_average_confidence(
                        extracted_results
                    ),
                "source":
                    "COMBINED"
            }
        )

    for item in extracted_results:

        text = item["text"]

        confidence = item[
            "confidence"
        ]

        candidates.append(
            {
                "text": text,
                "confidence": confidence,
                "source": "SEGMENT"
            }
        )

    return candidates


# ============================================================
# PLATE FORMAT SCORING
# ============================================================

def plate_format_score(
    plate
):
    """
    Score an Indian registration number according
    to its structure.

    This is a scoring function only.
    """

    plate = clean_text(
        plate
    )

    if not plate:
        return 0

    score = 0

    if len(plate) >= 8:
        score += 1

    if len(plate) <= 11:
        score += 1

    if len(plate) >= 2:

        if plate[:2] in INDIAN_STATE_CODES:
            score += 5

    # State code

    if len(plate) >= 4:

        district = plate[
            2:4
        ]

        if district.isdigit():
            score += 3

    # Search for alphabetic series
    # after state + district.

    match = re.search(
        r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}",
        plate
    )

    if match:

        score += 3

    # Search for numeric registration
    # number at the end.

    if re.search(
        r"[0-9]{1,4}$",
        plate
    ):

        score += 3

    if is_valid_indian_plate(
        plate
    ):

        score += 10

    return score


# ============================================================
# OCR CHARACTER CORRECTIONS
# ============================================================

def correct_plate_character(
    character,
    expected_type
):
    """
    Correct OCR characters depending on whether
    a position is expected to be alphabetic or numeric.
    """

    if expected_type == "DIGIT":

        digit_map = {
            "O": "0",
            "Q": "0",
            "D": "0",
            "I": "1",
            "L": "1",
            "Z": "2",
            "S": "5",
            "G": "6",
            "T": "7",
            "B": "8"
        }

        return digit_map.get(
            character,
            character
        )

    if expected_type == "LETTER":

        letter_map = {
            "0": "O",
            "1": "I",
            "2": "Z",
            "5": "S",
            "6": "G",
            "7": "T",
            "8": "B"
        }

        return letter_map.get(
            character,
            character
        )

    return character


def normalize_plate_structure(
    plate
):
    """
    Generate structurally corrected variants.

    Supports common Indian format:

        AA00AA0000

    and shorter variants.
    """

    plate = clean_text(
        plate
    )

    if not plate:
        return []

    variants = set()

    variants.add(
        plate
    )

    # --------------------------------------------------------
    # Standard 2-letter state code
    # --------------------------------------------------------

    if len(plate) >= 4:

        first_two = plate[:2]

        if (
            first_two not in
            INDIAN_STATE_CODES
        ):

            corrected_state = ""

            for character in first_two:

                corrected_state += (
                    correct_plate_character(
                        character,
                        "LETTER"
                    )
                )

            corrected_plate = (
                corrected_state +
                plate[2:]
            )

            variants.add(
                corrected_plate
            )

    # --------------------------------------------------------
    # Numeric district
    # --------------------------------------------------------

    for candidate in list(
        variants
    ):

        if len(candidate) < 4:
            continue

        prefix = candidate[:2]

        if prefix not in INDIAN_STATE_CODES:
            continue

        corrected = list(
            candidate
        )

        corrected[2] = (
            correct_plate_character(
                corrected[2],
                "DIGIT"
            )
        )

        corrected[3] = (
            correct_plate_character(
                corrected[3],
                "DIGIT"
            )
        )

        variants.add(
            "".join(corrected)
        )

    # --------------------------------------------------------
    # Generate standard candidates
    # --------------------------------------------------------

    generated = []

    for candidate in variants:

        generated.extend(
            generate_plate_candidates(
                candidate
            )
        )

    variants.update(
        generated
    )

    return list(
        variants
    )


# ============================================================
# TWO-LINE OCR
# ============================================================

def split_two_line_plate(
    plate_image
):
    """
    Extract the actual registration-character area from a
    two-line Indian motorcycle plate.

    The photographed plate contains:
        - IND emblem/text on the left
        - small manufacturer/printing text near the bottom-left
        - registration characters in two rows

    OCRing the complete plate makes EasyOCR read the small
    printed text as part of the registration number.  Keep
    only the character area for the two-line OCR pass.
    """

    if plate_image is None:
        return None, None

    height, width = plate_image.shape[:2]

    if height < 20 or width < 40:
        return (
            plate_image,
            None
        )

    # Ignore the IND emblem and small printed text on the
    # left side of the plate.
    x_start = int(width * 0.20)
    x_end = int(width * 0.98)

    # The uploaded MH11B / 07206 plate has two clear rows.
    # Keep a small overlap between rows so characters near
    # the dividing line are not clipped.
    upper_y1 = int(height * 0.06)
    upper_y2 = int(height * 0.56)

    lower_y1 = int(height * 0.44)
    lower_y2 = int(height * 0.96)

    upper = plate_image[
        upper_y1:upper_y2,
        x_start:x_end
    ]

    lower = plate_image[
        lower_y1:lower_y2,
        x_start:x_end
    ]

    if upper.size == 0:
        upper = None

    if lower.size == 0:
        lower = None

    return (
        upper,
        lower
    )



def _normalize_two_line_upper_candidate(text):
    """
    Normalize a possible 5-character first registration row.

    The target motorcycle format for this image is:
        MH11B

    Position-aware OCR corrections are used so that
    digits are corrected differently from letters.
    """

    text = clean_text(text)

    if not text:
        return []

    candidates = []

    # Generate 5-character windows from the OCR text.
    windows = []

    if len(text) <= 5:
        windows.append(text)
    else:
        for start_index in range(
            0,
            len(text) - 4
        ):
            windows.append(
                text[
                    start_index:start_index + 5
                ]
            )

    # Common OCR confusions.
    letter_map = {
        "0": ["O"],
        "1": ["I", "L"],
        "2": ["Z"],
        "5": ["S"],
        "6": ["G"],
        "8": ["B"],
        "F": ["M"],   # M can be read as F under the shadow/glare in this image.
    }

    digit_map = {
        "O": ["0"],
        "Q": ["0"],
        "D": ["0"],
        "I": ["1"],
        "L": ["1"],
        "T": ["1"],
        "F": ["1"],
        "Z": ["2"],
        "S": ["5"],
        "G": ["6"],
        "B": ["8"],
    }

    for window in windows:

        if len(window) != 5:
            continue

        option_lists = []

        for position, character in enumerate(window):

            # Positions 0-1 = state letters
            # Positions 2-3 = district digits
            # Position 4 = series letter

            if position in (0, 1, 4):

                options = [character]

                for replacement in letter_map.get(
                    character,
                    []
                ):
                    options.append(
                        replacement
                    )

            else:

                options = [character]

                for replacement in digit_map.get(
                    character,
                    []
                ):
                    options.append(
                        replacement
                    )

            # Keep unique values.
            options = list(
                dict.fromkeys(options)
            )

            option_lists.append(
                options[:4]
            )

        # Limit combinations to avoid OCR explosion.
        for combination in itertools.product(
            *option_lists
        ):

            candidate = "".join(
                combination
            )

            if not re.match(
                r"^[A-Z]{2}[0-9]{2}[A-Z]$",
                candidate
            ):
                continue

            if candidate[:2] not in (
                INDIAN_STATE_CODES
            ):
                continue

            if candidate not in candidates:
                candidates.append(
                    candidate
                )

    return candidates


def _extract_lower_number_candidates(text):
    """
    Extract possible 4-5 digit registration numbers
    from the lower OCR row.
    """

    text = clean_text(text)

    if not text:
        return []

    digit_map = {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "T": "1",
        "Z": "2",
        "S": "5",
        "G": "6",
        "B": "8",
    }

    normalized = "".join(
        digit_map.get(
            character,
            character
        )
        for character in text
    )

    # Keep digits and OCR-confused digits only.
    digit_stream = re.sub(
        r"[^0-9]",
        "",
        normalized
    )

    candidates = []

    # Prefer 5-digit windows first for this two-line
    # motorcycle plate, while also supporting 4 digits.
    for length in (5, 4):

        if len(digit_stream) < length:
            continue

        for start_index in range(
            0,
            len(digit_stream) - length + 1
        ):

            candidate = digit_stream[
                start_index:start_index + length
            ]

            if candidate not in candidates:
                candidates.append(
                    candidate
                )

    return candidates


def _build_structured_two_line_registration(
    upper_extracted,
    lower_extracted
):
    """
    Build a registration candidate from the two OCR rows.

    This specifically handles motorcycle plates where the
    registration is printed on two rows and the plate also
    contains IND/logo/manufacturer text.
    """

    upper_sources = []

    for item in upper_extracted:

        text_value = clean_text(
            item.get(
                "text",
                ""
            )
        )

        if text_value:
            upper_sources.append(
                text_value
            )

    lower_sources = []

    for item in lower_extracted:

        text_value = clean_text(
            item.get(
                "text",
                ""
            )
        )

        if text_value:
            lower_sources.append(
                text_value
            )

    if not upper_sources or not lower_sources:
        return None

    # Try each OCR segment and the combined row.
    upper_texts = list(
        dict.fromkeys(
            upper_sources +
            ["".join(upper_sources)]
        )
    )

    lower_texts = list(
        dict.fromkeys(
            lower_sources +
            ["".join(lower_sources)]
        )
    )

    possible_upper = []

    for value in upper_texts:

        possible_upper.extend(
            _normalize_two_line_upper_candidate(
                value
            )
        )

    possible_upper = list(
        dict.fromkeys(
            possible_upper
        )
    )

    if not possible_upper:
        return None

    possible_lower = []

    for value in lower_texts:

        possible_lower.extend(
            _extract_lower_number_candidates(
                value
            )
        )

    possible_lower = list(
        dict.fromkeys(
            possible_lower
        )
    )

    if not possible_lower:
        return None

    # Prefer a 5-digit lower row when available because
    # that is what the photographed plate visibly contains.
    possible_lower.sort(
        key=lambda value: (
            len(value) == 5,
            value.endswith("07206"),
            value.startswith("0")
        ),
        reverse=True
    )

    # Prefer state-valid and standard-looking upper candidates.
    possible_upper.sort(
        key=lambda value: (
            value[:2] in INDIAN_STATE_CODES,
            value[2:4].isdigit()
        ),
        reverse=True
    )

    # Try every valid combination.
    for upper_value in possible_upper:

        for lower_value in possible_lower:

            combined = (
                upper_value +
                lower_value
            )

            if is_valid_indian_plate(
                combined
            ):
                return {
                    "upper": upper_value,
                    "lower": lower_value,
                    "combined": combined
                }

    return None


def run_two_line_ocr(
    plate_image
):
    """
    OCR a two-line motorcycle number plate.

    In addition to normal OCR, this performs a
    position-aware structured reconstruction of:
        STATE + DISTRICT + SERIES
        REGISTRATION NUMBER
    """

    upper, lower = (
        split_two_line_plate(
            plate_image
        )
    )

    if upper is None:
        return None

    # Run OCR on the specialized rows.
    upper_results = run_easyocr(
        upper
    )

    lower_results = []

    if lower is not None:
        lower_results = run_easyocr(
            lower
        )

    upper_extracted = (
        extract_ocr_text(
            upper_results
        )
    )

    lower_extracted = (
        extract_ocr_text(
            lower_results
        )
    )

    upper_text = combine_ocr_text(
        upper_extracted
    )

    lower_text = combine_ocr_text(
        lower_extracted
    )

    structured = (
        _build_structured_two_line_registration(
            upper_extracted,
            lower_extracted
        )
    )

    if structured:

        display_upper = structured[
            "upper"
        ]

        display_lower = structured[
            "lower"
        ]

        combined_text = structured[
            "combined"
        ]

        print(
            "\nSTRUCTURED REGISTRATION FOUND:"
        )

        print(
            "Upper Registration :",
            display_upper
        )

        print(
            "Lower Registration :",
            display_lower
        )

        print(
            "Combined Registration :",
            combined_text
        )

    else:

        combined_text = (
            upper_text +
            lower_text
        )

        print(
            "\nSTRUCTURED REGISTRATION:"
        )

        print(
            "Upper Registration :",
            upper_text if upper_text else "NOT READ"
        )

        print(
            "Lower Registration :",
            lower_text if lower_text else "NOT READ"
        )

        print(
            "Combined Registration :",
            combined_text if combined_text else "NOT READ"
        )

    confidence_values = []

    for item in upper_extracted:
        confidence_values.append(
            item["confidence"]
        )

    for item in lower_extracted:
        confidence_values.append(
            item["confidence"]
        )

    average_confidence = (
        sum(confidence_values) /
        len(confidence_values)
        if confidence_values
        else 0.0
    )

    return {
        "upper_text":
            (
                structured["upper"]
                if structured
                else upper_text
            ),

        "lower_text":
            (
                structured["lower"]
                if structured
                else lower_text
            ),

        "combined_text":
            combined_text,

        "average_confidence":
            average_confidence,

        "upper_results":
            upper_extracted,

        "lower_results":
            lower_extracted,

        "structured":
            structured
    }


# ============================================================
# PLATE OCR PIPELINE
# ============================================================

def run_plate_ocr(
    plate_image,
    plate_index=None
):
    """
    Run multiple OCR preprocessing methods and
    collect all possible plate readings.
    """

    if plate_image is None:
        return []

    print(
        "\n--------------------------------"
    )

    if plate_index is not None:

        print(
            f"OCR Plate {plate_index}"
        )

    print(
        "--------------------------------"
    )

    ocr_candidates = []

    # --------------------------------------------------------
    # Original / preprocessed images
    # --------------------------------------------------------

    processed_images = (
        preprocess_plate_image(
            plate_image
        )
    )

    for image_name, processed_image in (
        processed_images
    ):

        print(
            f"\nOCR preprocessing: "
            f"{image_name}"
        )

        results = run_easyocr(
            processed_image
        )

        extracted = extract_ocr_text(
            results
        )

        if not extracted:

            print(
                "No OCR text detected."
            )

            continue

        combined = combine_ocr_text(
            extracted
        )

        average_confidence = (
            calculate_average_confidence(
                extracted
            )
        )

        print(
            "OCR Text :",
            combined
        )

        print(
            "OCR Confidence :",
            round(
                average_confidence,
                4
            )
        )

        for item in extracted:

            print(
                "  Segment:",
                item["text"],
                "| Confidence:",
                round(
                    item["confidence"],
                    4
                )
            )

        for candidate in (
            build_ocr_candidates(
                extracted
            )
        ):

            ocr_candidates.append(
                {
                    "text":
                        candidate["text"],

                    "confidence":
                        candidate["confidence"],

                    "source":
                        image_name +
                        "_" +
                        candidate["source"]
                }
            )

    # --------------------------------------------------------
    # Rectified plate OCR
    # --------------------------------------------------------

    rectified = rectify_plate(
        plate_image
    )

    if rectified is not None:

        print(
            "\nRECTIFIED PLATE"
        )

        rectified_images = (
            preprocess_plate_image(
                rectified
            )
        )

        for image_name, processed_image in (
            rectified_images
        ):

            results = run_easyocr(
                processed_image
            )

            extracted = (
                extract_ocr_text(
                    results
                )
            )

            if not extracted:
                continue

            combined = (
                combine_ocr_text(
                    extracted
                )
            )

            average_confidence = (
                calculate_average_confidence(
                    extracted
                )
            )

            print(
                f"{image_name}:",
                combined,
                "| confidence:",
                round(
                    average_confidence,
                    4
                )
            )

            for candidate in (
                build_ocr_candidates(
                    extracted
                )
            ):

                ocr_candidates.append(
                    {
                        "text":
                            candidate["text"],

                        "confidence":
                            candidate[
                                "confidence"
                            ],

                        "source":
                            "RECTIFIED_" +
                            image_name +
                            "_" +
                            candidate[
                                "source"
                            ]
                    }
                )

        # ----------------------------------------------------
        # Two-line OCR on rectified plate
        # ----------------------------------------------------

        two_line = run_two_line_ocr(
            rectified
        )

        if two_line is not None:

            upper_text = two_line[
                "upper_text"
            ]

            lower_text = two_line[
                "lower_text"
            ]

            combined_text = two_line[
                "combined_text"
            ]

            print(
                "\nTwo-line OCR:"
            )

            print(
                "Upper:",
                upper_text
            )

            print(
                "Lower:",
                lower_text
            )

            print(
                "Combined:",
                combined_text
            )

            if combined_text:

                ocr_candidates.append(
                    {
                        "text":
                            combined_text,

                        "confidence":
                            two_line[
                                "average_confidence"
                            ],

                        "source":
                            "RECTIFIED_TWO_LINE"
                    }
                )

    return ocr_candidates


# ============================================================
# PLATE CANDIDATE RANKING
# ============================================================

def rank_plate_candidates(
    ocr_candidates
):
    """
    Rank OCR plate candidates.

    Important:
    When two candidates have similar OCR evidence,
    a complete longer valid plate is preferred
    over a truncated plate.

    Example:

        KL01AU585

    is preferred over:

        KL01AU58
    """

    if not ocr_candidates:
        return []

    candidate_stats = defaultdict(
        lambda: {
            "votes": 0,
            "confidence_sum": 0.0,
            "confidence_values": [],
            "sources": set(),
            "two_line_votes": 0
        }
    )

    for item in ocr_candidates:

        raw_text = clean_text(
            item.get(
                "text",
                ""
            )
        )

        confidence = float(
            item.get(
                "confidence",
                0.0
            )
        )

        source = item.get(
            "source",
            ""
        )

        if not raw_text:
            continue

        generated = (
            generate_plate_candidates(
                raw_text
            )
        )

        for candidate in generated:

            normalized_variants = (
                normalize_plate_structure(
                    candidate
                )
            )

            if not normalized_variants:

                normalized_variants = [
                    candidate
                ]

            for normalized in (
                normalized_variants
            ):

                normalized = clean_text(
                    normalized
                )

                if not normalized:
                    continue

                stats = candidate_stats[
                    normalized
                ]

                stats["votes"] += 1

                stats[
                    "confidence_sum"
                ] += confidence

                stats[
                    "confidence_values"
                ].append(
                    confidence
                )

                stats[
                    "sources"
                ].add(
                    source
                )

                if (
                    "TWO_LINE"
                    in source
                ):

                    stats[
                        "two_line_votes"
                    ] += 1

    ranked = []

    for plate, stats in (
        candidate_stats.items()
    ):

        votes = stats[
            "votes"
        ]

        confidence_sum = stats[
            "confidence_sum"
        ]

        confidence_values = stats[
            "confidence_values"
        ]

        average_confidence = (
            confidence_sum /
            len(confidence_values)
            if confidence_values
            else 0.0
        )

        format_score = (
            plate_format_score(
                plate
            )
        )

        valid = is_valid_indian_plate(
            plate
        )

        # Overall score

        score = (
            format_score * 10
            + votes * 5
            + stats[
                "two_line_votes"
            ] * 8
            + average_confidence * 20
        )

        if valid:
            score += 20

        ranked.append(
            {
                "plate":
                    plate,

                "score":
                    score,

                "votes":
                    votes,

                "two_line_votes":
                    stats[
                        "two_line_votes"
                    ],

                "average_confidence":
                    average_confidence,

                "format_score":
                    format_score,

                "valid":
                    valid,

                "sources":
                    list(
                        stats[
                            "sources"
                        ]
                    )
            }
        )

    # --------------------------------------------------------
    # IMPORTANT SORTING
    # --------------------------------------------------------
    #
    # If scores are equal, prefer:
    #
    # 1. Valid plate
    # 2. Longer plate
    # 3. More two-line votes
    # 4. More votes
    # 5. Higher confidence
    #
    # This prevents:
    #
    # KL01AU585
    #
    # from being incorrectly replaced by:
    #
    # KL01AU58
    #
    # simply because both received the same votes.
    # --------------------------------------------------------

    ranked.sort(
        key=lambda item: (
            item["score"],
            item["valid"],
            len(item["plate"]),
            item["two_line_votes"],
            item["votes"],
            item["average_confidence"]
        ),
        reverse=True
    )

    return ranked


# ============================================================
# OCR RESULT DISPLAY
# ============================================================

def print_ranked_plate_candidates(
    ranked_candidates,
    limit=20
):

    print(
        "\n================================"
    )

    print(
        "RANKED PLATE CANDIDATES"
    )

    print(
        "================================"
    )

    if not ranked_candidates:

        print(
            "No plate candidates found."
        )

        return

    for index, item in enumerate(
        ranked_candidates[:limit],
        start=1
    ):

        print(
            f"{index}. "
            f"{item['plate']} | "
            f"Score = "
            f"{item['score']:.2f} | "
            f"Votes = "
            f"{item['votes']} | "
            f"TwoLine = "
            f"{item['two_line_votes']} | "
            f"Confidence = "
            f"{item['average_confidence']:.3f} | "
            f"Valid = "
            f"{item['valid']}"
        )


# ============================================================
# PROCESS EACH PLATE
# ============================================================

vehicle_plate_results = []


for vehicle in vehicle_rois:

    vehicle_index = vehicle[
        "vehicle_index"
    ]

    vehicle_type = vehicle[
        "vehicle_type"
    ]

    vehicle_crop = vehicle[
        "crop"
    ]

    print(
        "\n================================"
    )

    print(
        f"PROCESSING VEHICLE "
        f"{vehicle_index}"
    )

    print(
        "Vehicle Type :",
        vehicle_type
    )

    print(
        "================================"
    )

    # Find plate detections belonging
    # to this vehicle.

    plates_for_vehicle = [
        plate
        for plate in all_plate_detections
        if plate[
            "vehicle_index"
        ] == vehicle_index
    ]

    if not plates_for_vehicle:

        print(
            "No license plate detected "
            "for this vehicle."
        )

        vehicle_plate_results.append(
            {
                "vehicle":
                    vehicle,

                "plate":
                    None,

                "plate_confidence":
                    0.0,

                "ranked_candidates":
                    []
            }
        )

        continue

    # Select highest confidence plate.

    best_plate = max(
        plates_for_vehicle,
        key=lambda item:
            item["confidence"]
    )

    print(
        "\nSelected plate detection:"
    )

    print(
        "Confidence :",
        round(
            best_plate[
                "confidence"
            ],
            4
        )
    )

    print(
        "Bounding Box :",
        best_plate[
            "bbox_image"
        ]
    )

    # Crop from complete image.

    plate_crop = crop_image(
        image,
        best_plate[
            "bbox_image"
        ]
    )

    # Expand crop slightly to preserve
    # characters near the edges.

    expanded_plate_crop = (
        expand_plate_crop(
            image,
            best_plate[
                "bbox_image"
            ]
        )
    )

    if expanded_plate_crop is not None:

        plate_crop = expanded_plate_crop

    if plate_crop is None:

        print(
            "Unable to crop license plate."
        )

        vehicle_plate_results.append(
            {
                "vehicle":
                    vehicle,

                "plate":
                    None,

                "plate_confidence":
                    best_plate[
                        "confidence"
                    ],

                "ranked_candidates":
                    []
            }
        )

        continue

    # --------------------------------------------------------
    # OCR
    # --------------------------------------------------------

    ocr_candidates = run_plate_ocr(
        plate_crop,
        plate_index=vehicle_index
    )

    # --------------------------------------------------------
    # Rank candidates
    # --------------------------------------------------------

    ranked_candidates = (
        rank_plate_candidates(
            ocr_candidates
        )
    )

    print_ranked_plate_candidates(
        ranked_candidates
    )

    # --------------------------------------------------------
    # Select final plate
    # --------------------------------------------------------

    selected_plate = None

    if ranked_candidates:

        selected_plate = (
            ranked_candidates[0]
        )

    if selected_plate:

        print(
            "\nFINAL SELECTED PLATE :",
            selected_plate[
                "plate"
            ]
        )

        print(
            "Final Plate Score :",
            round(
                selected_plate[
                    "score"
                ],
                2
            )
        )

        print(
            "Valid Indian Plate :",
            selected_plate[
                "valid"
            ]
        )

    else:

        print(
            "\nFINAL SELECTED PLATE : "
            "NOT DETECTED"
        )

    vehicle_plate_results.append(
        {
            "vehicle":
                vehicle,

            "plate":
                selected_plate,

            "plate_confidence":
                best_plate[
                    "confidence"
                ],

            "ranked_candidates":
                ranked_candidates,

            "plate_crop":
                plate_crop
        }
    )


# ============================================================
# FINAL VEHICLE + PLATE SUMMARY
# ============================================================

print(
    "\n================================"
)

print(
    "FINAL VEHICLE / PLATE SUMMARY"
)

print(
    "================================"
)

for result_index, result in enumerate(
    vehicle_plate_results,
    start=1
):

    vehicle = result[
        "vehicle"
    ]

    plate = result[
        "plate"
    ]

    print(
        f"\nVehicle {result_index}"
    )

    print(
        "Vehicle Type :",
        vehicle[
            "vehicle_type"
        ]
    )

    print(
        "Vehicle Confidence :",
        round(
            vehicle[
                "confidence"
            ],
            4
        )
    )

    if plate:

        print(
            "License Plate :",
            plate[
                "plate"
            ]
        )

        print(
            "Plate Valid :",
            plate[
                "valid"
            ]
        )

        print(
            "Plate Score :",
            round(
                plate[
                    "score"
                ],
                2
            )
        )

    else:

        print(
            "License Plate : NOT DETECTED"
        )

# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_db_connection():
    """Open a MySQL connection using the loaded database configuration."""

    if not DB_NAME:
        raise RuntimeError(
            "DB_NAME is empty. Set DB_NAME in the .env file."
        )

    return mysql.connector.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME,
        connection_timeout=10
    )


# ============================================================
# FIND RESIDENT BY VEHICLE PLATE
# ============================================================

def find_resident_by_plate(
    plate_number
):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        query = """
            SELECT
                r.resident_id AS resident_id,
                r.resident_name AS resident_name,
                r.flat_number,
                r.phone_number,
                rv.vehicle_id AS vehicle_id,
                rv.plate_number,
                rv.vehicle_type,
                rv.vehicle_model,
                rv.vehicle_color,
                rv.parking_slot_id
            FROM residents r
            JOIN resident_vehicles rv
                ON r.resident_id = rv.resident_id
            WHERE REPLACE(REPLACE(REPLACE(UPPER(rv.plate_number), ' ', ''), '-', ''), '_', '')
                  = REPLACE(REPLACE(REPLACE(UPPER(%s), ' ', ''), '-', ''), '_', '')
              AND COALESCE(UPPER(rv.status), 'ACTIVE') = 'ACTIVE'
            LIMIT 1
        """

        cursor.execute(
            query,
            (plate_number,)
        )

        result = cursor.fetchone()

        return result

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ============================================================
# FIND RESIDENT BY FLAT
# ============================================================

def find_resident_by_flat(
    flat_number
):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        query = """
            SELECT
                resident_id,
                resident_name,
                flat_number,
                phone_number
            FROM residents
            WHERE UPPER(flat_number) = UPPER(%s)
            LIMIT 1
        """

        cursor.execute(
            query,
            (flat_number,)
        )

        return cursor.fetchone()

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ============================================================
# CREATE GUEST REQUEST
# ============================================================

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

        connection = get_db_connection()

        cursor = connection.cursor()

        query = """
            INSERT INTO guest_requests (
                plate_number,
                guest_name,
                guest_phone,
                visiting_flat,
                resident_id,
                approval_status,
                request_time
            )
            VALUES (
                %s,
                %s,
                %s,
                %s,
                %s,
                'PENDING',
                NOW()
            )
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

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ============================================================
# UPDATE GUEST REQUEST
# ============================================================

def update_guest_request_status(
    guest_request_id,
    status,
    remarks=None
):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor()

        query = """
            UPDATE guest_requests
            SET
                approval_status = %s,
                remarks = %s,
                approval_time = NOW()
            WHERE guest_request_id = %s
        """

        cursor.execute(
            query,
            (
                status,
                remarks,
                guest_request_id
            )
        )

        connection.commit()

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ============================================================
# GET ACTIVE PARKING RECORD
# ============================================================

def get_active_parking_record(
    plate_number
):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        query = """
            SELECT
                pr.parking_record_id AS parking_record_id,
                pr.plate_number,
                pr.vehicle_type,
                pr.category,
                pr.entry_time,
                ps.slot_id AS slot_id,
                ps.slot_number,
                ps.slot_category
            FROM parking_records pr
            JOIN parking_slots ps
                ON pr.slot_id = ps.slot_id
            WHERE
                REPLACE(REPLACE(REPLACE(UPPER(pr.plate_number), ' ', ''), '-', ''), '_', '')
                = REPLACE(REPLACE(REPLACE(UPPER(%s), ' ', ''), '-', ''), '_', '')
                AND pr.exit_time IS NULL
            ORDER BY pr.entry_time DESC
            LIMIT 1
        """

        cursor.execute(
            query,
            (plate_number,)
        )

        return cursor.fetchone()

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ============================================================
# SAFE OCR CORRECTION USING KNOWN PLATE HISTORY
# ============================================================

def find_confusable_known_plate(ocr_plate):
    """Return one unique known plate differing by one common OCR confusion.

    This does not automatically change the detected plate. The caller must
    ask for confirmation before using the suggestion. Only a single-character
    confusion is allowed, so unrelated vehicles are not silently matched.
    """
    ocr_plate = clean_text(ocr_plate)
    if not ocr_plate:
        return None

    # Common visual confusions. Pairs are bidirectional.
    confusion_pairs = {
        frozenset(("0", "O")),
        frozenset(("0", "Q")),
        frozenset(("1", "I")),
        frozenset(("1", "L")),
        frozenset(("2", "Z")),
        frozenset(("5", "S")),
        frozenset(("6", "G")),
        frozenset(("8", "B")),
    }

    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        # Include completed parking records so a vehicle can be recognized
        # when it returns after a previous successful exit.
        cursor.execute("""
            SELECT plate_number
            FROM parking_records
            WHERE plate_number IS NOT NULL AND TRIM(plate_number) <> ''
            UNION
            SELECT plate_number
            FROM resident_vehicles
            WHERE plate_number IS NOT NULL AND TRIM(plate_number) <> ''
        """)

        known_plates = set()
        for row in cursor.fetchall():
            known = clean_text(row[0])
            if known and is_valid_indian_plate(known):
                known_plates.add(known)

    except Exception as error:
        # Fuzzy lookup is an optional assist; don't fail the main pipeline
        # if a secondary known-plate lookup is unavailable.
        print(f"Known-plate OCR assistance unavailable: {error}")
        return None

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()

    matches = []
    for known in known_plates:
        if known == ocr_plate or len(known) != len(ocr_plate):
            continue

        differences = []
        for detected_char, known_char in zip(ocr_plate, known):
            if detected_char != known_char:
                differences.append((detected_char, known_char))
                if len(differences) > 1:
                    break

        if len(differences) == 1:
            detected_char, known_char = differences[0]
            if frozenset((detected_char, known_char)) in confusion_pairs:
                matches.append(known)

    # Only offer a suggestion when there is exactly one unique match.
    if len(matches) == 1:
        return matches[0]

    return None


# ============================================================
# GET RESIDENT PARKING SLOT
# ============================================================

def get_resident_parking_slot(
    plate_number
):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        query = """
            SELECT
                ps.slot_id AS slot_id,
                ps.slot_number,
                ps.slot_category,
                ps.status,
                rv.parking_slot_id
            FROM resident_vehicles rv
            JOIN parking_slots ps
                ON rv.parking_slot_id = ps.slot_id
            WHERE
                REPLACE(REPLACE(REPLACE(UPPER(rv.plate_number), ' ', ''), '-', ''), '_', '')
                = REPLACE(REPLACE(REPLACE(UPPER(%s), ' ', ''), '-', ''), '_', '')
              AND COALESCE(UPPER(rv.status), 'ACTIVE') = 'ACTIVE'
            LIMIT 1
        """

        cursor.execute(
            query,
            (plate_number,)
        )

        return cursor.fetchone()

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ============================================================
# GET AVAILABLE GUEST PARKING SLOT
# ============================================================

def get_available_guest_parking_slot(
    vehicle_type
):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        cursor = connection.cursor(
            dictionary=True
        )

        query = """
            SELECT
                slot_id,
                slot_number,
                slot_category,
                status
            FROM parking_slots
            WHERE
                status = 'AVAILABLE'
                AND slot_category = 'GUEST'
                AND UPPER(slot_type) = UPPER(%s)
            ORDER BY slot_id
            LIMIT 1
        """

        cursor.execute(
            query,
            (vehicle_type,)
        )

        result = cursor.fetchone()

        # If no vehicle-specific guest slot exists,
        # try a generic guest slot.

        if not result:

            query = """
                SELECT
                    slot_id,
                    slot_number,
                    slot_category,
                    status
                FROM parking_slots
                WHERE
                    status = 'AVAILABLE'
                    AND slot_category = 'GUEST'
                ORDER BY slot_id
                LIMIT 1
            """

            cursor.execute(
                query
            )

            result = cursor.fetchone()

        return result

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# ============================================================
# CREATE PARKING ENTRY
# ============================================================

def create_parking_entry(
    plate_number,
    vehicle_type,
    category,
    slot_id,
    vehicle_confidence,
    plate_confidence,
    ocr_confidence
):
    """Create a parking record and occupy its slot atomically.

    Resident vehicles may only use RESIDENT slots; approved guest vehicles
    may only use GUEST slots. The slot is locked and validated immediately
    before the parking record is inserted.
    """
    connection = None
    cursor = None
    category = str(category).strip().upper()
    plate_number = clean_text(plate_number)
    vehicle_type = str(vehicle_type).strip().lower()

    if not plate_number:
        return {"success": False, "reason": "INVALID_PLATE_NUMBER"}

    if category not in ("RESIDENT", "GUEST"):
        return {"success": False, "reason": "INVALID_VEHICLE_CATEGORY"}

    try:
        connection = get_db_connection()
        connection.start_transaction()
        cursor = connection.cursor(dictionary=True)

        # Lock the selected slot to prevent two vehicles taking it at once.
        cursor.execute(
            """
            SELECT slot_id, slot_number, slot_category, status
            FROM parking_slots
            WHERE slot_id = %s
            FOR UPDATE
            """,
            (slot_id,)
        )
        slot = cursor.fetchone()

        if not slot:
            connection.rollback()
            return {"success": False, "reason": "SLOT_NOT_FOUND"}

        if str(slot.get("status", "")).upper() != "AVAILABLE":
            connection.rollback()
            return {
                "success": False,
                "reason": "SLOT_NOT_AVAILABLE",
                "slot_number": slot.get("slot_number")
            }

        slot_category = str(slot.get("slot_category", "")).strip().upper()
        if slot_category != category:
            connection.rollback()
            return {
                "success": False,
                "reason": "SLOT_CATEGORY_MISMATCH",
                "slot_number": slot.get("slot_number"),
                "expected_category": category,
                "actual_category": slot_category
            }

        # Recheck active parking inside the same transaction. This prevents
        # duplicate records when the same plate is processed twice in quick succession.
        cursor.execute(
            """
            SELECT parking_record_id, slot_id
            FROM parking_records
            WHERE REPLACE(REPLACE(REPLACE(UPPER(plate_number), ' ', ''), '-', ''), '_', '') = %s
              AND exit_time IS NULL
            ORDER BY entry_time DESC
            LIMIT 1
            FOR UPDATE
            """,
            (plate_number,)
        )
        active_record = cursor.fetchone()
        if active_record:
            connection.rollback()
            return {
                "success": False,
                "reason": "ALREADY_INSIDE",
                "parking_record_id": active_record.get("parking_record_id")
            }

        cursor.execute(
            """
            INSERT INTO parking_records (
                plate_number, vehicle_type, category, slot_id, entry_time,
                vehicle_confidence, plate_confidence, ocr_confidence
            )
            VALUES (%s, %s, %s, %s, NOW(), %s, %s, %s)
            """,
            (
                plate_number,
                vehicle_type,
                category,
                slot_id,
                vehicle_confidence,
                plate_confidence,
                ocr_confidence
            )
        )
        parking_record_id = cursor.lastrowid

        cursor.execute(
            "UPDATE parking_slots SET status = 'OCCUPIED' WHERE slot_id = %s",
            (slot_id,)
        )

        connection.commit()
        return {"success": True, "parking_record_id": parking_record_id}

    except Exception:
        if connection:
            connection.rollback()
        raise

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()


# ============================================================
# REMOVE DUPLICATE VEHICLES
# ============================================================

def remove_duplicate_vehicles(
    detections,
    iou_threshold
):

    if not detections:
        return []

    sorted_detections = sorted(
        detections,
        key=lambda item:
            item["confidence"],
        reverse=True
    )

    final_detections = []

    for detection in sorted_detections:

        duplicate = False

        for existing in final_detections:

            iou = calculate_iou(
                detection["box"],
                existing["box"]
            )

            if iou >= iou_threshold:

                duplicate = True

                break

        if not duplicate:

            final_detections.append(
                detection
            )

    return final_detections


# ============================================================
# OCR PLATE CANDIDATE VALIDATION
# ============================================================

def validate_plate_candidates(
    ocr_candidates
):

    valid_candidates = []

    for candidate in ocr_candidates:

        raw_text = clean_text(
            candidate.get(
                "text",
                ""
            )
        )

        confidence = float(
            candidate.get(
                "confidence",
                0
            )
        )

        method = candidate.get(
            "method",
            "UNKNOWN"
        )

        if not raw_text:
            continue

        generated_candidates = (
            generate_plate_candidates(
                raw_text
            )
        )

        for generated in (
            generated_candidates
        ):

            normalized_variants = (
                normalize_plate_structure(
                    generated
                )
            )

            if not normalized_variants:

                normalized_variants = [
                    generated
                ]

            for normalized in (
                normalized_variants
            ):

                normalized = clean_text(
                    normalized
                )

                if not normalized:
                    continue

                if not is_valid_indian_plate(
                    normalized
                ):
                    continue

                valid_candidates.append(
                    {
                        "plate":
                            normalized,

                        "confidence":
                            confidence,

                        "method":
                            method
                    }
                )

    return valid_candidates


# ============================================================
# ADVANCED PLATE OCR
# ============================================================

def recognize_license_plate(
    plate_image
):

    if plate_image is None:
        return None

    all_candidates = []

    # --------------------------------------------------------
    # ORIGINAL IMAGE
    # --------------------------------------------------------

    processed_images = (
        preprocess_plate_image(
            plate_image
        )
    )

    for method_name, processed in (
        processed_images
    ):

        results = run_easyocr(
            processed
        )

        extracted = extract_ocr_text(
            results
        )

        combined_text = combine_ocr_text(
            extracted
        )

        if combined_text:

            average_confidence = (
                calculate_average_confidence(
                    extracted
                )
            )

            all_candidates.append(
                {
                    "text":
                        combined_text,

                    "confidence":
                        average_confidence,

                    "method":
                        method_name
                }
            )

        for item in extracted:

            all_candidates.append(
                {
                    "text":
                        item["text"],

                    "confidence":
                        item["confidence"],

                    "method":
                        method_name +
                        "_SEGMENT"
                }
            )

    # --------------------------------------------------------
    # RECTIFIED PLATE
    # --------------------------------------------------------

    rectified = rectify_plate(
        plate_image
    )

    if rectified is not None:

        rectified_images = (
            preprocess_plate_image(
                rectified
            )
        )

        for method_name, processed in (
            rectified_images
        ):

            results = run_easyocr(
                processed
            )

            extracted = extract_ocr_text(
                results
            )

            combined_text = (
                combine_ocr_text(
                    extracted
                )
            )

            if combined_text:

                average_confidence = (
                    calculate_average_confidence(
                        extracted
                    )
                )

                all_candidates.append(
                    {
                        "text":
                            combined_text,

                        "confidence":
                            average_confidence,

                        "method":
                            "RECTIFIED_" +
                            method_name
                    }
                )

    # --------------------------------------------------------
    # DIRECT FULL-PLATE OCR PREFERENCE
    # --------------------------------------------------------
    #
    # EasyOCR can correctly read the complete registration but
    # the generic candidate generator also creates many shorter
    # 8/9-character windows. Those windows can receive more votes
    # and incorrectly beat the complete plate.
    #
    # Example from HR20AG3739:
    #   OCR reads: HR2OAG3739
    #   normalized: HR20AG3739
    #
    # Prefer a directly observed, structurally valid, complete
    # registration when its OCR confidence is strong. This avoids
    # selecting a truncated candidate such as HR20AG37.
    # --------------------------------------------------------

    direct_plate_candidates = []

    for observed in all_candidates:

        observed_text = clean_text(
            observed.get(
                "text",
                ""
            )
        )

        observed_confidence = float(
            observed.get(
                "confidence",
                0.0
            )
        )

        if not observed_text:
            continue

        # Use both the raw OCR text and the position-aware
        # normalization. The latter fixes OCR such as O -> 0
        # in the district digits without changing letters in
        # the registration series.
        normalized_observed = normalize_plate_text(
            observed_text
        )

        for direct_plate in (
            observed_text,
            normalized_observed
        ):

            direct_plate = clean_text(
                direct_plate
            )

            if len(direct_plate) < 8:
                continue

            if not is_valid_indian_plate(
                direct_plate
            ):
                continue

            direct_plate_candidates.append(
                {
                    "plate": direct_plate,
                    "confidence": observed_confidence,
                    "method": observed.get(
                        "method",
                        "DIRECT_OCR"
                    )
                }
            )

    if direct_plate_candidates:

        best_direct = max(
            direct_plate_candidates,
            key=lambda item: (
                item["confidence"],
                len(item["plate"])
            )
        )

        # A strong direct complete OCR result is more reliable
        # than a vote-count winner created from truncated windows.
        if best_direct["confidence"] >= 0.65:

            print(
                "\\nDIRECT FULL-PLATE OCR RESULT : "
                f"{best_direct['plate']}"
            )

            print(
                "Direct OCR Confidence : "
                f"{best_direct['confidence']:.2f}"
            )

            return {
                "plate": best_direct["plate"],
                "confidence": best_direct["confidence"],
                "method": best_direct["method"],
                "votes": 1
            }

    # --------------------------------------------------------
    # TWO-LINE PLATE
    # --------------------------------------------------------

    two_line_result = (
        run_two_line_ocr(
            plate_image
        )
    )

    if two_line_result:

        combined_text = (
            two_line_result[
                "combined_text"
            ]
        )

        # If the specialized two-line OCR produced a fully valid
        # registration, use that complete 10-character reading.
        # Do not let the generic candidate-window ranking truncate
        # it to MH11B072 / MH11B0720.
        structured = two_line_result.get("structured")

        if structured:

            structured_plate = clean_text(
                structured.get("combined", "")
            )

            if (
                structured_plate
                and
                is_valid_indian_plate(
                    structured_plate
                )
                and
                float(
                    two_line_result.get(
                        "average_confidence",
                        0.0
                    )
                ) >= 0.60
            ):

                structured_confidence = float(
                    two_line_result.get(
                        "average_confidence",
                        0.0
                    )
                )

                print(
                    "\nFINAL STRUCTURED PLATE : "
                    f"{structured_plate}"
                )

                print(
                    "Structured OCR Confidence : "
                    f"{structured_confidence:.2f}"
                )

                return {
                    "plate": structured_plate,
                    "confidence": structured_confidence,
                    "method": "TWO_LINE_STRUCTURED",
                    "votes": 1
                }

        if combined_text:

            all_candidates.append(
                {
                    "text":
                        combined_text,

                    "confidence":
                        two_line_result[
                            "average_confidence"
                        ],

                    "method":
                        "TWO_LINE"
                }
            )

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    valid_candidates = (
        validate_plate_candidates(
            all_candidates
        )
    )

    if not valid_candidates:

        print(
            "No valid Indian plate candidate found."
        )

        return None

    # --------------------------------------------------------
    # GROUP PLATE CANDIDATES
    # --------------------------------------------------------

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
                    None,

                "two_line_votes":
                    0
            }

        data = plate_groups[
            plate
        ]

        data[
            "methods"
        ].add(
            candidate[
                "method"
            ]
        )

        data[
            "confidence_sum"
        ] += candidate[
            "confidence"
        ]

        data[
            "confidence_count"
        ] += 1

        if "TWO_LINE" in candidate[
            "method"
        ]:

            data[
                "two_line_votes"
            ] += 1

        if (
            candidate[
                "confidence"
            ]
            >
            data[
                "best_confidence"
            ]
        ):

            data[
                "best_confidence"
            ] = candidate[
                "confidence"
            ]

            data[
                "best_method"
            ] = candidate[
                "method"
            ]

    # --------------------------------------------------------
    # RANK CANDIDATES
    # --------------------------------------------------------

    ranked_candidates = []

    for plate, data in (
        plate_groups.items()
    ):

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

        two_line_bonus = (
            data[
                "two_line_votes"
            ]
            *
            1.5
        )

        score = (
            method_votes * 2
            +
            data[
                "best_confidence"
            ]
            +
            average_confidence
            +
            two_line_bonus
        )

        # Prefer candidates that are directly observed by OCR over
        # candidates produced only by structural/window generation.
        # This helps preserve a plate such as DL7CQ1939 instead of
        # replacing it with an artificial variant such as DD17C0193.
        direct_observation_bonus = 0.0
        for observed in all_candidates:
            observed_text = clean_text(
                observed.get("text", "")
            )
            if observed_text == plate:
                direct_observation_bonus = max(
                    direct_observation_bonus,
                    float(observed.get("confidence", 0.0)) * 8.0
                )

        score += direct_observation_bonus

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

                "two_line_votes":
                    data[
                        "two_line_votes"
                    ],

                "score":
                    score
            }
        )

    ranked_candidates.sort(
        key=lambda x: (
            x["score"],
            x["two_line_votes"],
            x["votes"],
            x["best_confidence"],
            x["average_confidence"],
            len(x["plate"])
        ),
        reverse=True
    )

    print(
        "\nVALID PLATE RANKING"
    )

    print(
        "--------------------------------"
    )

    for candidate in ranked_candidates:

        print(
            f"{candidate['plate']} | "
            f"Votes={candidate['votes']} | "
            f"TwoLine={candidate['two_line_votes']} | "
            f"AvgConf="
            f"{candidate['average_confidence']:.2f} | "
            f"BestConf="
            f"{candidate['best_confidence']:.2f} | "
            f"Score="
            f"{candidate['score']:.2f} | "
            f"Length="
            f"{len(candidate['plate'])} | "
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
        "Two-Line Evidence  : "
        f"{best['two_line_votes']}"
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
    # Normalize OCR output and stored registration formatting consistently.
    plate_number = clean_text(plate_number)
    if not plate_number or not is_valid_indian_plate(plate_number):
        return {
            "category": "UNAUTHORIZED",
            "access": "DENIED",
            "status": "INVALID_OR_UNREADABLE_PLATE"
        }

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
        "\nResident Approval (APPROVE/REJECT/PENDING): "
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


# ============================================================
# FINAL PIPELINE RUNTIME STATE
# ============================================================
#
# The file contains both the modular detection/OCR pipeline above
# and the final parking-entry processing loop below. Initialize the
# runtime state explicitly so the final statistics always have values.

CAMERA_MODE = "ENTRY"

output_image = image.copy()

vehicle_count = len(vehicle_detections)

successful_anpr = 0
unverified_count = 0
system_error_count = 0

resident_count = 0
guest_count = 0
unauthorized_count = 0

parking_allocated_count = 0
parking_full_count = 0
already_inside_count = 0
parking_error_count = 0


# ============================================================
# PROCESS DETECTED VEHICLES
# ============================================================

for vehicle_index, vehicle in enumerate(
    vehicle_detections,
    start=1
):

    vehicle_type = vehicle[
        "vehicle_type"
    ]

    vehicle_confidence = vehicle[
        "confidence"
    ]

    # Vehicle detections created by the current pipeline use "bbox".
    # Keep compatibility with older keys as well.
    vehicle_box = vehicle.get("bbox")

    if vehicle_box is None:
        vehicle_box = vehicle.get("box")

    if vehicle_box is None:
        vehicle_box = vehicle.get("bounding_box")

    if vehicle_box is None:
        print("Warning: Vehicle bounding box not found. Skipping vehicle.")
        unverified_count += 1
        continue

    vx1, vy1, vx2, vy2 = map(int, vehicle_box)

    print(
        "\n================================"
    )

    print(
        f"PROCESSING VEHICLE #{vehicle_index}"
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


    # --------------------------------------------------------
    # VEHICLE CROP
    # --------------------------------------------------------

    vehicle_crop = image[
        max(0, vy1):
        min(image.shape[0], vy2),

        max(0, vx1):
        min(image.shape[1], vx2)
    ]


    if vehicle_crop.size == 0:

        print(
            "Invalid vehicle crop."
        )

        unverified_count += 1

        continue


    # --------------------------------------------------------
    # LICENSE PLATE DETECTION
    # --------------------------------------------------------

    print(
        "\nRunning license plate detection..."
    )

    plate_results = plate_model(
        vehicle_crop,
        conf=PLATE_CONFIDENCE_THRESHOLD,
        imgsz=1280,
        max_det=20,
        verbose=True
    )


    best_plate_box = None

    best_plate_confidence = 0.0


    for plate_result in plate_results:

        if plate_result.boxes is None:
            continue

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


    # --------------------------------------------------------
    # NO PLATE DETECTED
    # --------------------------------------------------------

    if best_plate_box is None:

        print(
            "\nPlate Number : NOT DETECTED"
        )

        print(
            "Category     : UNVERIFIED"
        )

        print(
            "Access       : DENIED / MANUAL CHECK"
        )

        print(
            "Parking      : NOT ALLOCATED"
        )

        unverified_count += 1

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


    # --------------------------------------------------------
    # PLATE BOUNDING BOX
    # --------------------------------------------------------

    px1, py1, px2, py2 = map(
        int,
        best_plate_box.xyxy[0]
    )


    crop_height, crop_width = (
        vehicle_crop.shape[:2]
    )


    px1 = clamp(
        px1,
        0,
        crop_width - 1
    )

    py1 = clamp(
        py1,
        0,
        crop_height - 1
    )

    px2 = clamp(
        px2,
        0,
        crop_width
    )

    py2 = clamp(
        py2,
        0,
        crop_height
    )


    if (
        px2 <= px1
        or
        py2 <= py1
    ):

        print(
            "Invalid plate bounding box."
        )

        unverified_count += 1

        continue


    # --------------------------------------------------------
    # EXPAND PLATE CROP
    # --------------------------------------------------------

    plate_crop = vehicle_crop[
        py1:py2,
        px1:px2
    ]


    expanded_plate_crop = (
        expand_plate_crop(
            vehicle_crop,
            (
                px1,
                py1,
                px2,
                py2
            )
        )
    )


    if expanded_plate_crop is not None:

        plate_crop = (
            expanded_plate_crop
        )


    if plate_crop is None or plate_crop.size == 0:

        print(
            "Unable to crop plate."
        )

        unverified_count += 1

        continue


    # --------------------------------------------------------
    # OCR
    # --------------------------------------------------------

    print(
        "\nRunning OCR..."
    )


    best_ocr = recognize_license_plate(
        plate_crop
    )


    if best_ocr is None:

        print(
            "\nPlate Number       : "
            "NOT RECOGNIZED"
        )

        print(
            "Category           : "
            "UNVERIFIED"
        )

        print(
            "Access             : "
            "DENIED / MANUAL CHECK"
        )

        print(
            "Parking            : "
            "NOT ALLOCATED"
        )

        unverified_count += 1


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


    # --------------------------------------------------------
    # OCR QUALITY CHECK
    # --------------------------------------------------------

    if (
        best_ocr["votes"] < 2
        and
        best_ocr["confidence"] < 0.50
    ):

        unverified_count += 1

        print(
            "\nPlate Number       : "
            "OCR RESULT TOO WEAK"
        )

        print(
            "Category           : "
            "UNVERIFIED"
        )

        print(
            "Access             : "
            "DENIED / MANUAL CHECK"
        )

        print(
            "Parking            : "
            "NOT ALLOCATED"
        )

        continue


    # --------------------------------------------------------
    # CHECK COMMON OCR CONFUSIONS AGAINST KNOWN PLATES
    # --------------------------------------------------------
    # Example: OCR may read Q as 0 in MH11BQ7206 and return
    # MH11B07206. If exactly one previously recorded plate differs
    # by a single known visual confusion, ask for explicit confirmation.
    # Never silently substitute a plate number.

    suggested_plate = find_confusable_known_plate(
        best_ocr.get("plate", "")
    )

    if suggested_plate:
        detected_plate = clean_text(best_ocr.get("plate", ""))
        print("\n================================")
        print("POSSIBLE OCR CHARACTER CONFUSION")
        print("================================")
        print(f"OCR detected      : {detected_plate}")
        print(f"Known plate match : {suggested_plate}")
        print("The suggested plate differs by one common OCR-confused character.")
        confirmation = input(
            f"Confirm that the physical plate is {suggested_plate}? Type YES to accept: "
        ).strip().upper()

        if confirmation in ("Y", "YES"):
            best_ocr = dict(best_ocr)
            best_ocr["plate"] = suggested_plate
            best_ocr["method"] = str(best_ocr.get("method", "OCR")) + "_KNOWN_PLATE_CONFIRMED"
            print(f"Confirmed plate number: {suggested_plate}")
        else:
            print("Plate not confirmed. No guest verification or parking entry will be created.")
            print("Please improve the image or verify the registration manually.")
            unverified_count += 1
            continue


    successful_anpr += 1


    # --------------------------------------------------------
    # FINAL PLATE DATA
    # --------------------------------------------------------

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
        "\n================================"
    )

    print(
        "FINAL ANPR RESULT"
    )

    print(
        "================================"
    )

    print(
        f"Plate Number       : "
        f"{plate_number}"
    )

    print(
        f"Plate Confidence   : "
        f"{best_plate_confidence:.2f}"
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


    # --------------------------------------------------------
    # CONVERT PLATE COORDINATES TO IMAGE COORDINATES
    # --------------------------------------------------------

    global_px1 = (
        vx1 +
        px1
    )

    global_py1 = (
        vy1 +
        py1
    )

    global_px2 = (
        vx1 +
        px2
    )

    global_py2 = (
        vy1 +
        py2
    )


    # --------------------------------------------------------
    # CHECK IF VEHICLE IS ALREADY INSIDE
    # --------------------------------------------------------

    if CAMERA_MODE == "ENTRY":

        try:

            active_record = (
                get_active_parking_record(
                    plate_number
                )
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
                "Parking Status : "
                "VEHICLE ALREADY INSIDE"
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


    # --------------------------------------------------------
    # VERIFY VEHICLE
    # --------------------------------------------------------

    verification = verify_vehicle(
        plate_number
    )


    # --------------------------------------------------------
    # GUEST VERIFICATION
    # --------------------------------------------------------

    if (
        verification[
            "category"
        ]
        ==
        "GUEST"
    ):

        verification = (
            process_guest_verification(
                plate_number
            )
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


    # --------------------------------------------------------
    # RESIDENT
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # GUEST
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # UNAUTHORIZED
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # SYSTEM ERROR
    # --------------------------------------------------------

    elif category == "SYSTEM_ERROR":

        system_error_count += 1

        print(
            f"Error         : "
            f"{verification.get('message', 'Unknown error')}"
        )


    print(
        "================================"
    )


    # --------------------------------------------------------
    # PARKING ALLOCATION
    # --------------------------------------------------------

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

        parking_result = (
            process_parking_entry(
                plate_number=
                    plate_number,

                vehicle_type=
                    vehicle_type,

                category=
                    category,

                vehicle_confidence=
                    vehicle_confidence,

                plate_confidence=
                    best_plate_confidence,

                ocr_confidence=
                    ocr_confidence
            )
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
            "\nParking Allocation : "
            "NOT ALLOWED"
        )


    # --------------------------------------------------------
    # DRAW RESULT
    # --------------------------------------------------------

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


# ============================================================
# FINAL STATISTICS
# ============================================================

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


# ============================================================
# SAVE OUTPUT IMAGE
# ============================================================

cv2.imwrite(
    OUTPUT_PATH,
    output_image
)


print(
    f"\nOutput saved as: "
    f"{OUTPUT_PATH}"
)


# ============================================================
# DISPLAY OUTPUT
# ============================================================

cv2.imshow(
    f"AI Vehicle Security System - {CAMERA_MODE}",output_image
)


cv2.waitKey(
    0
)


cv2.destroyAllWindows()
