from ultralytics import YOLO

from database import (

    get_active_parking_record,

    get_all_active_parking_records,

    close_parking_record

)

import cv2

import easyocr

import re

import os

import itertools

VEHICLE_MODEL_PATH = "../vehicle_detection/yolo11n.pt"

PLATE_MODEL_PATH = "../plate_detection/license-plate-finetune-v1n.pt"

IMAGE_PATH = "guest2.jpg"
OUTPUT_PATH = "exit_pipeline_output.jpg"
CAMERA_MODE = "EXIT"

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

def plate_edit_distance(a, b):
    """Compute Levenshtein distance between two normalized plate strings."""
    a = clean_text(a)
    b = clean_text(b)
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + (char_a != char_b),
            ))
        previous = current
    return previous[-1]


def run_ocr(reader, plate_image):

    """Read one- or two-row Indian plates from multiple OCR variants.

    OCR boxes can split a plate into fragments (e.g. KL45, IND, E8246).

    The small IND country mark is excluded from registration assembly. Full

    candidates must still pass the Indian registration format validator.

    """

    if plate_image is None or plate_image.size == 0:

        print("OCR skipped: empty plate image.")

        return None

    versions = [("ORIGINAL", plate_image)]

    enlarged = cv2.resize(

        plate_image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC

    )

    versions.append(("ENLARGED COLOR", enlarged))

    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)

    versions.append(("GRAYSCALE", gray))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    enhanced = clahe.apply(gray)

    versions.append(("CLAHE", enhanced))

    _, otsu = cv2.threshold(

        enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU

    )

    versions.append(("OTSU", otsu))

    _, otsu_inverse = cv2.threshold(

        enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU

    )

    versions.append(("OTSU INVERTED", otsu_inverse))

    adaptive = cv2.adaptiveThreshold(

        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,

        cv2.THRESH_BINARY, 31, 7

    )

    versions.append(("ADAPTIVE", adaptive))

    valid_candidates = []

    observed_texts = []

    allowlist = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    print("\n--------------------------------")

    print("OCR CANDIDATES")

    print("--------------------------------")

    for method_name, processed_image in versions:

        try:

            results = reader.readtext(

                processed_image,

                detail=1,

                paragraph=False,

                decoder="beamsearch",

                beamWidth=10,

                text_threshold=0.35,

                low_text=0.25,

                link_threshold=0.25,

                allowlist=allowlist,

            )

        except Exception as error:

            print(f"{method_name}: OCR error: {error}")

            continue

        if not results:

            print(f"{method_name:<15}: NO TEXT DETECTED")

            continue

        segments = []

        for bbox, raw_text, confidence in results:

            cleaned = clean_text(raw_text)

            if not cleaned:

                continue

            observed_texts.append(cleaned)

            points = [(float(point[0]), float(point[1])) for point in bbox]

            segments.append({

                "text": cleaned,

                "confidence": float(confidence),

                "x": sum(point[0] for point in points) / len(points),

                "y": sum(point[1] for point in points) / len(points),

                "height": max(point[1] for point in points) - min(point[1] for point in points),

            })

            print(

                f"{method_name} | Raw: {raw_text} | Cleaned: {cleaned} | "

                f"Confidence: {float(confidence):.2f}"

            )

        if not segments:

            continue

        # Build several plausible reading orders: whole crop left-to-right,

        # plus top-to-bottom rows. Exclude the small country mark (IND).

        non_mark_segments = [item for item in segments if item["text"] not in {"IND", "INDIA"}]

        ordered_x = sorted(non_mark_segments, key=lambda item: item["x"])

        horizontal_text = "".join(item["text"] for item in ordered_x)

        rows = []

        for item in sorted(non_mark_segments, key=lambda item: (item["y"], item["x"])):

            row = next((r for r in rows if abs(item["y"] - r["mean_y"])

                        <= max(item["height"], r["mean_height"], processed_image.shape[0] * 0.10)), None)

            if row is None:

                rows.append({"mean_y": item["y"], "mean_height": item["height"], "items": [item]})

            else:

                row["items"].append(item)

                row["mean_y"] = sum(x["y"] for x in row["items"]) / len(row["items"])

                row["mean_height"] = sum(x["height"] for x in row["items"]) / len(row["items"])

        rows.sort(key=lambda row: row["mean_y"])

        row_texts = ["".join(x["text"] for x in sorted(row["items"], key=lambda x: x["x"])) for row in rows]

        row_text = "".join(row_texts)

        average_confidence = sum(item["confidence"] for item in segments) / len(segments)

        print(f"{method_name} horizontal text (IND removed): {horizontal_text}")

        print(f"{method_name} row text (IND removed): {row_text}")

        # Build candidates from short OCR segments without converting arbitrary

        # garbage into a syntactically valid registration. The previous approach

        # applied broad character correction to long, noisy strings and could

        # invent plates such as BZ46K1258. Only contiguous segment combinations

        # of a plausible registration length are considered here.

        # Test spatial sequences and small segment permutations. A tilted or

        # two-row plate can make EasyOCR's left-to-right ordering differ from

        # the intended reading order. Restrict combinations to 2-4 fragments,

        # plausible total length, and strict position-aware format validation.

        sequences = [ordered_x]

        if len(rows) > 1:

            sequences.append([item for row in rows for item in sorted(row["items"], key=lambda x: x["x"])])

        fragment_pool = sorted(non_mark_segments, key=lambda item: item["confidence"], reverse=True)[:8]

        raw_candidates = []

        for sequence in sequences:

            for i in range(len(sequence)):

                joined = ""

                confidences = []

                for j in range(i, min(len(sequence), i + 5)):

                    joined += sequence[j]["text"]

                    confidences.append(sequence[j]["confidence"])

                    if 8 <= len(joined) <= 10:

                        raw_candidates.append((joined, sum(confidences) / len(confidences)))

                    if len(joined) > 10:

                        break

        for fragment_count in (2, 3, 4):

            for group in itertools.combinations(fragment_pool, fragment_count):

                total_length = sum(len(item["text"]) for item in group)

                if not 8 <= total_length <= 10:

                    continue

                for ordering in itertools.permutations(group):

                    joined = "".join(item["text"] for item in ordering)

                    confidence = sum(item["confidence"] for item in ordering) / len(ordering)

                    raw_candidates.append((joined, confidence))

        seen_for_method = set()

        for joined, confidence in raw_candidates:

            joined = clean_text(joined)

            if not joined or joined in seen_for_method:

                continue

            seen_for_method.add(joined)

            # Only exact registration formats or limited, position-aware OCR

            # substitutions are allowed. Never transform arbitrary noisy text

            # into a valid-looking plate.

            correction_options = [joined]

            chars = list(joined)

            if len(chars) in (9, 10):

                letter_to_digit = {"O": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}

                digit_to_letter = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}

                for pos in range(0, 2):

                    if chars[pos].isdigit() and chars[pos] in digit_to_letter:

                        chars[pos] = digit_to_letter[chars[pos]]

                for pos in range(2, 4):

                    if chars[pos].isalpha() and chars[pos] in letter_to_digit:

                        chars[pos] = letter_to_digit[chars[pos]]

                for pos in range(4, len(chars) - 4):

                    if chars[pos].isdigit() and chars[pos] in digit_to_letter:

                        chars[pos] = digit_to_letter[chars[pos]]

                for pos in range(len(chars) - 4, len(chars)):

                    if chars[pos].isalpha() and chars[pos] in letter_to_digit:

                        chars[pos] = letter_to_digit[chars[pos]]

                correction_options.append("".join(chars))

            for corrected in dict.fromkeys(correction_options):

                if is_valid_indian_plate(corrected):

                    valid_candidates.append({

                        "plate": corrected,

                        "confidence": confidence,

                        "method": method_name + "_FRAGMENT_SEQUENCE",

                    })

                    print(f"Valid format candidate: {corrected} ({method_name})")

    if not valid_candidates:

        print("No valid Indian plate candidate found after combining OCR segments.")

        print("Observed OCR fragments:", ", ".join(dict.fromkeys(observed_texts)))

        return None

    grouped = {}

    for candidate in valid_candidates:

        plate = candidate["plate"]

        group = grouped.setdefault(plate, {"votes": 0, "best_confidence": 0.0, "method": ""})

        group["votes"] += 1

        if candidate["confidence"] > group["best_confidence"]:

            group["best_confidence"] = candidate["confidence"]

            group["method"] = candidate["method"]

    ranked = sorted(
        grouped.items(),
        key=lambda item: (item[1]["votes"], item[1]["best_confidence"]),
        reverse=True,
    )

    # When OCR variants disagree, prefer a candidate that exactly matches an
    # ACTIVE parking record. This uses the database as corroboration; it does
    # not bypass the Indian plate-format validation performed above.
    active_matches = []
    for plate, data in ranked:
        try:
            active_record = get_active_parking_record(plate)
        except Exception as error:
            print(f"Active-record cross-check unavailable for {plate}: {error}")
            active_record = None

        if active_record:
            active_matches.append((plate, data, active_record))

    print("\\nVALID PLATE RANKING")
    for index, (plate, data) in enumerate(ranked, start=1):
        matched = any(match[0] == plate for match in active_matches)
        marker = " | ACTIVE DB MATCH" if matched else ""
        print(
            f"{index}. {plate} | Votes={data['votes']} | "
            f"Confidence={data['best_confidence']:.2f} | "
            f"Method={data['method']}{marker}"
        )

    if active_matches:
        # Exact active-record matches always take priority.
        active_matches.sort(
            key=lambda item: (item[1]["best_confidence"], item[1]["votes"]),
            reverse=True,
        )
        plate, data, _ = active_matches[0]
        print(f"Selected OCR plate: {plate} (exact active database match)")
    else:
        # Conservative fallback: allow one OCR insertion/deletion/substitution
        # only when it maps to exactly one active plate in the database.
        # This handles fragments such as KA05L + E0103 -> KA05LE0103 when the
        # actual active plate is KA05L0103. Ambiguous matches are not auto-used.
        top_plate, top_data = ranked[0]
        try:
            active_records = get_all_active_parking_records()
        except Exception as error:
            print(f"Could not check active records for a possible OCR typo: {error}")
            active_records = []

        close_matches = []
        for record in active_records:
            db_plate = clean_text(record.get("plate_number", ""))
            distance = plate_edit_distance(top_plate, db_plate)
            if distance == 1:
                close_matches.append((db_plate, top_data, record, distance))

        # Deduplicate by canonical plate, in case data contains duplicate active rows.
        unique_matches = {}
        for match in close_matches:
            unique_matches[match[0]] = match

        if len(unique_matches) == 1:
            plate, data, record, distance = next(iter(unique_matches.values()))
            print(
                f"OCR correction confirmed by unique active record: "
                f"{top_plate} -> {plate} (edit distance={distance})"
            )
        else:
            plate, data = top_plate, top_data
            if len(unique_matches) > 1:
                print("Ambiguous OCR correction: multiple active plates are one character away.")
            else:
                print("No exact or unique one-character active-record match; manual verification may be needed.")

    return {
        "plate": plate,
        "confidence": data["best_confidence"],
        "method": data["method"],
        "votes": data["votes"],
    }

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

    if result.boxes is None:

        continue

    for box in result.boxes:

        class_id = int(box.cls[0])

        if class_id not in VEHICLE_CLASSES:

            continue

        vehicle_type = VEHICLE_CLASSES[class_id]

        vehicle_confidence = float(box.conf[0])

        vx1, vy1, vx2, vy2 = map(int, box.xyxy[0])

        raw_vehicle_detections.append(

            {

                "class_id": class_id,

                "vehicle_type": vehicle_type,

                "confidence": vehicle_confidence,

                "box": (vx1, vy1, vx2, vy2),

            }

        )

# FALLBACK: some images do not produce a recognized vehicle class

# (for example, YOLO may classify a motorcycle/car as "parking meter").

# Try the license-plate model on the complete image. If a plate is found,

# create a full-image ROI so the normal plate-cropping/OCR/DB exit flow

# can continue without changing the database logic.

if not raw_vehicle_detections:

    print("\nNo recognized vehicle detected by YOLO.")

    print("Running full-image license plate fallback...")

    fallback_results = plate_model(

        image,

        conf=PLATE_CONFIDENCE_THRESHOLD,

        imgsz=1280,

        max_det=20,

        verbose=True,

    )

    best_fallback_confidence = 0.0

    best_fallback_box = None

    for fallback_result in fallback_results:

        if fallback_result.boxes is None:

            continue

        for fallback_box in fallback_result.boxes:

            confidence = float(fallback_box.conf[0])

            if confidence > best_fallback_confidence:

                best_fallback_confidence = confidence

                best_fallback_box = tuple(

                    map(int, fallback_box.xyxy[0])

                )

    if best_fallback_box is not None:

        image_height, image_width = image.shape[:2]

        raw_vehicle_detections.append(

            {

                "class_id": 3,

                "vehicle_type": "vehicle (plate fallback)",

                "confidence": best_fallback_confidence,

                # Use the whole image as the ROI. This avoids cropping away

                # the plate when vehicle detection itself has failed.

                "box": (0, 0, image_width, image_height),

            }

        )

        print(

            "Plate fallback succeeded. Best plate box:",

            best_fallback_box,

            "Confidence:",

            round(best_fallback_confidence, 3),

        )

    else:

        print("Plate fallback could not detect a license plate.")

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

unverified_count = 0

system_error_count = 0

parking_error_count = 0

exit_success_count = 0

no_active_record_count = 0

# Prevent the same plate being processed repeatedly when it appears in
# multiple overlapping detections/frames during one pipeline run.
processed_exit_plates = set()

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

    # First detect the plate inside the detected vehicle crop.
    plate_source_image = vehicle_crop
    plate_offset_x = max(0, vx1)
    plate_offset_y = max(0, vy1)
    plate_results = plate_model(
        plate_source_image,
        verbose=False,
        conf=PLATE_CONFIDENCE_THRESHOLD,
        imgsz=1280,
        max_det=20,
    )

    best_plate_box = None
    best_plate_confidence = 0.0

    for plate_result in plate_results:
        if plate_result.boxes is None:
            continue
        for plate_box in plate_result.boxes:
            plate_confidence = float(plate_box.conf[0])
            if plate_confidence > best_plate_confidence:
                best_plate_confidence = plate_confidence
                best_plate_box = plate_box

    # Important fallback: a vehicle detector can crop too tightly or detect
    # the wrong vehicle bounds. Retry plate detection against the full image
    # before declaring the vehicle unverified.
    if best_plate_box is None:
        print("Plate not found in vehicle crop; retrying on full image...")
        full_image_results = plate_model(
            image,
            verbose=False,
            conf=max(0.10, PLATE_CONFIDENCE_THRESHOLD - 0.10),
            imgsz=1280,
            max_det=20,
        )
        for plate_result in full_image_results:
            if plate_result.boxes is None:
                continue
            for plate_box in plate_result.boxes:
                plate_confidence = float(plate_box.conf[0])
                if plate_confidence > best_plate_confidence:
                    best_plate_confidence = plate_confidence
                    best_plate_box = plate_box
                    # Full-image detections use image coordinates, not crop coordinates.
                    plate_source_image = image
                    plate_offset_x = 0
                    plate_offset_y = 0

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

        plate_source_image.shape[1],

        px2 + padding_x

    )

    crop_y2 = min(

        plate_source_image.shape[0],

        py2 + padding_y

    )

    plate_crop = plate_source_image[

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

    global_px1 = plate_offset_x + px1
    global_py1 = plate_offset_y + py1
    global_px2 = plate_offset_x + px2
    global_py2 = plate_offset_y + py2

    if CAMERA_MODE == "EXIT":

        normalized_exit_plate = "".join(
            character for character in str(plate_number).upper()
            if character.isalnum()
        )

        if normalized_exit_plate in processed_exit_plates:
            print(
                f"Skipping duplicate exit detection for {plate_number}; "
                "this plate was already processed in this run."
            )
            box_color = (0, 165, 255)
            label = f"{vehicle_type.upper()} | {plate_number} | ALREADY CHECKED"
        else:
            processed_exit_plates.add(normalized_exit_plate)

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
    f"Total Vehicles Detected    : {vehicle_count}"
)
if vehicle_count == 0:
    print("DIAGNOSTIC: No vehicle detections reached the exit-processing loop.")
    print("Check the input image path, vehicle model path, class IDs, and confidence threshold.")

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

    "\n--------------------------------"

)

print(

    "SMART PARKING EXIT RESULT"

)

print(

    "--------------------------------"

)

print(

    f"Successful Exits            : "

    f"{exit_success_count}"

)

print(

    f"No Active Parking Record    : "

    f"{no_active_record_count}"

)

print(

    f"Parking Database Errors     : "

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

# cv2.imshow(

#     f"AI Vehicle Security System - {CAMERA_MODE}",

#     output_image

# )

# cv2.waitKey(0)

# cv2.destroyAllWindows()
