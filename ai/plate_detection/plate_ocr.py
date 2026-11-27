from ultralytics import YOLO
import cv2
import easyocr
import re
import os


MODEL_PATH = "license-plate-finetune-v1n.pt"
IMAGE_PATH = "test_plate.jpg"
OUTPUT_PATH = "plate_ocr_output.jpg"


def clean_text(text):
    """
    Remove spaces and special characters
    and convert text to uppercase.
    """
    return re.sub(r'[^A-Za-z0-9]', '', text).upper()


def correct_ocr_plate(text):
    """
    Correct only obvious OCR mistakes
    in positions that are reasonably predictable.
    """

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

    if len(text) < 8 or len(text) > 11:
        return text

    chars = list(text)

    # First 2 characters should be letters
    for i in range(min(2, len(chars))):
        if chars[i].isdigit() and chars[i] in digit_to_letter:
            chars[i] = digit_to_letter[chars[i]]

    # Last 4 characters should be digits
    start = max(0, len(chars) - 4)

    for i in range(start, len(chars)):
        if chars[i].isalpha() and chars[i] in letter_to_digit:
            chars[i] = letter_to_digit[chars[i]]

    return ''.join(chars)


def is_valid_indian_plate(text):
    """
    Basic validation for common Indian registration format.

    Examples:
    MH12AB1234
    MH20EJ0365
    DL7CQ1939
    """

    pattern = re.compile(
        r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$'
    )

    return bool(pattern.match(text))


def run_ocr(reader, image, label):
    """
    Run EasyOCR on one preprocessing version.
    """

    print(f"\n--- OCR using {label} ---")

    results = reader.readtext(
        image,
        detail=1,
        paragraph=False,
        decoder="beamsearch",
        beamWidth=10,
        text_threshold=0.4,
        low_text=0.3,
        link_threshold=0.3,
        mag_ratio=2.0,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )

    candidates = []

    if not results:
        print("No OCR text detected.")
        return candidates

    for detection in results:

        bbox, text, confidence = detection

        cleaned = clean_text(text)
        corrected = correct_ocr_plate(cleaned)

        print(f"Raw OCR    : {text}")
        print(f"Cleaned    : {cleaned}")
        print(f"Corrected  : {corrected}")
        print(f"Confidence : {confidence:.2f}")

        if is_valid_indian_plate(corrected):
            print("Status     : VALID FORMAT")
        else:
            print("Status     : INVALID FORMAT")

        print()

        candidates.append(
            {
                "text": corrected,
                "confidence": confidence,
                "method": label,
                "valid": is_valid_indian_plate(corrected)
            }
        )

    return candidates


# -------------------------------------------------
# CHECK FILES
# -------------------------------------------------

if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model not found: {MODEL_PATH}")
    exit()

if not os.path.exists(IMAGE_PATH):
    print(f"ERROR: Image not found: {IMAGE_PATH}")
    exit()


# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------

print("Loading license plate detection model...")

plate_model = YOLO(MODEL_PATH)

print("Loading EasyOCR...")

ocr_reader = easyocr.Reader(
    ['en'],
    gpu=False
)

print("Models loaded successfully.")


# -------------------------------------------------
# LOAD IMAGE
# -------------------------------------------------

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("ERROR: Could not read test image.")
    exit()


# -------------------------------------------------
# RUN LICENSE PLATE DETECTION
# -------------------------------------------------

results = plate_model(image)

plate_count = 0

all_valid_candidates = []


# -------------------------------------------------
# PROCESS EACH DETECTED PLATE
# -------------------------------------------------

for result in results:

    for box in result.boxes:

        plate_count += 1

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0]
        )

        detection_confidence = float(
            box.conf[0]
        )

        print("\n================================")
        print(f"LICENSE PLATE #{plate_count}")
        print("================================")

        print(
            f"Detection Confidence: "
            f"{detection_confidence:.2f}"
        )

        # -----------------------------------------
        # ADD SMALL PADDING
        # -----------------------------------------

        padding_x = 10
        padding_y = 10

        px1 = max(
            0,
            x1 - padding_x
        )

        py1 = max(
            0,
            y1 - padding_y
        )

        px2 = min(
            image.shape[1],
            x2 + padding_x
        )

        py2 = min(
            image.shape[0],
            y2 + padding_y
        )

        # -----------------------------------------
        # CROP PLATE
        # -----------------------------------------

        plate_crop = image[
            py1:py2,
            px1:px2
        ]

        if plate_crop.size == 0:
            print("ERROR: Plate crop is empty.")
            continue

        cv2.imwrite(
            f"plate_crop_{plate_count}.jpg",
            plate_crop
        )

        # -----------------------------------------
        # ENLARGE PLATE
        # -----------------------------------------

        enlarged = cv2.resize(
            plate_crop,
            None,
            fx=4,
            fy=4,
            interpolation=cv2.INTER_CUBIC
        )

        cv2.imwrite(
            f"plate_enlarged_{plate_count}.jpg",
            enlarged
        )

        # -----------------------------------------
        # GRAYSCALE
        # -----------------------------------------

        gray = cv2.cvtColor(
            enlarged,
            cv2.COLOR_BGR2GRAY
        )

        cv2.imwrite(
            f"plate_gray_{plate_count}.jpg",
            gray
        )

        # -----------------------------------------
        # CLAHE
        # -----------------------------------------

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)

        cv2.imwrite(
            f"plate_enhanced_{plate_count}.jpg",
            enhanced
        )

        # -----------------------------------------
        # OTSU
        # -----------------------------------------

        _, otsu = cv2.threshold(
            enhanced,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        cv2.imwrite(
            f"plate_otsu_{plate_count}.jpg",
            otsu
        )

        # -----------------------------------------
        # ADAPTIVE THRESHOLD
        # -----------------------------------------

        adaptive = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            7
        )

        cv2.imwrite(
            f"plate_adaptive_{plate_count}.jpg",
            adaptive
        )

        # -----------------------------------------
        # RUN OCR ON ALL VERSIONS
        # -----------------------------------------

        candidates = []

        candidates += run_ocr(
            ocr_reader,
            plate_crop,
            "ORIGINAL PLATE CROP"
        )

        candidates += run_ocr(
            ocr_reader,
            enlarged,
            "ENLARGED COLOR"
        )

        candidates += run_ocr(
            ocr_reader,
            gray,
            "GRAYSCALE"
        )

        candidates += run_ocr(
            ocr_reader,
            enhanced,
            "CLAHE ENHANCED"
        )

        candidates += run_ocr(
            ocr_reader,
            otsu,
            "OTSU THRESHOLD"
        )

        candidates += run_ocr(
            ocr_reader,
            adaptive,
            "ADAPTIVE THRESHOLD"
        )

        # -----------------------------------------
        # STORE VALID CANDIDATES
        # -----------------------------------------

        for candidate in candidates:

            if candidate["valid"]:

                candidate[
                    "detection_confidence"
                ] = detection_confidence

                candidate[
                    "plate_number"
                ] = plate_count

                all_valid_candidates.append(
                    candidate
                )

        # -----------------------------------------
        # DRAW DETECTION BOX
        # -----------------------------------------

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            image,
            f"Plate {detection_confidence:.2f}",
            (
                x1,
                max(30, y1 - 10)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


# -------------------------------------------------
# SELECT BEST VALID RESULT
# -------------------------------------------------

best_candidate = None

if all_valid_candidates:

    best_candidate = max(
        all_valid_candidates,
        key=lambda item: item["confidence"]
    )


# -------------------------------------------------
# FINAL RESULT
# -------------------------------------------------

print("\n================================")
print("FINAL RESULT")
print("================================")

print(
    f"Total plates detected: {plate_count}"
)

if best_candidate:

    print(
        "\nVALID NUMBER PLATE DETECTED"
    )

    print(
        f"Plate Number   : "
        f"{best_candidate['text']}"
    )

    print(
        f"OCR Confidence : "
        f"{best_candidate['confidence']:.2f}"
    )

    print(
        f"Best Method    : "
        f"{best_candidate['method']}"
    )

else:

    print(
        "No valid registration number detected."
    )


# -------------------------------------------------
# SAVE RESULT
# -------------------------------------------------

cv2.imwrite(
    OUTPUT_PATH,
    image
)

print(
    f"\nOutput saved as: {OUTPUT_PATH}"
)


# -------------------------------------------------
# DISPLAY RESULT
# -------------------------------------------------

cv2.imshow(
    "License Plate Detection + OCR",
    image
)

cv2.waitKey(0)

cv2.destroyAllWindows()