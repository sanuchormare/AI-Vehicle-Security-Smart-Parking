from ultralytics import YOLO
import cv2
import easyocr
import re


# ---------------------------------------
# TEXT CLEANING
# ---------------------------------------

def clean_text(text):
    """
    Remove spaces and special characters.
    Convert text to uppercase.
    """
    return re.sub(r'[^A-Za-z0-9]', '', text).upper()


# ---------------------------------------
# OCR CORRECTION
# ---------------------------------------

def correct_ocr_plate(text):
    """
    Fix common OCR mistakes in Indian number plates.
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

    # Plate should normally have around 8 to 11 characters
    if len(text) < 8 or len(text) > 11:
        return text

    chars = list(text)

    # First 2 characters should normally be letters
    for i in range(min(2, len(chars))):
        if chars[i].isdigit() and chars[i] in digit_to_letter:
            chars[i] = digit_to_letter[chars[i]]

    # Last 4 characters should normally be digits
    start = max(0, len(chars) - 4)

    for i in range(start, len(chars)):
        if chars[i].isalpha() and chars[i] in letter_to_digit:
            chars[i] = letter_to_digit[chars[i]]

    return ''.join(chars)


# ---------------------------------------
# INDIAN NUMBER PLATE VALIDATION
# ---------------------------------------

def is_valid_indian_plate(text):
    """
    Basic Indian number plate format validation.

    Examples:
    MH12AB1234
    DL7C01939
    MH20EJ0365
    """

    pattern = re.compile(
        r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$'
    )

    return bool(pattern.match(text))


# ---------------------------------------
# LOAD AI MODELS
# ---------------------------------------

print("Loading YOLO model...")

yolo_model = YOLO("yolo11n.pt")

print("Loading EasyOCR...")

ocr_reader = easyocr.Reader(
    ['en'],
    gpu=False
)

print("Models loaded successfully.\n")


# ---------------------------------------
# LOAD TEST IMAGE
# ---------------------------------------

image_path = "test_vehicle.jpg"

image = cv2.imread(image_path)

if image is None:
    print("ERROR: test_vehicle.jpg not found.")
    exit()


# ---------------------------------------
# RUN YOLO VEHICLE DETECTION
# ---------------------------------------

results = yolo_model(image)

vehicle_classes = [
    'car',
    'motorcycle',
    'bus',
    'truck'
]

plate_found = False
vehicle_count = 0


# ---------------------------------------
# PROCESS DETECTED VEHICLES
# ---------------------------------------

for result in results:

    for box in result.boxes:

        class_id = int(box.cls[0])

        class_name = yolo_model.names[class_id]

        confidence = float(box.conf[0])

        # Ignore non-vehicle objects
        if class_name not in vehicle_classes:
            continue

        vehicle_count += 1

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0]
        )

        print("\n================================")
        print(f"Vehicle #{vehicle_count} Detected")
        print("================================")

        print(f"Type       : {class_name}")
        print(f"Confidence : {confidence:.2f}")

        # ---------------------------------------
        # DRAW VEHICLE BOUNDING BOX
        # ---------------------------------------

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        cv2.putText(
            image,
            f"{class_name} {confidence:.2f}",
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

        # ---------------------------------------
        # CROP DETECTED VEHICLE
        # ---------------------------------------

        vehicle_crop = image[
            max(0, y1):min(image.shape[0], y2),
            max(0, x1):min(image.shape[1], x2)
        ]

        if vehicle_crop.size == 0:
            continue

        # ---------------------------------------
        # IMAGE PREPROCESSING FOR OCR
        # ---------------------------------------

        gray = cv2.cvtColor(
            vehicle_crop,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.equalizeHist(gray)

        # ---------------------------------------
        # OCR ON VEHICLE AREA
        # ---------------------------------------

        ocr_results = ocr_reader.readtext(
            gray,
            detail=1,
            paragraph=False
        )

        if not ocr_results:
            print("No text detected inside this vehicle.")
            continue

        # ---------------------------------------
        # PROCESS OCR RESULTS
        # ---------------------------------------

        for detection in ocr_results:

            bbox, text, ocr_confidence = detection

            cleaned_text = clean_text(text)

            corrected_text = correct_ocr_plate(
                cleaned_text
            )

            print("\nOCR Result")
            print("-------------------------------")

            print(f"Original OCR : {text}")
            print(f"Cleaned      : {cleaned_text}")
            print(f"Corrected    : {corrected_text}")
            print(f"Confidence   : {ocr_confidence:.2f}")

            # ---------------------------------------
            # VALID NUMBER PLATE FOUND
            # ---------------------------------------

            if is_valid_indian_plate(corrected_text):

                plate_found = True

                print("\n***** VALID NUMBER PLATE DETECTED *****")

                print(
                    f"Plate Number   : {corrected_text}"
                )

                print(
                    f"OCR Confidence : {ocr_confidence:.2f}"
                )

                # Display plate number under vehicle
                cv2.putText(
                    image,
                    f"Plate: {corrected_text}",
                    (
                        x1,
                        min(
                            image.shape[0] - 10,
                            y2 + 25
                        )
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )


# ---------------------------------------
# FINAL RESULT
# ---------------------------------------

print("\n================================")
print("FINAL RESULT")
print("================================")

print(
    f"Total vehicles detected: {vehicle_count}"
)

if plate_found:
    print(
        "At least one valid number plate was detected."
    )
else:
    print(
        "No valid number plate detected."
    )


# ---------------------------------------
# SAVE OUTPUT
# ---------------------------------------

output_path = "vehicle_anpr_output.jpg"

cv2.imwrite(
    output_path,
    image
)

print(
    f"\nOutput saved as {output_path}"
)


# ---------------------------------------
# DISPLAY OUTPUT
# ---------------------------------------

cv2.imshow(
    "AI Vehicle Detection + ANPR",
    image
)

cv2.waitKey(0)

cv2.destroyAllWindows()