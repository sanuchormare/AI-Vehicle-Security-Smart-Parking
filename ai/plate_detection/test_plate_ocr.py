import cv2
import easyocr
import re
import numpy as np

IMAGE_PATH = "plate_crop_1.jpg"

reader = easyocr.Reader(["en"], gpu=False)

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Image not found.")
    exit()

variants = {}

variants["ORIGINAL"] = image

enlarged = cv2.resize(
    image,
    None,
    fx=5,
    fy=5,
    interpolation=cv2.INTER_CUBIC
)
variants["ENLARGED"] = enlarged

gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
variants["GRAYSCALE"] = gray

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
).apply(gray)
variants["CLAHE"] = clahe

_, otsu = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)
variants["OTSU"] = otsu

adaptive = cv2.adaptiveThreshold(
    gray,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    31,
    9
)
variants["ADAPTIVE"] = adaptive

kernel = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
])

sharpened = cv2.filter2D(gray, -1, kernel)
variants["SHARPENED"] = sharpened


def clean_text(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def correct_numeric_character(char):
    mapping = {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "T": "1",
        "Z": "2",
        "S": "5",
        "G": "6",
        "B": "8"
    }

    return mapping.get(char, char)


def correct_letter_character(char):
    mapping = {
        "0": "O",
        "1": "I",
        "2": "Z",
        "5": "S",
        "6": "G",
        "8": "B"
    }

    return mapping.get(char, char)


def positional_plate_correction(text):

    text = clean_text(text)

    if len(text) != 10:
        return None

    chars = list(text)

    letter_positions = [0, 1, 4, 5]
    numeric_positions = [2, 3, 6, 7, 8, 9]

    for i in letter_positions:
        chars[i] = correct_letter_character(chars[i])

    for i in numeric_positions:
        chars[i] = correct_numeric_character(chars[i])

    corrected = "".join(chars)

    pattern = r"^[A-Z]{2}[0-9]{2}[A-Z]{2}[0-9]{4}$"

    if re.match(pattern, corrected):
        return corrected

    return None


print("\n================================")
print("OCR TEST")
print("================================")

for name, img in variants.items():

    print("\n--------------------------------")
    print(name)
    print("--------------------------------")

    results = reader.readtext(
        img,
        detail=1,
        paragraph=False,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )

    if not results:
        print("NO OCR RESULT")
        continue

    combined_text = ""

    total_confidence = 0

    for _, text, confidence in results:

        cleaned = clean_text(text)

        combined_text += cleaned
        total_confidence += confidence

        print("Raw        :", text)
        print("Cleaned    :", cleaned)
        print("Confidence :", round(confidence, 4))

    corrected = positional_plate_correction(combined_text)

    print("Combined   :", combined_text)

    if corrected:

        print("Corrected  :", corrected)
        print("VALID INDIAN PLATE")

    else:

        print("Corrected  : NONE")
        print("INVALID / UNRESOLVED")


print("\n================================")
print("OCR TEST COMPLETE")
print("================================")