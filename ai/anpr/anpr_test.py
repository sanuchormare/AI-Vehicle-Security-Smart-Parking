import cv2
import easyocr
import re


def clean_text(text):
    return re.sub(r'[^A-Za-z0-9]', '', text).upper()


def correct_ocr_plate(text):
    """
    Correct common OCR mistakes according to the expected
    Indian registration plate character positions.
    """

    text = clean_text(text)

    # Common OCR mistakes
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

    # Standard form we are targeting:
    # AA00AA0000
    if len(text) != 10:
        return text

    chars = list(text)

    # Positions 0-1 should be letters
    for i in range(0, 2):
        if chars[i].isdigit() and chars[i] in digit_to_letter:
            chars[i] = digit_to_letter[chars[i]]

    # Positions 2-3 should be digits
    for i in range(2, 4):
        if chars[i].isalpha() and chars[i] in letter_to_digit:
            chars[i] = letter_to_digit[chars[i]]

    # Positions 4-5 should be letters
    for i in range(4, 6):
        if chars[i].isdigit() and chars[i] in digit_to_letter:
            chars[i] = digit_to_letter[chars[i]]

    # Positions 6-9 should be digits
    for i in range(6, 10):
        if chars[i].isalpha() and chars[i] in letter_to_digit:
            chars[i] = letter_to_digit[chars[i]]

    return ''.join(chars)


image_path = "test_plate.jpg"

image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found")
    exit()

reader = easyocr.Reader(['en'])

results = reader.readtext(image)

# Standard registration pattern
plate_pattern = re.compile(
    r'^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$'
)

detected_plate = None

print("\nOCR Results")
print("--------------------------------")

for detection in results:

    bbox, text, confidence = detection

    cleaned_text = clean_text(text)
    corrected_text = correct_ocr_plate(cleaned_text)

    print(f"Original OCR : {text}")
    print(f"Cleaned      : {cleaned_text}")
    print(f"Corrected    : {corrected_text}")
    print(f"Confidence   : {confidence:.2f}")
    print("--------------------------------")

    if plate_pattern.match(corrected_text):

        detected_plate = corrected_text

        top_left = tuple(map(int, bbox[0]))
        bottom_right = tuple(map(int, bbox[2]))

        cv2.rectangle(
            image,
            top_left,
            bottom_right,
            (0, 255, 0),
            3
        )

        cv2.putText(
            image,
            detected_plate,
            (top_left[0], max(30, top_left[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )


if detected_plate:

    print("\n================================")
    print("VALID NUMBER PLATE DETECTED")
    print("================================")
    print(f"Plate Number: {detected_plate}")

else:

    print("\nNo valid number plate detected.")


cv2.imwrite(
    "anpr_corrected_output.jpg",
    image
)

cv2.imshow(
    "ANPR Result",
    image
)

cv2.waitKey(0)
cv2.destroyAllWindows()