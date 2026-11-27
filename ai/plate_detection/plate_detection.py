from ultralytics import YOLO
import cv2
import os


# ---------------------------------------
# FILE PATHS
# ---------------------------------------

MODEL_PATH = "license-plate-finetune-v1n.pt"
IMAGE_PATH = "mh11.jpeg"
OUTPUT_PATH = "plate_detection_output.jpg"


# ---------------------------------------
# CHECK REQUIRED FILES
# ---------------------------------------

if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model file not found: {MODEL_PATH}")
    exit()

if not os.path.exists(IMAGE_PATH):
    print(f"ERROR: Test image not found: {IMAGE_PATH}")
    exit()


# ---------------------------------------
# LOAD LICENSE PLATE YOLO MODEL
# ---------------------------------------

print("Loading license plate detection model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully.\n")


# ---------------------------------------
# LOAD IMAGE
# ---------------------------------------

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("ERROR: Could not read test_plate.jpg")
    exit()


# ---------------------------------------
# RUN LICENSE PLATE DETECTION
# ---------------------------------------

results = model(image)

plate_count = 0


# ---------------------------------------
# PROCESS DETECTIONS
# ---------------------------------------

for result in results:

    for box in result.boxes:

        plate_count += 1

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        confidence = float(box.conf[0])

        class_id = int(box.cls[0])

        class_name = model.names[class_id]

        print("================================")
        print(f"License Plate #{plate_count}")
        print("================================")
        print(f"Class      : {class_name}")
        print(f"Confidence : {confidence:.2f}")
        print(f"Box        : ({x1}, {y1}) -> ({x2}, {y2})")

        # ---------------------------------------
        # DRAW PLATE BOUNDING BOX
        # ---------------------------------------

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            image,
            f"Plate {confidence:.2f}",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # ---------------------------------------
        # CROP LICENSE PLATE
        # ---------------------------------------

        plate_crop = image[
            max(0, y1):min(image.shape[0], y2),
            max(0, x1):min(image.shape[1], x2)
        ]

        if plate_crop.size == 0:
            print("Warning: Plate crop is empty.")
            continue

        crop_name = f"plate_crop_{plate_count}.jpg"

        cv2.imwrite(
            crop_name,
            plate_crop
        )

        print(f"Crop saved : {crop_name}")
        print()


# ---------------------------------------
# FINAL RESULT
# ---------------------------------------

print("================================")
print("FINAL RESULT")
print("================================")

if plate_count == 0:
    print("No license plate detected.")
else:
    print(f"Total license plates detected: {plate_count}")


# ---------------------------------------
# SAVE ANNOTATED IMAGE
# ---------------------------------------

cv2.imwrite(
    OUTPUT_PATH,
    image
)

print(f"Output saved as: {OUTPUT_PATH}")


# ---------------------------------------
# DISPLAY OUTPUT
# ---------------------------------------

cv2.imshow(
    "License Plate Detection",
    image
)

cv2.waitKey(0)

cv2.destroyAllWindows() 