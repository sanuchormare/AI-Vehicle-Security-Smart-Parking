from ultralytics import YOLO
import cv2

model = YOLO("yolo11n.pt")

image_path = "test_car1.jpg"

results = model(image_path)

for result in results:
    annotated_frame = result.plot()

    cv2.imwrite("vehicle_detection_output.jpg", annotated_frame)

    cv2.imshow("Vehicle Detection", annotated_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("Detection completed successfully")
print("Output saved as vehicle_detection_output.jpg")