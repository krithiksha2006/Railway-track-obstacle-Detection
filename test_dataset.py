from ultralytics import YOLO
import os

model = YOLO('yolov8n.pt')

# train/images folder-la irukura first image edukurom
image_folder = "train/images"
first_image = os.listdir(image_folder)[0]
image_path = os.path.join(image_folder, first_image)

print(f"Testing on: {image_path}")

results = model(image_path)
results[0].show()

print("Detected objects:")
for box in results[0].boxes:
    class_name = model.names[int(box.cls)]
    print(f"- {class_name}")