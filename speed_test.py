from ultralytics import YOLO
import pickle
import pandas as pd
import time
import os

yolo_model = YOLO('yolov8n.pt')

with open("models/severity_model.pkl", "rb") as f:
    severity_model = pickle.load(f)

def process_single_image(img_path):
    results = yolo_model(img_path, verbose=False)
    boxes = results[0].boxes
    num_objects = len(boxes)
    
    if num_objects > 0:
        areas = [(box.xywh[0][2] * box.xywh[0][3]).item() for box in boxes]
        max_idx = areas.index(max(areas))
        confidence = float(boxes[max_idx].conf)
        bbox_area = areas[max_idx]
        object_class_encoded = int(boxes[max_idx].cls)
    else:
        confidence, bbox_area, object_class_encoded = 0, 0, 0
    
    features = pd.DataFrame([[confidence, bbox_area, num_objects, object_class_encoded]],
                              columns=['confidence', 'bbox_area', 'num_objects', 'object_class_encoded'])
    severity = severity_model.predict(features)[0]
    return severity

# Test images edukurom (already labeled dataset-la irundhu, 30 images)
df = pd.read_csv("outputs/features_labeled.csv")
sample_images = df['image'].head(30).tolist()
image_folder = "Railway track obstacle detection.yolov8/train/images"

print(f"Testing speed on {len(sample_images)} images...\n")

# Total time measure pண்ணுங்க
start_time = time.time()

for img in sample_images:
    img_path = os.path.join(image_folder, img)
    process_single_image(img_path)

end_time = time.time()

total_time = end_time - start_time
avg_time_per_image = total_time / len(sample_images)
fps = 1 / avg_time_per_image

print(f"{'='*50}")
print(f"📊 SPEED TEST RESULTS")
print(f"{'='*50}")
print(f"Total images processed: {len(sample_images)}")
print(f"Total time taken: {total_time:.2f} seconds")
print(f"Average time per image: {avg_time_per_image:.3f} seconds")
print(f"Speed (FPS): {fps:.2f}")
print(f"{'='*50}")
print(f"\n📌 Comparison with RAISA (BLIP-2 + Mistral-7B):")
print(f"RAISA reported speed: 0.25 FPS")
print(f"Your pipeline speed: {fps:.2f} FPS")
print(f"Speed improvement: {fps/0.25:.1f}x faster")