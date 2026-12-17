from ultralytics import YOLO
import os
import pandas as pd

model = YOLO('yolov8n.pt')

# unga dataset folder path (already work ஆன path use பண்ணுங்க)
image_folder = "Railway track obstacle detection.yolov8/train/images"

results_list = []

# Ella images-லயும் loop pண்ணுங்க
image_files = [f for f in os.listdir(image_folder) if f.endswith((".jpg", ".jpeg", ".png"))]

print(f"Total images found: {len(image_files)}")

for idx, img_file in enumerate(image_files):
    img_path = os.path.join(image_folder, img_file)
    results = model(img_path)
    
    boxes = results[0].boxes
    num_objects = len(boxes)
    
    if num_objects > 0:
        # Largest object-ஐ main hazard ah eduthukurom
        areas = [(box.xywh[0][2] * box.xywh[0][3]).item() for box in boxes]
        max_idx = areas.index(max(areas))
        main_class = model.names[int(boxes[max_idx].cls)]
        confidence = float(boxes[max_idx].conf)
        bbox_area = areas[max_idx]
    else:
        main_class = "none"
        confidence = 0
        bbox_area = 0
    
    results_list.append({
        "image": img_file,
        "object_class": main_class,
        "confidence": confidence,
        "bbox_area": bbox_area,
        "num_objects": num_objects
    })
    
    print(f"[{idx+1}/{len(image_files)}] Processed: {img_file} -> {main_class}")

# CSV-ல save pண்ணுங்க
df = pd.DataFrame(results_list)
os.makedirs("outputs", exist_ok=True)
df.to_csv("outputs/features.csv", index=False)

print("\n✅ Done! Results saved to outputs/features.csv")