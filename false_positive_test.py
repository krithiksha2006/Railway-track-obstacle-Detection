from ultralytics import YOLO
import pickle
import pandas as pd
import os

# Models load pண்ணுங்க
yolo_model = YOLO('yolov8n.pt')

with open("models/severity_model.pkl", "rb") as f:
    severity_model = pickle.load(f)

# Labeled data load pண்ணுங்க
df = pd.read_csv("outputs/features_labeled.csv")

# Original ah "Normal" nu label ஆன images மட்டும் எடுங்க (safe images)
safe_images = df[df['severity'] == 'Normal']
print(f"Total safe (Normal) images found: {len(safe_images)}\n")

image_folder = "Railway track obstacle detection.yolov8/train/images"

results_list = []
false_positive_count = 0

for idx, row in safe_images.iterrows():
    img_path = os.path.join(image_folder, row['image'])
    
    # Pipeline run pண்ணுங்க (already trained model use pண்ணி)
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
        confidence = 0
        bbox_area = 0
        object_class_encoded = 0
    
    features = [[confidence, bbox_area, num_objects, object_class_encoded]]
    predicted_severity = severity_model.predict(features)[0]
    
    is_false_positive = predicted_severity != "Normal"
    if is_false_positive:
        false_positive_count += 1
    
    results_list.append({
        "image": row['image'],
        "actual_severity": "Normal",
        "predicted_severity": predicted_severity,
        "false_positive": is_false_positive
    })
    
    status = "❌ FALSE ALARM" if is_false_positive else "✅ Correct"
    print(f"[{idx+1}] {row['image']} -> Predicted: {predicted_severity} {status}")

# Results CSV-ல save pண்ணுங்க
result_df = pd.DataFrame(results_list)
result_df.to_csv("outputs/false_positive_results.csv", index=False)

# False Positive Rate calculate pண்ணுங்க
fpr = (false_positive_count / len(safe_images)) * 100

print(f"\n{'='*50}")
print(f"📊 FALSE POSITIVE TEST RESULTS")
print(f"{'='*50}")
print(f"Total safe images tested: {len(safe_images)}")
print(f"False alarms raised: {false_positive_count}")
print(f"False Positive Rate: {fpr:.2f}%")
print(f"{'='*50}")
print(f"\n✅ Detailed results saved to outputs/false_positive_results.csv")