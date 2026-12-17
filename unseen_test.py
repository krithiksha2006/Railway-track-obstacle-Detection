from ultralytics import YOLO
import pandas as pd
import os

# ==============================
# 1. LOAD MODEL
# ==============================

# Custom trained railway obstacle detection model
# Classes: 0=Animal, 1=Car, 2=Person, 3=Rock, 4=Trash, 5=Tree
yolo_model = YOLO("runs/detect/railway_obstacle_model/weights/best.pt")

# NOTE: severity_model.pkl (Random Forest) is NOT used anymore.
# It was trained on the OLD generic COCO class encoding (yolov8n.pt),
# so its class numbers do not match our new model's classes
# (0=Animal, 1=Car, 2=Person, 3=Rock, 4=Trash, 5=Tree).
# Using it here would give meaningless predictions.
# Instead we use a simple, transparent rule-based severity mapping
# that matches our new model's classes.

CLASS_NAMES = ['Animal', 'Car', 'Person', 'Rock', 'Trash', 'Tree']

# Severity rules based on real-world railway risk:
# Person / Animal / Car on track -> High risk (can cause major accident)
# Rock / Trash on track          -> Medium risk (damage / derail risk, less severe)
# Tree                           -> usually background vegetation, not on track -> Normal
SEVERITY_MAP = {
    0: "High",    # Animal
    1: "High",    # Car
    2: "High",    # Person
    3: "Medium",  # Rock
    4: "Medium",  # Trash
    5: "Normal",  # Tree (background, not an on-track obstacle)
}


# ==============================
# 2. SAFE IMAGE FOLDER
# ==============================

valid_folder = "Railway track obstacle detection.yolov8/valid/images"

all_files = os.listdir(valid_folder)

safe_images = [
    f for f in all_files
    if f.lower().startswith("empty-track")
]

print(f"Total 'Empty-Track' safe images found: {len(safe_images)}\n")


# ==============================
# 3. SETTINGS
# ==============================

CONF_THRESHOLD = 0.50

results_list = []
false_positive_count = 0


# ==============================
# 4. TEST EACH SAFE IMAGE
# ==============================

for idx, img_file in enumerate(safe_images):

    img_path = os.path.join(valid_folder, img_file)

    # YOLO prediction
    results = yolo_model(
        img_path,
        conf=CONF_THRESHOLD,
        verbose=False
    )

    boxes = results[0].boxes

    num_objects = len(boxes)


    # ==========================================
    # CASE 1: NO OBJECT DETECTED
    # ==========================================

    if num_objects == 0:

        predicted_severity = "Normal"

        confidence = 0
        bbox_area = 0
        object_class_encoded = -1
        detected_class_name = "None"

        is_false_positive = False

        status = "✅ Correct"


    # ==========================================
    # CASE 2: OBJECT DETECTED
    # ==========================================

    else:

        areas = [
            (box.xywh[0][2] * box.xywh[0][3]).item()
            for box in boxes
        ]

        max_idx = areas.index(max(areas))

        confidence = float(boxes[max_idx].conf)

        bbox_area = areas[max_idx]

        object_class_encoded = int(boxes[max_idx].cls)

        detected_class_name = CLASS_NAMES[object_class_encoded] \
            if 0 <= object_class_encoded < len(CLASS_NAMES) else "Unknown"

        # Rule-based severity (matches new model's class encoding)
        predicted_severity = SEVERITY_MAP.get(object_class_encoded, "Medium")

        is_false_positive = predicted_severity != "Normal"

        if is_false_positive:
            false_positive_count += 1

            status = "❌ FALSE ALARM"
        else:
            status = "✅ Correct"


    # ==========================================
    # SAVE RESULT
    # ==========================================

    results_list.append({
        "image": img_file,
        "predicted_severity": predicted_severity,
        "detected_class": detected_class_name,
        "false_positive": is_false_positive,
        "confidence": confidence,
        "bbox_area": bbox_area,
        "num_objects": num_objects,
        "object_class_encoded": object_class_encoded
    })


    print(
        f"[{idx+1}/{len(safe_images)}] "
        f"{img_file} -> "
        f"{predicted_severity} "
        f"(detected: {detected_class_name}) "
        f"{status}"
    )


# ==============================
# 5. SAVE CSV
# ==============================

result_df = pd.DataFrame(results_list)

os.makedirs("outputs", exist_ok=True)

result_df.to_csv(
    "outputs/unseen_false_positive_results.csv",
    index=False
)


# ==============================
# 6. CALCULATE FPR
# ==============================

fpr = (
    false_positive_count / len(safe_images)
) * 100 if len(safe_images) > 0 else 0


print("\n" + "=" * 50)
print("📊 UNSEEN DATA — FALSE POSITIVE TEST RESULTS")
print("=" * 50)

print(
    f"Total unseen safe images tested: "
    f"{len(safe_images)}"
)

print(
    f"False alarms raised: "
    f"{false_positive_count}"
)

print(
    f"False Positive Rate: "
    f"{fpr:.2f}%"
)

print("=" * 50)

print(
    "\n✅ Results saved to "
    "outputs/unseen_false_positive_results.csv"
)