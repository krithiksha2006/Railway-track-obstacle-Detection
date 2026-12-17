from ultralytics import YOLO
import pickle
from gtts import gTTS
import os
import subprocess

# Models load pண்ணுங்க
yolo_model = YOLO('yolov8n.pt')

with open("models/severity_model.pkl", "rb") as f:
    severity_model = pickle.load(f)

# Alert messages (multilingual)
alert_messages = {
    "English": {
        "Normal": "No hazard detected. Track is clear.",
        "Low": "Caution. Minor obstacle detected ahead.",
        "Medium": "Warning. Obstacle detected. Reduce speed.",
        "High": "Danger. Obstacle on track. Apply brakes.",
        "Critical": "Critical alert. Immediate stop required."
    },
    "Tamil": {
        "Normal": "ஆபத்து இல்லை. பாதை தெளிவாக உள்ளது.",
        "Low": "எச்சரிக்கை. சிறிய தடை கண்டறியப்பட்டது.",
        "Medium": "எச்சரிக்கை. தடை கண்டறியப்பட்டது. வேகத்தை குறைக்கவும்.",
        "High": "ஆபத்து. தடையை கண்டறியப்பட்டது. பிரேக் போடவும்.",
        "Critical": "அவசர எச்சரிக்கை. உடனடியாக நிறுத்தவும்."
    }
}

def process_image(image_path, language="Tamil"):
    # Step 1: YOLOv8 detect பண்ணும்
    results = yolo_model(image_path)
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
    
    # Step 2: Severity predict பண்ணும்
    features = [[confidence, bbox_area, num_objects, object_class_encoded]]
    severity = severity_model.predict(features)[0]
    
    print(f"\n📸 Image: {image_path}")
    print(f"🎯 Objects detected: {num_objects}")
    print(f"⚠️  Severity Level: {severity}")
    
    # Step 3: Alert message get பண்ணும்
    message = alert_messages[language].get(severity, alert_messages[language]["Normal"])
    print(f"💬 Alert: {message}")
    
    # Step 4: Voice generate பண்ணும்
    lang_codes = {"English": "en", "Tamil": "ta", "Hindi": "hi"}
    tts = gTTS(text=message, lang=lang_codes[language])
    tts.save("alert.mp3")
    print("✅ alert.mp3 created")
    
    try:
        os.startfile(os.path.abspath("alert.mp3"))
        print("✅ Playback triggered")
    except Exception as e:
        print(f"Auto-play failed: {e}")
        print("Please open alert.mp3 manually to hear the voice alert.")
    
    # Result image காட்டும்
    results[0].show()
    
    return severity, message

# Test பண்ணுங்க
process_image("Railway track obstacle detection.yolov8/train/images/abnormal-266-_jpg.rf.wgMPV3eQMhJERPBEirp0.jpg", language="English")