from ultralytics import YOLO

# Model load pண்ணுங்க (first time run pண்ணும்போது automatic ah download aagும், konjam neram edukkும்)
model = YOLO('yolov8n.pt')

# Test image-ல run pண்ணுங்க
results = model('test.jpg')

# Result screen-ல image ah open pண்ணி காட்டும்
results[0].show()

# Detected objects details print pண்ணும்
print("Detected objects:")
for box in results[0].boxes:
    class_name = model.names[int(box.cls)]
    confidence = float(box.conf)
    print(f"- {class_name} (confidence: {confidence:.2f})")