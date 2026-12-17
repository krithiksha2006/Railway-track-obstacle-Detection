from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="Railway track obstacle detection.yolov8/data.yaml",
    epochs=30,
    imgsz=640,
    batch=8,
    name="railway_obstacle_model"
)