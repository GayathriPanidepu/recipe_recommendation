# core/ingredient_detection.py
import cv2
from ultralytics import YOLO

class IngredientDetector:
    def __init__(self, model_path="models/ingredient_detector.keras"):
        self.model = YOLO(model_path)

    def detect(self, image_path):
        results = self.model(image_path)
        detected = []

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            score  = float(box.conf[0])
            label = self.model.names[cls_id]

            if score > 0.40:
                detected.append(label)

        return list(set(detected))  # unique ingredients
