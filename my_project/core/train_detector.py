# core/train_detector.py
from ultralytics import YOLO

def train_and_save_model(dataset_path, model_output_path="models/ingredient_detector.keras"):
    print("Training YOLO ingredient detector...")

    model = YOLO("yolov8n.pt")  # nano model (fast)

    model.train(
        data=dataset_path,      # YAML dataset
        imgsz=640,
        epochs=30,
        batch=8,
        device="cpu"
    )

    # Save as .keras
    model.export(format="keras", imgsz=640, dynamic=False)
    print(f"Model saved at {model_output_path}")


if __name__ == "__main__":
    train_and_save_model("data/ingredient_dataset.yaml")
