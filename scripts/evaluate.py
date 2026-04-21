from ultralytics import YOLO
import os

def main():
    model_path = "runs/detect/runs/smart_campus_train-3/weights/best.pt"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(model_path)

    metrics = model.val(
        data="dataset/data.yaml",
        split="test",
        imgsz=416,
        batch=8,
        device="cpu",
        project="runs",
        name="smart_campus_eval"
    )

    print("\nEvaluation complete")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")

if __name__ == "__main__":
    main()