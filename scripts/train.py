from ultralytics import YOLO

print("train.py started")

def main():
    print("Loading YOLO model...")
    model = YOLO("yolov8n.pt")

    print("Starting training...")
    model.train(
        data="dataset/data.yaml",
        epochs=8,
        imgsz=416,
        batch=8,
        device="cpu",
        project="runs",
        name="smart_campus_train",
        pretrained=True,
        patience=5,
        workers=2,
        verbose=True
    )

    print("Training finished.")

if __name__ == "__main__":
    main()