from ultralytics import YOLO
import cv2
import os
import argparse
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to test image")
    parser.add_argument("--model", type=str, default="runs/detect/runs/smart_campus_train-3/weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.10)
    args = parser.parse_args()

    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    model = YOLO(args.model)

    results = model.predict(
        source=args.image,
        conf=args.conf,
        imgsz=416,
        device="cpu",
        save=False,
        verbose=False
    )

    result = results[0]
    image = cv2.imread(args.image)

    if image is None:
        raise ValueError("Could not read input image.")

    original_h, original_w = image.shape[:2]

    # Keep only the highest-confidence detection
    best_box = None
    best_conf = -1.0

    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            conf = float(box.conf[0].item())
            if conf > best_conf:
                best_conf = conf
                best_box = box

    detection_name = "None"
    confidence_text = "N/A"

    # Draw only the box
    if best_box is not None:
        x1, y1, x2, y2 = map(int, best_box.xyxy[0].tolist())
        cls_id = int(best_box.cls[0].item())
        conf = float(best_box.conf[0].item())

        detection_name = model.names[cls_id]
        confidence_text = f"{conf:.2f}"

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)

    # Larger clean black canvas around the image
    top_pad = 40
    side_pad = 50
    bottom_info_height = 170

    canvas_h = original_h + top_pad + bottom_info_height
    canvas_w = original_w + (side_pad * 2)

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    # Place image onto canvas
    y_start = top_pad
    x_start = side_pad
    canvas[y_start:y_start + original_h, x_start:x_start + original_w] = image

    # Info text
    image_name = os.path.basename(args.image)
    model_name = os.path.basename(args.model)
    image_size_text = f"{original_w} x {original_h}"
    threshold_text = f"{args.conf:.2f}"

    line1 = f"Image: {image_name}"
    line2 = f"Detection: {detection_name}"
    line3 = f"Confidence: {confidence_text}"
    line4 = f"Model: {model_name}"
    line5 = f"Image Size: {image_size_text}"
    line6 = f"Threshold: {threshold_text}"

    # Cleaner font, smaller text
    font = cv2.FONT_HERSHEY_DUPLEX
    color = (255, 255, 255)
    title_scale = 0.60
    body_scale = 0.52
    thickness = 1

    text_x = 28
    footer_y = y_start + original_h + 30
    line_gap = 24

    cv2.putText(canvas, line1, (text_x, footer_y), font, title_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(canvas, line2, (text_x, footer_y + line_gap), font, body_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(canvas, line3, (text_x, footer_y + line_gap * 2), font, body_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(canvas, line4, (text_x, footer_y + line_gap * 3), font, body_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(canvas, line5, (text_x, footer_y + line_gap * 4), font, body_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(canvas, line6, (text_x, footer_y + line_gap * 5), font, body_scale, color, thickness, cv2.LINE_AA)

    # Save output
    output_dir = "runs/predict_manual"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "prediction_clean.jpg")
    cv2.imwrite(output_path, canvas)

    # Show canvas directly without resizing -> less blur
    cv2.imshow("Prediction", canvas)
    print(f"Saved annotated image to: {output_path}")
    print("Press any key in the image window to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\nDetections:")
    print(line1)
    print(line2)
    print(line3)
    print(line4)
    print(line5)
    print(line6)

if __name__ == "__main__":
    main()