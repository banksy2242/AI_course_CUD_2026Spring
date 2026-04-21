import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw
from ultralytics import YOLO


class SmartCampusApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Campus Detection System")
        self.root.geometry("1400x900")
        self.root.configure(bg="#111111")

        self.model_path = "runs/detect/runs/smart_campus_train-3/weights/best.pt"
        if not os.path.exists(self.model_path):
            messagebox.showerror("Model Error", f"Model not found:\n{self.model_path}")
            self.root.destroy()
            return

        self.model = YOLO(self.model_path)

        self.image_path = None
        self.original_pil = None
        self.result_pil = None

        self._build_ui()

    def _build_ui(self):
        title = tk.Label(
            self.root,
            text="Smart Campus Detection System",
            font=("Helvetica", 20, "bold"),
            fg="white",
            bg="#111111"
        )
        title.pack(pady=15)

        top_frame = tk.Frame(self.root, bg="#111111")
        top_frame.pack(fill="both", expand=True, padx=20, pady=10)

        self.left_frame = tk.Frame(top_frame, bg="#1b1b1b", bd=0, highlightthickness=1, highlightbackground="#333333")
        self.left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.right_frame = tk.Frame(top_frame, bg="#1b1b1b", bd=0, highlightthickness=1, highlightbackground="#333333")
        self.right_frame.pack(side="left", fill="both", expand=True, padx=(10, 0))

        left_title = tk.Label(
            self.left_frame,
            text="Original Image",
            font=("Helvetica", 14, "bold"),
            fg="white",
            bg="#1b1b1b"
        )
        left_title.pack(pady=10)

        right_title = tk.Label(
            self.right_frame,
            text="Detection Result",
            font=("Helvetica", 14, "bold"),
            fg="white",
            bg="#1b1b1b"
        )
        right_title.pack(pady=10)

        self.left_image_label = tk.Label(
            self.left_frame,
            text="No image selected",
            font=("Helvetica", 12),
            fg="#bbbbbb",
            bg="#1b1b1b"
        )
        self.left_image_label.pack(fill="both", expand=True, padx=10, pady=10)

        self.right_image_label = tk.Label(
            self.right_frame,
            text="No result yet",
            font=("Helvetica", 12),
            fg="#bbbbbb",
            bg="#1b1b1b"
        )
        self.right_image_label.pack(fill="both", expand=True, padx=10, pady=10)

        control_frame = tk.Frame(self.root, bg="#111111")
        control_frame.pack(fill="x", padx=20, pady=10)

        button_frame = tk.Frame(control_frame, bg="#111111")
        button_frame.pack(side="left")

        self.choose_button = tk.Button(
            button_frame,
            text="Choose Image",
            command=self.choose_image,
            font=("Helvetica", 12, "bold"),
            bg="#2b3440",
            fg="black",
            activebackground="#2559b8",
            activeforeground="white",
            padx=18,
            pady=10,
            bd=0
        )
        self.choose_button.pack(side="left", padx=(0, 10))

        self.run_button = tk.Button(
            button_frame,
            text="Run Detection",
            command=self.run_detection,
            font=("Helvetica", 12, "bold"),
            bg="#2b3440",
            fg="black",
            activebackground="#18703d",
            activeforeground="white",
            padx=18,
            pady=10,
            bd=0
        )
        self.run_button.pack(side="left", padx=(0, 10))

        self.save_button = tk.Button(
            button_frame,
            text="Save Result",
            command=self.save_result,
            font=("Helvetica", 12, "bold"),
            bg="#2b3440",
            fg="black",
            activebackground="#444444",
            activeforeground="white",
            padx=18,
            pady=10,
            bd=0
        )
        self.save_button.pack(side="left")

        slider_frame = tk.Frame(control_frame, bg="#111111")
        slider_frame.pack(side="right")

        slider_label = tk.Label(
            slider_frame,
            text="Confidence Threshold",
            font=("Helvetica", 11),
            fg="white",
            bg="#111111"
        )
        slider_label.pack(anchor="e")

        self.conf_var = tk.DoubleVar(value=0.25)
        self.conf_scale = tk.Scale(
            slider_frame,
            from_=0.05,
            to=0.90,
            resolution=0.05,
            orient="horizontal",
            variable=self.conf_var,
            length=260,
            bg="#111111",
            fg="white",
            troughcolor="#333333",
            highlightthickness=0
        )
        self.conf_scale.pack(anchor="e")

        info_frame = tk.Frame(self.root, bg="#0c0c0c", highlightthickness=1, highlightbackground="#333333")
        info_frame.pack(fill="x", padx=20, pady=(0, 20))

        self.info_text = tk.Text(
            info_frame,
            height=8,
            bg="#0c0c0c",
            fg="white",
            font=("Helvetica", 11),
            bd=0,
            wrap="word"
        )
        self.info_text.pack(fill="both", expand=True, padx=12, pady=12)
        self.info_text.insert("1.0", "Status: Ready.\nChoose an image to begin.")
        self.info_text.config(state="disabled")

    def set_info(self, text):
        self.info_text.config(state="normal")
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert("1.0", text)
        self.info_text.config(state="disabled")

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*")
            ]
        )

        if not path:
            return

        self.image_path = path
        self.original_pil = Image.open(path).convert("RGB")
        self.result_pil = None

        self.display_image(self.original_pil, self.left_image_label)
        self.right_image_label.config(image="", text="No result yet")
        self.right_image_label.image = None

        w, h = self.original_pil.size
        self.set_info(
            f"Status: Image selected\n"
            f"Image: {os.path.basename(path)}\n"
            f"Path: {path}\n"
            f"Image Size: {w} x {h}\n"
            f"Detection: Not run yet\n"
            f"Confidence Threshold: {self.conf_var.get():.2f}\n"
            f"Model: {os.path.basename(self.model_path)}"
        )

    def display_image(self, pil_image, widget):
        max_w = 580
        max_h = 520

        image = pil_image.copy()
        image.thumbnail((max_w, max_h))

        tk_img = ImageTk.PhotoImage(image)
        widget.config(image=tk_img, text="")
        widget.image = tk_img

    def run_detection(self):
        if not self.image_path:
            messagebox.showwarning("No Image", "Please choose an image first.")
            return

        conf = float(self.conf_var.get())

        results = self.model.predict(
            source=self.image_path,
            conf=conf,
            imgsz=416,
            device="cpu",
            verbose=False
        )

        result = results[0]
        image = Image.open(self.image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        best_box = None
        best_conf = -1.0

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                score = float(box.conf[0].item())
                if score > best_conf:
                    best_conf = score
                    best_box = box

        detection_name = "None"
        confidence_text = "N/A"

        if best_box is not None:
            x1, y1, x2, y2 = best_box.xyxy[0].tolist()
            cls_id = int(best_box.cls[0].item())
            detection_name = self.model.names[cls_id]
            confidence_text = f"{best_conf:.2f}"

            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=4)

        self.result_pil = image
        self.display_image(self.result_pil, self.right_image_label)

        w, h = image.size
        self.set_info(
            f"Status: Detection complete\n"
            f"Image: {os.path.basename(self.image_path)}\n"
            f"Detection: {detection_name}\n"
            f"Confidence: {confidence_text}\n"
            f"Image Size: {w} x {h}\n"
            f"Confidence Threshold: {conf:.2f}\n"
            f"Model: {os.path.basename(self.model_path)}"
        )

    def save_result(self):
        if self.result_pil is None:
            messagebox.showwarning("No Result", "Run detection first.")
            return

        save_path = filedialog.asksaveasfilename(
            title="Save result image",
            defaultextension=".jpg",
            filetypes=[
                ("JPEG image", "*.jpg"),
                ("PNG image", "*.png"),
                ("All files", "*.*")
            ]
        )

        if not save_path:
            return

        self.result_pil.save(save_path)
        messagebox.showinfo("Saved", f"Result saved to:\n{save_path}")


def main():
    root = tk.Tk()
    app = SmartCampusApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()