import cv2
import threading
from ultralytics import YOLO
from PIL import Image, ImageTk
import tkinter as tk


class YOLOGUI:
    def __init__(self, model_path="runs/detect/runs/train/weights/best.pt"):
        # Load YOLO model
        self.model = YOLO(model_path)

        # Create main window
        self.window = tk.Tk()
        self.window.title("YOLOv8 Object Detection")
        self.window.geometry("900x700")
        self.window.configure(bg="#1e1e1e")

        # Title label
        self.title_label = tk.Label(
            self.window,
            text="YOLOv8 Live Detection",
            font=("Arial", 22, "bold"),
            fg="white",
            bg="#1e1e1e"
        )
        self.title_label.pack(pady=10)

        # Video display area
        self.video_label = tk.Label(self.window, bg="#1e1e1e")
        self.video_label.pack()

        # Control buttons
        self.btn_frame = tk.Frame(self.window)
        self.btn_frame.pack(pady=20)

        self.start_btn = tk.Button(
            self.btn_frame,
            text="Start Camera",
            font=("Arial", 14),
            command=self.start_camera,
            width=15,
            bg="white",
            fg="#4CAF50"
        )
        self.start_btn.grid(row=0, column=0, padx=10)

        self.stop_btn = tk.Button(
            self.btn_frame,
            text="Stop Camera",
            font=("Arial", 14),
            command=self.stop_camera,
            width=15,
            bg="white",
            fg="#4CAF50"
        )
        self.stop_btn.grid(row=0, column=1, padx=10)

        self.running = False
        self.cap = None

        self.window.mainloop()

    def start_camera(self):
        if not self.running:
            self.running = True
            self.cap = cv2.VideoCapture(0)
            threading.Thread(target=self.update_frame, daemon=True).start()

    def stop_camera(self):
        self.running = False
        if self.cap:
            self.cap.release()

    def update_frame(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            # Run YOLO detection
            results = self.model(frame, verbose=False)
            annotated = results[0].plot()

            # Convert to Tkinter format
            img = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            img = img.resize((800, 500))
            imgtk = ImageTk.PhotoImage(image=img)

            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        # Clear screen when stopped
        self.video_label.configure(image="")


if __name__ == "__main__":
    YOLOGUI("runs/detect/runs/train/weights/best.pt")
