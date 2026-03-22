from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # medium model is ideal for M3 Pro

model.train(
    data="data.yaml",  # your dataset config
    epochs=80,  # M3 Pro can handle longer training
    imgsz=640,  # standard YOLO size
    batch=4,  # M3 Pro 18GB handles this easily
    device="mps",  # Apple Metal GPU
    workers=8,  # fast dataloading on M3 Pro
    optimizer="AdamW",  # best optimizer for Apple Silicon
    amp=True,  # mixed precision (huge speed boost)
    patience=30,  # early stopping
    verbose=True
)

# Validate after training
model.val(device="mps")
