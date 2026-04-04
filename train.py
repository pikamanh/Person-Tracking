from ultralytics import YOLO
import torch

model = YOLO("yolov8n.pt")
print(torch.cuda.is_available())

result = model.train(data="dataset/MOT17_training.v3i.yolov8/data.yaml", epochs=100, imgsz=640, device=0, workers=4)