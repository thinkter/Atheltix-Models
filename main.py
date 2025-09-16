from ultralytics import YOLO
import cv2

model = YOLO("yolo11n-pose.pt")

# Set up the display window with a specific size
cv2.namedWindow('YOLOv11 Tracking', cv2.WINDOW_NORMAL)
cv2.resizeWindow('YOLOv11 Tracking', 200, 120)  # Width, Height

results = model.track('output.webm', show=True, save=True)

