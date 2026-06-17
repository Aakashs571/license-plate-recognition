# ─────────────────────────────────────────────
#  Configuration — edit these values as needed
# ─────────────────────────────────────────────

# Video source:
#   0  → default webcam
#   1  → second camera
#   "path/to/video.mp4"  → video file
VIDEO_SOURCE = "1.mp4"

# YOLOv8 model to use.
# 'yolov8n.pt' is downloaded automatically on first run.
# Replace with a custom license-plate model path if you have one.
MODEL_PATH = "yolov8n.pt"

# Minimum confidence score (0.0 – 1.0) to accept a detection
CONFIDENCE_THRESHOLD = 0.4

# YOLO class ID for cars (COCO dataset: 2 = car, 3 = motorcycle, 5 = bus, 7 = truck)
# Set to None to detect ALL objects (useful when using a custom plate-only model)
VEHICLE_CLASS_IDS = {2, 3, 5, 7}

# Save detected plate texts to a CSV log file (True / False)
SAVE_LOG = True
LOG_FILE = "detections_log.csv"

# Display window title
WINDOW_TITLE = "License Plate Detection  |  Press Q to quit"

# OCR language(s) — see EasyOCR docs for full list
OCR_LANGUAGES = ["en"]

# Font scale and thickness for on-screen text
FONT_SCALE = 0.75
FONT_THICKNESS = 2
