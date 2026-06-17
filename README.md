# 🚗 Real-Time License Plate Detection & Recognition

Detects and reads car license plates from a **webcam or video file** in real time using **YOLOv8** + **EasyOCR**.

---

## 📦 Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```
> First run will auto-download the YOLOv8 model (~6 MB) and EasyOCR language data.

---

## 🎬 Get a Sample Test Video

```bash
python download_sample.py
```

Downloads a free traffic clip (`sample_video.mp4`) to test the detector immediately.
Then set `VIDEO_SOURCE = "sample_video.mp4"` in `config.py`.

---

## 🏋️ Train a Custom Model (Better Accuracy)

The default `yolov8n.pt` is a generic model. For higher plate-detection accuracy, train a custom one:

```bash
python train.py
```

- **Automatically** downloads a public license plate dataset (~600 images)
- Trains YOLOv8n for 50 epochs (~5–20 min depending on your CPU/GPU)
- Saves the best model to `lp_detection/train/weights/best.pt`
- **Auto-updates `config.py`** so `main.py` uses it immediately

> Increase `EPOCHS` in `train.py` (e.g. `100`) for better accuracy.  
> Use `yolov8s.pt` as `BASE_MODEL` for a smarter (but slower) model.

---

## ▶️ Running

### Webcam (default)
```bash
python main.py
```

### Video file
Open `config.py` and change:
```python
VIDEO_SOURCE = "path/to/your/video.mp4"
```
Then run:
```bash
python main.py
```

Press **`Q`** in the video window to quit.

---

## ⚙️ Configuration (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `VIDEO_SOURCE` | `0` | `0` = webcam, or a video file path |
| `MODEL_PATH` | `yolov8n.pt` | YOLOv8 model (auto-downloaded) |
| `CONFIDENCE_THRESHOLD` | `0.4` | Min detection confidence (0–1) |
| `SAVE_LOG` | `True` | Save detected plates to `detections_log.csv` |
| `OCR_LANGUAGES` | `["en"]` | EasyOCR language codes |

---

## 📄 Output

- **Live window** — bounding boxes + recognised plate text overlaid on the video.
- **Console** — prints each newly detected plate with timestamp and confidence.
- **`detections_log.csv`** — timestamped log of all unique plates detected.

---

## 📁 Project Structure

```
project/
├── main.py              # Main pipeline — detection + OCR + display
├── plate_utils.py       # Crop, preprocess, OCR, draw helpers
├── config.py            # All configurable settings
├── train.py             # Train a custom YOLOv8 license plate model
├── download_sample.py   # Download a free sample test video
├── requirements.txt     # Dependencies
├── sample_video.mp4     # Created by download_sample.py
├── dataset/             # Created by train.py
├── lp_detection/        # Training output (best.pt inside)
└── detections_log.csv   # Auto-created by main.py
```

---

## 🔧 Tips

- For better accuracy on a specific country's plates, replace `MODEL_PATH` with a custom-trained YOLO model.
- Increase `CONFIDENCE_THRESHOLD` to reduce false positives in busy scenes.
- Set `gpu=True` in `plate_utils.py` → `easyocr.Reader(...)` if you have a CUDA-compatible GPU.
