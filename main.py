

import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import easyocr
from ultralytics import YOLO

import config
from plate_utils import crop_plate, draw_overlay, preprocess_plate, read_plate_text


# ── Helpers ──────────────────────────────────────────────────────────────────

def open_video(source) -> cv2.VideoCapture:
    """Open webcam or video file; exit on failure."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        sys.exit(1)
    return cap


def init_log(path: str) -> csv.writer:
    """Create / open the CSV log file and return a writer."""
    f = open(path, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    # Write header only if the file is new / empty
    if Path(path).stat().st_size == 0:
        writer.writerow(["timestamp", "plate_text", "confidence"])
    return writer, f


def draw_fps(frame, fps: float) -> None:
    """Draw FPS counter in the top-left corner."""
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2,
    )


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 55)
    print("  Real-Time License Plate Detection & Recognition")
    print("=" * 55)

    # ── 1. Load models ──────────────────────────────────────
    print("[INFO] Loading YOLOv8 model …")
    model = YOLO(config.MODEL_PATH)

    print("[INFO] Loading EasyOCR …")
    reader = easyocr.Reader(config.OCR_LANGUAGES, gpu=True)

    # ── 2. Open video source ────────────────────────────────
    print(f"[INFO] Opening video source: {config.VIDEO_SOURCE}")
    cap = open_video(config.VIDEO_SOURCE)

    # ── 3. Set up output video writer ─────────────────────
    out_writer = None
    if isinstance(config.VIDEO_SOURCE, str):   # only for file inputs
        src_fps    = cap.get(cv2.CAP_PROP_FPS) or 25
        src_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc     = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter("output.mp4", fourcc, src_fps, (src_w, src_h))
        print(f"[INFO] Output video will be saved to: output.mp4  ({src_w}x{src_h} @ {src_fps:.1f} fps)")

    # ── 4. Optional CSV log ─────────────────────────────────
    log_writer, log_file = None, None
    if config.SAVE_LOG:
        log_writer, log_file = init_log(config.LOG_FILE)
        print(f"[INFO] Logging detections to: {config.LOG_FILE}")

    # ── 4. Frame loop ────────────────────────────────────────
    print(f"[INFO] Starting — press Q in the video window to quit.\n")
    prev_time = time.time()
    seen_plates: set[str] = set()          # deduplicate log entries
    plate_cache = {}                       # extremely speeds up checking (1 OCR per car)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of video or no frame received.")
                break

            # ── FPS ────────────────────────────────────────
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            # ── YOLOv8 tracking (assigns IDs) ──────────────
            results = model.track(frame, conf=config.CONFIDENCE_THRESHOLD, verbose=False, persist=True)

            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf   = float(box.conf[0])

                    # Filter to vehicles (skip if class filter is set)
                    if config.VEHICLE_CLASS_IDS and cls_id not in config.VEHICLE_CLASS_IDS:
                        continue

                    # Tracking ID
                    track_id = int(box.id[0]) if box.id is not None else "Unknown"
                    bbox = box.xyxy[0].tolist()   # [x1, y1, x2, y2]

                    # ── Crop & OCR (Optimised for Accuracy & Speed) ──
                    cached_plate = plate_cache.get(track_id, "")
                    plate_text = cached_plate

                    # Keep running OCR if we haven't found a full valid plate length yet (>= 5)
                    if len(cached_plate) < 5:
                        plate_img = crop_plate(frame, bbox)
                        if plate_img is not None:
                            processed = preprocess_plate(plate_img)
                            new_text = read_plate_text(reader, processed)

                            # If we found a longer/clearer plate string, update the cache!
                            if len(new_text) > len(cached_plate):
                                plate_text = new_text
                                plate_cache[track_id] = plate_text

                                # Console output for newly identified better plate
                                log_key = f"{track_id}-{plate_text}"
                                if log_key not in seen_plates:
                                    seen_plates.add(log_key)
                                    ts = datetime.now().strftime("%H:%M:%S")
                                    print(f"  [{ts}]  🚗  Car {track_id} | Plate: {plate_text}  (conf {conf:.2f})")

                                    if log_writer:
                                        log_writer.writerow([ts, plate_text, f"{conf:.2f}"])

                    # ── Draw overlay ───────────────────────
                    draw_overlay(
                        frame, bbox, plate_text,
                        font_scale=config.FONT_SCALE,
                        thickness=config.FONT_THICKNESS,
                    )

            # ── FPS overlay ────────────────────────────────
            draw_fps(frame, fps)

            # ── Write to output file (full resolution) ─────────
            if out_writer:
                out_writer.write(frame)

            # ── Display (Resized for small screen) ───────────
            # Resize the window display to be smaller and fit well on screen
            display_frame = cv2.resize(frame, (960, 540))
            cv2.imshow(config.WINDOW_TITLE, display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Quit key pressed.")
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")

    finally:
        cap.release()
        if out_writer:
            out_writer.release()
            print("[INFO] Output saved → output.mp4")
        cv2.destroyAllWindows()
        if log_file:
            log_file.close()
        print("[INFO] Resources released. Goodbye!")



if __name__ == "__main__":
    main()
