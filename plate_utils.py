"""
plate_utils.py
Helper functions for license plate cropping, preprocessing, and OCR.
"""

import cv2
import numpy as np


def crop_plate(frame: np.ndarray, bbox: tuple) -> np.ndarray | None:
    """
    Crop the license plate region from a frame using the bounding box.

    Args:
        frame: Full video frame (BGR numpy array).
        bbox:  (x1, y1, x2, y2) bounding box coordinates.

    Returns:
        Cropped plate image, or None if the region is invalid.
    """
    x1, y1, x2, y2 = map(int, bbox)
    h, w = frame.shape[:2]

    # Clamp coordinates to frame boundaries
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2]


def preprocess_plate(img: np.ndarray) -> np.ndarray:
    """
    Preprocess a cropped plate image to improve OCR accuracy.

    Steps:
      1. Convert to grayscale
      2. Upscale (if very small) for better OCR
      3. Apply CLAHE for contrast normalisation
      4. Denoise with a bilateral filter

    Args:
        img: Cropped BGR plate image.

    Returns:
        Preprocessed grayscale image.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Upscale small plates so OCR has enough resolution
    scale = 1
    if gray.shape[1] < 100:
        scale = 3
    elif gray.shape[1] < 200:
        scale = 2

    if scale > 1:
        gray = cv2.resize(
            gray,
            (gray.shape[1] * scale, gray.shape[0] * scale),
            interpolation=cv2.INTER_CUBIC,
        )

    # Contrast Limited Adaptive Histogram Equalisation
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Bilateral filter — smoothes noise while preserving edges
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    return gray


def read_plate_text(reader, img: np.ndarray) -> str:
    """
    Run EasyOCR on a preprocessed plate image and return the best text.

    Args:
        reader: Initialised easyocr.Reader instance.
        img:    Preprocessed (grayscale) plate image.

    Returns:
        Recognised plate string (uppercase, spaces stripped),
        or an empty string if nothing was detected.
    """
    results = reader.readtext(
        img,
        detail=1,
        paragraph=False,
        mag_ratio=2.0,  # Upscales internally before OCR for better accuracy
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", # Blocks random junk chars
    )

    if not results:
        return ""

    # Pick the result with the highest confidence
    best = max(results, key=lambda r: r[2])
    text = best[1].strip().upper()

    # Basic sanity filter — keep only alphanumeric characters and hyphens
    cleaned = "".join(ch for ch in text if ch.isalnum() or ch == "-")
    return cleaned


def draw_overlay(
    frame: np.ndarray,
    bbox: tuple,
    text: str,
    font_scale: float = 0.75,
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw a bounding box and recognised text on the frame.

    Args:
        frame:      Full video frame (BGR).
        bbox:       (x1, y1, x2, y2) bounding box.
        text:       Recognised plate text (or empty string).
        font_scale: OpenCV font scale.
        thickness:  Text / rectangle line thickness.

    Returns:
        Annotated frame.
    """
    x1, y1, x2, y2 = map(int, bbox)
    colour = (0, 220, 0) if text else (0, 165, 255)  # green if read, orange if not

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)

    if text:
        label = f" {text} "
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        # Background pill behind text
        cv2.rectangle(
            frame,
            (x1, y1 - th - baseline - 6),
            (x1 + tw, y1),
            colour,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1, y1 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness,
        )

    return frame
