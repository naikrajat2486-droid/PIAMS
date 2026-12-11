"""
PIAMS - Dual YOLO Pothole Detection
Compares baseline and customised pothole detection models.
"""

from pathlib import Path
import sys

import cv2
import torch
import numpy as np

from ultralytics import YOLO


# Project paths
AI_DIR = Path(__file__).resolve().parent
PROJECT_DIR = AI_DIR.parent

CUSTOM_WEIGHTS = AI_DIR / "Pothole_detection_yolov7customised.pt"

BASELINE_WEIGHTS = (
    PROJECT_DIR
    / "RoadDamageDetection-main"
    / "Trained_Models"
    / "pothole_detection_basicyolov7.pt"
)

BASELINE_REPO = (
    PROJECT_DIR
    / "RoadDamageDetection-main"
    / "yolov5_baseline"
)

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

# Cached models
_custom_model = None
_baseline_model = None


def load_custom_model():
    global _custom_model

    if _custom_model is None:
        if not CUSTOM_WEIGHTS.exists():
            raise FileNotFoundError(
                f"Custom model not found: {CUSTOM_WEIGHTS}"
            )

        _custom_model = YOLO(str(CUSTOM_WEIGHTS))

    return _custom_model


def load_baseline_model():
    global _baseline_model

    if _baseline_model is None:
        if not BASELINE_WEIGHTS.exists():
            raise FileNotFoundError(
                f"Baseline model not found: {BASELINE_WEIGHTS}"
            )

        if not BASELINE_REPO.exists():
            raise FileNotFoundError(
                f"YOLOv5 repository not found: {BASELINE_REPO}"
            )

        sys.path.insert(0, str(BASELINE_REPO))

        from models.experimental import attempt_load

        _baseline_model = attempt_load(
            str(BASELINE_WEIGHTS),
            device="cpu"
        )

        _baseline_model.eval()

    return _baseline_model


def detect_baseline(image_path):
    model = load_baseline_model()

    from utils.augmentations import letterbox
    from utils.general import non_max_suppression

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read uploaded image.")

    resized = letterbox(
        image,
        (640, 640),
        stride=32,
        auto=True
    )[0]

    tensor = torch.from_numpy(
        np.ascontiguousarray(
            resized[:, :, ::-1].transpose(2, 0, 1)
        )
    ).float().unsqueeze(0) / 255.0

    with torch.no_grad():
        prediction = model(tensor)[0]

    detections = non_max_suppression(
        prediction,
        CONFIDENCE_THRESHOLD,
        IOU_THRESHOLD
    )[0]

    results = []

    if detections is not None:
        for detection in detections:
            class_id = int(detection[5])

            results.append({
                "damage": model.names[class_id],
                "confidence": round(
                    float(detection[4]) * 100, 2
                )
            })

    return results


def detect_custom(image_path):
    model = load_custom_model()

    results = model.predict(
        source=str(image_path),
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        verbose=False
    )

    predictions = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])

            predictions.append({
                "damage": model.names[class_id],
                "confidence": round(
                    float(box.conf[0]) * 100, 2
                )
            })

    return predictions


def compare_damage(image_path):
    """
    Run both models on the same image.
    """

    return {
        "baseline": detect_baseline(image_path),
        "customised": detect_custom(image_path)
    }


def detect_damage(image_path):
    """
    Backward-compatible function.
    Returns customised model predictions.
    """

    return detect_custom(image_path)
