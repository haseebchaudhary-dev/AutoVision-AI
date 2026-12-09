from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO

from .config import *

class InferenceEngine:
    def __init__(self):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Missing classifier checkpoint: {MODEL_PATH}. Copy resnet50_best.pth into backend/models/.")
        if not DETECTOR_PATH.is_file():
            raise FileNotFoundError(f"Missing detector weights: {DETECTOR_PATH}. Copy yolo26n.pt into backend/models/.")

        if CLASS_MAPPING_PATH.exists():
            mapping = json.loads(CLASS_MAPPING_PATH.read_text(encoding="utf-8"))
            if mapping.get("class_names") != CLASS_NAMES:
                raise ValueError("class_mapping.json class order does not match the API's 19 classes.")

        config = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8")) if MODEL_CONFIG_PATH.exists() else {}
        image_size = tuple(config.get("input_size_height_width", IMAGE_SIZE))
        normalization = config.get("normalization", {})
        mean = normalization.get("mean", IMAGENET_MEAN)
        std = normalization.get("std", IMAGENET_STD)
        self.transform = transforms.Compose([
            transforms.Resize(image_size), transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            checkpoint = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(MODEL_PATH, map_location=self.device)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError("Unexpected checkpoint format; expected model_state_dict.")
        if checkpoint.get("class_names", CLASS_NAMES) != CLASS_NAMES or int(checkpoint.get("num_classes", 19)) != 19:
            raise ValueError("Checkpoint classes do not match the expected 19-class order.")
        self.classifier = models.resnet50(weights=None)
        self.classifier.fc = nn.Linear(self.classifier.fc.in_features, len(CLASS_NAMES))
        self.classifier.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.classifier.to(self.device).eval()
        self.detector = YOLO(str(DETECTOR_PATH))

    def classify(self, crop_bgr):
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(self.classifier(tensor), dim=1)[0]
            score, idx = probs.max(dim=0)
        return CLASS_NAMES[int(idx)], float(score)

    @staticmethod
    def now():
        return datetime.now(ZoneInfo(TIMEZONE)).isoformat(timespec="seconds")

    def detect_frame(self, frame, save_dir: Path, source_name="image", video_seconds=None):
        save_dir.mkdir(parents=True, exist_ok=True)
        annotated = frame.copy()
        results = self.detector.predict(
            source=frame, conf=DETECTOR_CONFIDENCE_THRESHOLD, iou=DETECTOR_IOU,
            imgsz=DETECTOR_IMAGE_SIZE, classes=ALLOWED_DETECTOR_CLASSES, verbose=False,
        )
        records = []
        result = results[0]
        if result.boxes is None:
            return annotated, records
        for idx, box_data in enumerate(result.boxes, start=1):
            x1, y1, x2, y2 = [int(round(v)) for v in box_data.xyxy[0].cpu().tolist()]
            h, w = frame.shape[:2]
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            crop = frame[y1:y2, x1:x2].copy()
            label, class_score = self.classify(crop)
            detector_score = float(box_data.conf.item())
            # Confidence threshold applies to the 19-class classifier probability.
            if class_score < CLASSIFICATION_CONFIDENCE_THRESHOLD:
                continue
            crop_name = f"vehicle_{idx:03d}_{label}.jpg"
            cv2.imwrite(str(save_dir / crop_name), crop)
            timestamp = self.now()
            text = f"{label} | {class_score * 100:.1f}%"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 220, 90), 2)
            cv2.putText(annotated, text, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 90), 2, cv2.LINE_AA)
            records.append({
                "make_model": label,
                "classification_confidence": class_score,
                "detector_confidence": detector_score,
                "detection_time": timestamp,
                "video_timestamp_seconds": video_seconds,
                "bbox_xyxy": [x1, y1, x2, y2],
                "crop_url": f"/outputs/{save_dir.name}/{crop_name}",
            })
        cv2.putText(annotated, self.now(), (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return annotated, records
