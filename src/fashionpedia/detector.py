from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .config import (
    FASHIONPEDIA_IMAGE_SIZE,
    FASHIONPEDIA_MIN_SCORE,
    FASHIONPEDIA_MODEL_PATH,
    FASHIONPEDIA_NMS_IOU,
)
from .category_mapping import map_category
from .preprocessing import encode_png_base64

FASHIONPEDIA_13_CLASSES = [
    "shirt, blouse", "top, t-shirt, sweatshirt", "sweater", "cardigan",
    "jacket", "coat", "pants", "shorts", "skirt", "dress",
    "jumpsuit", "shoe", "bag, wallet",
]

_MASK_DUPLICATE_MIN_IOU = 0.75
_MASK_DUPLICATE_MIN_OVERLAP = 0.98


@dataclass
class Detection:
    index: int
    category_id: Optional[int]
    category_name: Optional[str]
    category: str
    confidence: float
    bbox: list[float]
    attributes: list[object]
    mask: str


class FashionpediaResponseError(RuntimeError):
    """Raised when the local segmentation model returns invalid output."""


class FashionpediaDetector:
    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        model=None,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else FASHIONPEDIA_MODEL_PATH
        self.model = model
        self.device = device
        self.class_names: list[str] = []

    def status(self) -> dict:
        try:
            self.load()
        except RuntimeError as exc:
            return {
                "available": False,
                "model_loaded": False,
                "configured": self.model_path.is_file(),
                "runtime": "Local Fashionpedia segmentation model is unavailable",
                "error": str(exc),
            }
        return {
            "available": True,
            "model_loaded": True,
            "configured": True,
            "runtime": "Local YOLOv8s Fashionpedia instance segmentation",
            "device": self.device,
            "classes": len(self.class_names),
        }

    def load(self) -> None:
        if self.model is None:
            if not self.model_path.is_file():
                raise RuntimeError(
                    f"Model checkpoint not found at {self.model_path}. "
                    "Download the local Fashionpedia checkpoint using the README setup steps."
                )
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Ultralytics is not installed. Install project dependencies with "
                    "`pip install -r requirements.txt`."
                ) from exc
            try:
                self.model = YOLO(str(self.model_path))
            except Exception as exc:
                raise RuntimeError(f"Could not load local segmentation checkpoint: {type(exc).__name__}") from exc

        self.class_names = self._validated_class_names(self.model.names)
        if self.device is None:
            import torch

            if torch.cuda.is_available():
                self.device = "cuda:0"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

    @staticmethod
    def _validated_class_names(model_names) -> list[str]:
        if isinstance(model_names, dict):
            try:
                names = [model_names[index] if index in model_names else model_names[str(index)] for index in range(13)]
            except KeyError as exc:
                raise FashionpediaResponseError("Checkpoint does not contain the expected 13 clothing classes") from exc
        elif isinstance(model_names, (list, tuple)):
            names = list(model_names)
        else:
            raise FashionpediaResponseError("Checkpoint class names must be a list or integer-keyed mapping")

        if names != FASHIONPEDIA_13_CLASSES:
            raise FashionpediaResponseError(
                "Checkpoint class names do not match the verified Fashionpedia-13 mapping"
            )
        return names

    def detect(self, image: Image.Image) -> list[Detection]:
        self.load()
        try:
            results = self.model.predict(
                source=image,
                conf=FASHIONPEDIA_MIN_SCORE,
                iou=FASHIONPEDIA_NMS_IOU,
                imgsz=FASHIONPEDIA_IMAGE_SIZE,
                device=self.device,
                retina_masks=True,
                verbose=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Local garment inference failed: {type(exc).__name__}") from exc
        if not isinstance(results, (list, tuple)) or len(results) != 1:
            raise FashionpediaResponseError("Model must return exactly one result for the uploaded image")

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        masks = getattr(result, "masks", None)
        if masks is None or len(masks.data) != len(boxes):
            raise FashionpediaResponseError("Detected garments do not have matching instance masks")

        detections = []
        accepted_masks: list[np.ndarray] = []
        indices = sorted(
            range(len(boxes)),
            key=lambda index: float(boxes.conf[index].item()),
            reverse=True,
        )
        for index in indices:
            class_id = int(boxes.cls[index].item())
            if not 0 <= class_id < len(self.class_names):
                raise FashionpediaResponseError(f"Detection {index} has an invalid class ID")

            confidence = float(boxes.conf[index].item())
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise FashionpediaResponseError(f"Detection {index} has an invalid confidence score")

            coordinates = boxes.xyxy[index].detach().cpu().tolist()
            if len(coordinates) != 4:
                raise FashionpediaResponseError(f"Detection {index} must have four box coordinates")
            bbox = [float(value) for value in coordinates]
            x1, y1, x2, y2 = bbox
            if (
                not all(math.isfinite(value) for value in bbox)
                or not 0 <= x1 < x2 <= image.width
                or not 0 <= y1 < y2 <= image.height
            ):
                raise FashionpediaResponseError(f"Detection {index} has a box outside the uploaded image")

            mask_array = masks.data[index].detach().cpu().numpy()
            if mask_array.ndim != 2 or not np.isfinite(mask_array).all():
                raise FashionpediaResponseError(f"Detection {index} has an invalid segmentation mask")
            mask_image = Image.fromarray((mask_array > 0.5).astype(np.uint8) * 255, mode="L")
            if mask_image.size != image.size:
                mask_image = mask_image.resize(image.size, Image.Resampling.NEAREST)
            if mask_image.getbbox() is None:
                raise FashionpediaResponseError(f"Detection {index} has an empty segmentation mask")

            binary_mask = np.asarray(mask_image, dtype=bool)
            if self._is_duplicate_mask(binary_mask, accepted_masks):
                continue

            category_name = self.class_names[class_id]
            detections.append(Detection(
                index=index,
                category_id=class_id,
                category_name=category_name,
                category=map_category(None, category_name),
                confidence=confidence,
                bbox=bbox,
                attributes=[],
                mask=encode_png_base64(mask_image),
            ))
            accepted_masks.append(binary_mask)

        return detections

    @staticmethod
    def _is_duplicate_mask(mask: np.ndarray, accepted_masks: list[np.ndarray]) -> bool:
        mask_area = int(np.count_nonzero(mask))
        for accepted_mask in accepted_masks:
            overlap = int(np.count_nonzero(np.logical_and(mask, accepted_mask)))
            if not overlap:
                continue
            smaller_area = min(mask_area, int(np.count_nonzero(accepted_mask)))
            union_area = mask_area + int(np.count_nonzero(accepted_mask)) - overlap
            if (
                overlap / smaller_area >= _MASK_DUPLICATE_MIN_OVERLAP
                and overlap / union_area >= _MASK_DUPLICATE_MIN_IOU
            ):
                return True
        return False
