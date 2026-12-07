import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FASHIONPEDIA_MODEL_PATH = Path(
    os.getenv(
        "FASHIONPEDIA_MODEL_PATH",
        str(PROJECT_ROOT / "fashionpedia" / "checkpoints" / "yolov8s-fashionpedia-13-seg.pt"),
    )
).expanduser()
FASHIONPEDIA_MIN_SCORE = float(os.getenv("FASHIONPEDIA_MIN_SCORE", "0.20"))
FASHIONPEDIA_IMAGE_SIZE = int(os.getenv("FASHIONPEDIA_IMAGE_SIZE", "832"))
FASHIONPEDIA_NMS_IOU = float(os.getenv("FASHIONPEDIA_NMS_IOU", "0.50"))
