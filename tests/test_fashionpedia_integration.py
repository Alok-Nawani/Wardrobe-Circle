import pytest
from PIL import Image

from src.fashionpedia.category_mapping import map_category
from src.fashionpedia.segmentation import decode_mask
from src.fashionpedia.crop_extraction import extract_mask_crop, extract_bbox_crop
from src.fashionpedia.detector import (
    FASHIONPEDIA_13_CLASSES,
    FashionpediaDetector,
    FashionpediaResponseError,
)


def test_category_mapping_garments_and_parts():
    assert map_category(0, None) == "Tops"
    assert map_category(10, None) == "Dresses"
    assert map_category(23, None) == "Footwear"
    assert map_category(28, "collar") == "Unknown"
    assert map_category(26, "umbrella") == "Unknown"


def test_polygon_mask_decoding_and_mask_crop():
    mask = decode_mask([0, 0, 10, 0, 10, 10, 0, 10], 20, 20)
    source = Image.new("RGB", (20, 20), "red")
    crop, bounds = extract_mask_crop(source, mask, padding=0.0)
    assert crop.mode == "RGBA"
    assert crop.size == (11, 11)
    assert bounds == (0, 0, 11, 11)
    assert crop.getpixel((5, 5))[3] == 255


def test_uncompressed_rle_decoding():
    mask = decode_mask({"size": [2, 2], "counts": [2, 2]}, 2, 2)
    assert mask.size == (2, 2)
    assert mask.getpixel((0, 0)) == 0
    assert mask.getpixel((1, 0)) == 255


def test_compressed_coco_rle_decoding():
    # COCO compressed encoding for runs [2, 2] on a 2x2 column-major mask.
    mask = decode_mask({"size": [2, 2], "counts": "22"}, 2, 2)
    assert mask.getpixel((0, 0)) == 0
    assert mask.getpixel((1, 0)) == 255


def test_malformed_coco_rle_is_rejected():
    try:
        decode_mask({"size": [2, 2], "counts": "2"}, 2, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed COCO RLE should not silently decode")


def test_bbox_crop():
    source = Image.new("RGB", (100, 100), "blue")
    crop, bounds = extract_bbox_crop(source, [10, 10, 50, 50], padding=0.0)
    assert crop.size == (40, 40)
    assert bounds == (10, 10, 50, 50)


def test_upload_applies_exif_orientation_before_rgb_conversion():
    import io

    from src.fashionpedia.preprocessing import decode_upload

    buffer = io.BytesIO()
    image = Image.new("RGB", (2, 3), "white")
    exif = image.getexif()
    exif[274] = 6
    image.save(buffer, format="JPEG", exif=exif)

    decoded = decode_upload(buffer.getvalue())
    assert decoded.size == (3, 2)
    assert decoded.mode == "RGB"


def test_detector_status_without_local_checkpoint(tmp_path):
    detector = FashionpediaDetector(model_path=tmp_path / "missing.pt")
    status = detector.status()
    assert status["available"] is False
    assert status["configured"] is False
    assert "Model checkpoint not found" in status["error"]


def test_detector_uses_local_model_for_multiple_masked_garments():
    import torch

    class Boxes:
        xyxy = torch.tensor([[10, 10, 30, 40], [50, 60, 90, 90]], dtype=torch.float32)
        cls = torch.tensor([0, 11], dtype=torch.float32)
        conf = torch.tensor([0.91, 0.84], dtype=torch.float32)

        def __len__(self):
            return len(self.cls)

    class Masks:
        data = torch.zeros((2, 100, 100), dtype=torch.float32)
        data[0, 10:40, 10:30] = 1
        data[1, 60:90, 50:90] = 1

    class Result:
        boxes = Boxes()
        masks = Masks()

    class Model:
        names = {index: name for index, name in enumerate(FASHIONPEDIA_13_CLASSES)}

        def predict(self, **kwargs):
            self.kwargs = kwargs
            return [Result()]

    model = Model()
    detector = FashionpediaDetector(model=model, device="cpu")
    detections = detector.detect(Image.new("RGB", (100, 100), "white"))

    assert len(detections) == 2
    assert [item.category for item in detections] == ["Tops", "Footwear"]
    assert [item.category_name for item in detections] == ["shirt, blouse", "shoe"]
    assert model.kwargs["device"] == "cpu"
    assert model.kwargs["iou"] == 0.5
    assert model.kwargs["retina_masks"] is True
    assert decode_mask(detections[0].mask, 100, 100).getbbox() == (10, 10, 30, 40)
    assert decode_mask(detections[1].mask, 100, 100).getbbox() == (50, 60, 90, 90)


def test_detector_suppresses_near_identical_masks_but_keeps_distinct_garments():
    import torch

    class Boxes:
        xyxy = torch.tensor([
            [10, 10, 50, 50],
            [10, 10, 50, 50],
            [45, 10, 85, 50],
        ], dtype=torch.float32)
        cls = torch.tensor([0, 4, 2], dtype=torch.float32)
        conf = torch.tensor([0.91, 0.84, 0.88], dtype=torch.float32)

        def __len__(self):
            return len(self.cls)

    class Masks:
        data = torch.zeros((3, 100, 100), dtype=torch.float32)
        data[0, 10:50, 10:50] = 1
        data[1, 10:50, 10:50] = 1
        data[2, 10:50, 45:85] = 1

    class Result:
        boxes = Boxes()
        masks = Masks()

    class Model:
        names = {index: name for index, name in enumerate(FASHIONPEDIA_13_CLASSES)}

        def predict(self, **kwargs):
            return [Result()]

    detector = FashionpediaDetector(model=Model(), device="cpu")
    detections = detector.detect(Image.new("RGB", (100, 100), "white"))

    assert [item.index for item in detections] == [0, 2]
    assert [item.category_name for item in detections] == [
        "shirt, blouse",
        "sweater",
    ]


def test_detector_rejects_checkpoint_with_unverified_class_names():
    class Model:
        names = {0: "shirt", 1: "not-the-verified-class-map"}

    detector = FashionpediaDetector(model=Model(), device="cpu")
    with pytest.raises(FashionpediaResponseError, match="expected 13 clothing classes"):
        detector.load()


def test_detector_rejects_detected_boxes_without_matching_masks():
    import torch

    class Boxes:
        xyxy = torch.tensor([[10, 10, 30, 40]], dtype=torch.float32)
        cls = torch.tensor([0], dtype=torch.float32)
        conf = torch.tensor([0.91], dtype=torch.float32)

        def __len__(self):
            return 1

    class Result:
        boxes = Boxes()
        masks = None

    class Model:
        names = {index: name for index, name in enumerate(FASHIONPEDIA_13_CLASSES)}

        def predict(self, **kwargs):
            return [Result()]

    detector = FashionpediaDetector(model=Model(), device="cpu")
    with pytest.raises(FashionpediaResponseError, match="matching instance masks"):
        detector.detect(Image.new("RGB", (100, 100), "white"))


def test_detect_reports_unavailable_local_model(monkeypatch):
    import asyncio

    from fastapi import HTTPException
    from api import main as api_main

    class Detector:
        def status(self):
            return {"available": False, "error": "local checkpoint is missing"}

    monkeypatch.setattr(api_main, "_fp_detector", Detector())
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(api_main.fashionpedia_detect(None))
    assert exc_info.value.status_code == 503
    assert "local checkpoint is missing" in exc_info.value.detail


def test_detect_reports_invalid_local_model_output(monkeypatch):
    import asyncio
    import io

    from fastapi import HTTPException, UploadFile
    from api import main as api_main

    class Detector:
        def status(self):
            return {"available": True}

        def detect(self, image):
            raise api_main.FashionpediaResponseError("detected garment has no mask")

    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(buffer, format="PNG")
    upload = UploadFile(file=io.BytesIO(buffer.getvalue()), filename="sample.png")
    monkeypatch.setattr(api_main, "_fp_detector", Detector())
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(api_main.fashionpedia_detect(upload))
    assert exc_info.value.status_code == 500
    assert "invalid output" in exc_info.value.detail


def test_detect_returns_no_fabricated_results_when_model_finds_nothing(monkeypatch):
    import asyncio
    import io

    from fastapi import UploadFile
    from api import main as api_main

    class Detector:
        def status(self):
            return {"available": True}

        def detect(self, image):
            return []

    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(buffer, format="PNG")
    upload = UploadFile(file=io.BytesIO(buffer.getvalue()), filename="sample.png")
    monkeypatch.setattr(api_main, "_fp_detector", Detector())

    response = asyncio.run(api_main.fashionpedia_detect(upload))

    assert response.detections == []
    assert "No garments passed" in response.model_note


def test_transparent_garment_pixels_exclude_background_from_color_analysis():
    from src.color import extract_colors

    image = Image.new("RGBA", (32, 32), (240, 20, 20, 0))
    for x in range(11, 21):
        for y in range(1, 31):
            image.putpixel((x, y), (30, 80, 200, 255))

    result = extract_colors(image, n_colors=1, filter_background=False)
    assert result["dominant_hex"] == "#1e50c8"


def test_crop_analysis_preserves_mask_for_color_and_uses_rgb_for_models(monkeypatch):
    import asyncio

    from api import main as api_main

    rgba = Image.new("RGBA", (4, 4), (240, 20, 20, 0))
    rgba.putpixel((1, 1), (30, 80, 200, 255))
    captured = {}

    class Extractor:
        def extract(self, image):
            captured["embedding_image"] = image
            return [0.0] * 1280

    def analyze(**kwargs):
        captured["color_image"] = kwargs["image"]
        return {
            "category": "Tops",
            "confidence": 0.9,
            "top_predictions": [],
            "dominant_color": "blue",
            "dominant_hex": "#1e50c8",
            "color_palette": ["#1e50c8"],
            "color_distribution": [],
            "attributes": {},
        }

    monkeypatch.setattr(api_main, "_require_model", lambda: None)
    monkeypatch.setattr(api_main, "_fp_analyze_crop", analyze)
    monkeypatch.setattr(api_main, "_extractor", Extractor())
    request = api_main.FashionpediaCropAnalysisRequest(
        crop_base64=api_main._fp_encode_png(rgba),
    )

    asyncio.run(api_main.fashionpedia_analyze_crop(request))

    assert captured["color_image"].mode == "RGBA"
    assert captured["color_image"].getpixel((0, 0))[3] == 0
    assert captured["embedding_image"].mode == "RGB"
    assert captured["embedding_image"].getpixel((0, 0)) == (244, 242, 237)
