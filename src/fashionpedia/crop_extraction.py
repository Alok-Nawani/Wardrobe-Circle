from typing import Optional

from PIL import Image


def mask_bbox(mask: Image.Image, bbox: Optional[list[float]] = None, padding: float = 0.05):
    if bbox:
        x1, y1, x2, y2 = map(float, bbox)
    else:
        box = mask.getbbox()
        if not box:
            return None
        x1, y1, x2, y2 = box

    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    pad_x = width * padding
    pad_y = height * padding
    image_width, image_height = mask.size
    return (
        max(0, int(x1 - pad_x)),
        max(0, int(y1 - pad_y)),
        min(image_width, int(x2 + pad_x)),
        min(image_height, int(y2 + pad_y)),
    )


def extract_mask_crop(image: Image.Image, mask: Image.Image, padding: float = 0.05) -> tuple[Image.Image, tuple[int, int, int, int]]:
    bounds = mask_bbox(mask, padding=padding)
    if bounds is None:
        raise ValueError("Segmentation mask has no visible pixels.")
    cropped_mask = mask.crop(bounds)
    cropped_image = image.crop(bounds).convert("RGBA")
    alpha = cropped_mask.point(lambda value: 255 if value > 127 else 0)
    cropped_image.putalpha(alpha)
    return cropped_image, bounds


def extract_bbox_crop(image: Image.Image, bbox: list[float], padding: float = 0.05) -> tuple[Image.Image, tuple[int, int, int, int]]:
    dummy = Image.new("L", image.size, 255)
    bounds = mask_bbox(dummy, bbox=bbox, padding=padding)
    if bounds is None:
        raise ValueError("Invalid bounding box.")
    return image.crop(bounds).convert("RGB"), bounds
