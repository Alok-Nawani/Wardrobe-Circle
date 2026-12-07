import base64
import io

from PIL import Image, ImageOps


def decode_upload(contents: bytes) -> Image.Image:
    if not contents:
        raise ValueError("Empty image.")
    image = Image.open(io.BytesIO(contents))
    return ImageOps.exif_transpose(image).convert("RGB")


def encode_png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_image_base64(
    value: str,
    preserve_alpha: bool = False,
    background: tuple[int, int, int] = (244, 242, 237),
) -> Image.Image:
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    raw = base64.b64decode(value, validate=True)
    image = Image.open(io.BytesIO(raw))
    if preserve_alpha:
        return image.convert("RGBA")
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background_image = Image.new("RGBA", rgba.size, (*background, 255))
        return Image.alpha_composite(background_image, rgba).convert("RGB")
    return image.convert("RGB")
