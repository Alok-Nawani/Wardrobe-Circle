import io

from PIL import Image, ImageDraw


def decode_mask(mask, width: int, height: int) -> Image.Image:
    if isinstance(mask, dict):
        size = mask.get("size")
        counts = mask.get("counts")
        if size and isinstance(counts, list):
            return _decode_uncompressed_rle(size, counts, width, height)
        if size and isinstance(counts, str):
            return _decode_coco_rle(size, counts, width, height)

    if isinstance(mask, str):
        if mask.startswith("data:"):
            mask = mask.split(",", 1)[1]
        import base64
        raw = base64.b64decode(mask)
        try:
            decoded = Image.open(io.BytesIO(raw)).convert("L")
            return decoded.resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            pass

    if isinstance(mask, list):
        canvas = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(canvas)
        polygons = mask if len(mask) and isinstance(mask[0], list) else [mask]
        for polygon in polygons:
            if len(polygon) >= 6:
                pts = [(polygon[i], polygon[i + 1]) for i in range(0, len(polygon) - 1, 2)]
                draw.polygon(pts, fill=255)
        return canvas

    raise ValueError("Unsupported segmentation mask format.")


def _decode_coco_rle(size: list[int], counts: str, width: int, height: int) -> Image.Image:
    import numpy as np

    run_lengths = []
    position = 0
    while position < len(counts):
        value = 0
        shift = 0
        more = True
        last_chunk = 0
        while more:
            if position >= len(counts):
                raise ValueError("Truncated COCO RLE counts.")
            last_chunk = ord(counts[position]) - 48
            if last_chunk < 0 or last_chunk > 0x3f:
                raise ValueError("Invalid character in COCO RLE counts.")
            value |= (last_chunk & 0x1f) << (5 * shift)
            more = bool(last_chunk & 0x20)
            position += 1
            shift += 1
        if last_chunk & 0x10:
            value |= -1 << (5 * shift)
        if len(run_lengths) > 2:
            value += run_lengths[-2]
        if value < 0:
            raise ValueError("Negative run length in COCO RLE.")
        run_lengths.append(value)

    mask = _decode_uncompressed_rle(size, run_lengths, width, height)
    return mask


def _decode_uncompressed_rle(size: list[int], counts: list[int], width: int, height: int) -> Image.Image:
    import numpy as np
    h, w = int(size[0]), int(size[1])
    pixels = np.zeros(h * w, dtype=np.uint8)
    index = 0
    value = 0
    for count in counts:
        if index + int(count) > pixels.size:
            raise ValueError("COCO RLE runs exceed the declared mask dimensions.")
        if value:
            pixels[index:index + int(count)] = 255
        index += int(count)
        value = 1 - value
    if index != pixels.size:
        raise ValueError("COCO RLE runs do not fill the declared mask dimensions.")
    pixels = pixels.reshape((h, w), order="F")
    image = Image.fromarray(pixels, mode="L")
    if (w, h) != (width, height):
        image = image.resize((width, height), Image.Resampling.NEAREST)
    return image
