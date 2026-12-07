from PIL import Image

from predict import predict_image
from color import extract_colors
from attributes import MetadataIndex


def analyze_garment_crop(
    image: Image.Image,
    model,
    class_names,
    device,
    temp_path: str,
    meta_index,
    n_colors: int = 3,
    top_k: int = 3,
) -> dict:
    pred = predict_image(
        image_path=temp_path,
        model=model,
        class_names=class_names,
        device=device,
        top_k=top_k,
    )

    try:
        color_result = extract_colors(image, n_colors=n_colors)
    except Exception:
        color_result = {
            "dominant_color": "unknown",
            "dominant_hex": "#000000",
            "color_palette": [],
            "color_distribution": [],
        }

    if meta_index is not None:
        attributes = meta_index.lookup(temp_path)
    else:
        attributes = {
            "gender": None,
            "season": None,
            "base_colour": None,
            "article_type": None,
            "product_name": None,
            "source": "metadata_index_not_loaded",
        }

    attributes["predicted_category"] = pred["category"]
    attributes["confidence"] = pred["confidence"]
    return {
        "category": pred["category"],
        "confidence": pred["confidence"],
        "top_predictions": pred["top_predictions"],
        "dominant_color": color_result["dominant_color"],
        "dominant_hex": color_result["dominant_hex"],
        "color_palette": color_result["color_palette"],
        "color_distribution": color_result["color_distribution"],
        "attributes": attributes,
    }
