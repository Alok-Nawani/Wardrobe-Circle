from typing import Optional

WARDROBE_CATEGORIES = {
    "Tops", "Bottoms", "Dresses", "Outerwear", "Footwear", "Accessories"
}

CATEGORY_MAP = {
    "0": "Tops", "shirt, blouse": "Tops",
    "1": "Tops", "top, t-shirt, sweatshirt": "Tops",
    "2": "Tops", "sweater": "Tops",
    "3": "Tops", "cardigan": "Tops",
    "4": "Outerwear", "jacket": "Outerwear",
    "5": "Outerwear", "vest": "Outerwear",
    "6": "Bottoms", "pants": "Bottoms",
    "7": "Bottoms", "shorts": "Bottoms",
    "8": "Bottoms", "skirt": "Bottoms",
    "9": "Outerwear", "coat": "Outerwear",
    "10": "Dresses", "dress": "Dresses",
    "11": "Dresses", "jumpsuit": "Dresses",
    "12": "Outerwear", "cape": "Outerwear",
    "13": "Accessories", "glasses": "Accessories",
    "14": "Accessories", "hat": "Accessories",
    "15": "Accessories", "headband, head covering, hair accessory": "Accessories",
    "16": "Accessories", "tie": "Accessories",
    "17": "Accessories", "glove": "Accessories",
    "18": "Accessories", "watch": "Accessories",
    "19": "Accessories", "belt": "Accessories",
    "20": "Unknown", "leg warmer": "Unknown",
    "21": "Unknown", "tights, stockings": "Unknown",
    "22": "Accessories", "sock": "Accessories",
    "23": "Footwear", "shoe": "Footwear",
    "24": "Accessories", "bag, wallet": "Accessories",
    "25": "Accessories", "scarf": "Accessories",
    "26": "Unknown", "umbrella": "Unknown",
}

GARMENT_PART_IDS = set(range(27, 46))


def map_category(category_id: Optional[int], category_name: Optional[str]) -> str:
    if category_id is not None:
        if int(category_id) in GARMENT_PART_IDS:
            return "Unknown"
        mapped = CATEGORY_MAP.get(str(category_id))
        if mapped:
            return mapped

    if category_name:
        normalized = category_name.strip().lower()
        mapped = CATEGORY_MAP.get(normalized)
        if mapped:
            return mapped

    return "Unknown"
