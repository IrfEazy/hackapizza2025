"""Conservative name matching; normalize accents without erasing them."""

import json
from pathlib import Path
import unicodedata


def normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).replace("\u2019", "'").split()).casefold()


def load_mapping(path: Path) -> dict[str, int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Dish mapping must be a nonempty object")
    result = {}
    ids = set()
    for name, dish_id in raw.items():
        if not isinstance(name, str) or type(dish_id) is not int or dish_id < 0:
            raise ValueError("Invalid dish mapping record")
        key = normalize_name(name)
        if key in result or dish_id in ids:
            raise ValueError("Dish mapping alias collision or duplicate ID")
        result[key] = dish_id
        ids.add(dish_id)
    return result


def resolve_name(name: str, mapping: dict[str, int]) -> int | None:
    return mapping.get(normalize_name(name))
