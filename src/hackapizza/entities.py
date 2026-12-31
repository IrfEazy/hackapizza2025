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


def load_aliases(path: Path, mapping: dict[str, int]) -> dict[str, str]:
    """Reviewed source spellings of canonical dishes: normalized alias to canonical name."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Dish aliases must be an object")
    result = {}
    for alias, target in raw.items():
        key = normalize_name(alias)
        if not isinstance(target, str) or normalize_name(target) not in mapping or key in mapping or key in result:
            raise ValueError("Dish alias with an unknown target or a colliding spelling")
        result[key] = target
    return result


def resolve_name(name: str, mapping: dict[str, int]) -> int | None:
    return mapping.get(normalize_name(name))
