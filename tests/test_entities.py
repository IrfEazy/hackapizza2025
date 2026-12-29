import json

import pytest

from hackapizza.entities import load_mapping, normalize_name, resolve_name


def test_apostrophe_id93_and_unicode(tmp_path):
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps({"Il Crepuscolo dell’Unicorno": 93, "Caffè": 2}))
    mapping = load_mapping(path)
    assert resolve_name("Il Crepuscolo dell'Unicorno", mapping) == 93
    assert resolve_name("Caffe\u0300", mapping) == 2
    assert resolve_name("Caffe", mapping) is None
    assert normalize_name("  CAFFÈ   ") == "caffè"


def test_collisions_rejected(tmp_path):
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps({"Chef’s": 1, "Chef's": 2}))
    with pytest.raises(ValueError, match="collision"):
        load_mapping(path)
