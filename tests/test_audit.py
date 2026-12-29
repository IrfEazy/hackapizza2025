"""Fresh-clone policy checks use tiny synthetic files, never corpus copies."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("audit", Path(__file__).parents[1] / "scripts/audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    items = []
    policy = json.loads((Path(__file__).parents[1] / "config/audit-policy.json").read_text())
    for name in ["data/source.txt", "submission.csv", "output/menus.csv", *policy["allowed_absent_regenerable_files"]]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic bytes")
        items.append({"path": name, "bytes": path.stat().st_size, "sha256": audit.digest(path)})
    return tmp_path, {"files": items}, policy


def test_declared_index_absence_allowed(snapshot):
    root, inventory, policy = snapshot
    for name in policy["allowed_absent_regenerable_files"]:
        (root / name).unlink()
    paths, absent = audit.check_inventory(inventory, policy)
    assert len(paths) == 10 and absent == set(policy["allowed_absent_regenerable_files"])


@pytest.mark.parametrize("name", ["data/source.txt", "submission.csv", "output/menus.csv"])
def test_missing_source_fails(snapshot, name):
    root, inventory, policy = snapshot
    (root / name).unlink()
    with pytest.raises(ValueError, match="Missing/unsafe source"):
        audit.check_inventory(inventory, policy)


@pytest.mark.parametrize("name", ["data/source.txt", "data/menus_metadata.pkl"])
def test_changed_source_or_retained_index_fails(snapshot, name):
    root, inventory, policy = snapshot
    (root / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source changed"):
        audit.check_inventory(inventory, policy)


def test_dangling_optional_symlink_fails(snapshot):
    root, inventory, policy = snapshot
    path = root / "data/menus_metadata.pkl"
    path.unlink()
    path.symlink_to(root / "missing")
    with pytest.raises(ValueError, match="Missing/unsafe source"):
        audit.check_inventory(inventory, policy)


def test_policy_outside_inventory_fails(snapshot):
    _, inventory, policy = snapshot
    policy["allowed_absent_regenerable_files"].append("data/not-in-inventory.pkl")
    with pytest.raises(ValueError, match="outside frozen inventory"):
        audit.check_inventory(inventory, policy)
