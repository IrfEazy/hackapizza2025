"""Canonical, checksum-verified response storage. Never deserializes code."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

CACHE_VERSION = 1


class CacheError(RuntimeError):
    pass


class OfflineCacheMiss(CacheError):
    pass


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


class DiskCache:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()

    def key(self, endpoint, request, context=None):
        return digest({"version": CACHE_VERSION, "endpoint": endpoint, "request": request, "context": context or {}})

    def get(self, key):
        if not isinstance(key, str) or len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
            raise CacheError("Invalid cache key")
        path = self.directory / (key + ".json")
        if not path.exists():
            return None
        try:
            if path.is_symlink():
                raise ValueError
            document = json.loads(path.read_text(encoding="utf-8"))
            payload = document["payload"]
            if document["key"] != key or document["version"] != CACHE_VERSION or digest(payload) != document["sha256"]:
                raise ValueError
            return payload
        except (ValueError, KeyError, TypeError, OSError):
            raise CacheError("Response cache is corrupt; no network retry permitted") from None

    def put(self, key, payload):
        if not isinstance(key, str) or len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
            raise CacheError("Invalid cache key")
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        data = canonical({"version": CACHE_VERSION, "key": key, "sha256": digest(payload), "payload": payload})
        name = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as temporary:
                name = temporary.name
                temporary.write(data)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(name, self.directory / (key + ".json"))
        finally:
            if name and os.path.exists(name):
                os.unlink(name)
