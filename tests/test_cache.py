import json
import os
import tempfile
import unittest
from pathlib import Path

from hackapizza.cache import CacheError, DiskCache


class CacheTests(unittest.TestCase):
    def test_full_request_identity_and_atomic_storage(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = DiskCache(folder)
            request = {"model": "pinned", "messages": ["accenti à"], "settings": {"seed": 0}}
            key = cache.key("chat/completions", request)
            self.assertEqual(key, cache.key("chat/completions", dict(reversed(list(request.items())))))
            self.assertNotEqual(key, cache.key("embeddings", request))
            for field, value in (("model", "other"), ("messages", ["different"]), ("settings", {"seed": 1})):
                self.assertNotEqual(key, cache.key("chat/completions", dict(request, **{field: value})))
            cache.put(key, {"response": {"text": "à"}, "usage": 2})
            self.assertEqual(cache.get(key)["response"]["text"], "à")
            self.assertEqual(len(list(Path(folder).iterdir())), 1)
            path = Path(folder) / (key + ".json")
            damaged = json.loads(path.read_text())
            damaged["payload"]["usage"] = 3
            path.write_text(json.dumps(damaged))
            with self.assertRaises(CacheError):
                cache.get(key)

    def test_invalid_path_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = DiskCache(folder)
            with self.assertRaises(CacheError):
                cache.get("../escape")
            with self.assertRaises(ValueError):
                cache.key("chat", {"input": float("nan")})

    def test_relative_cache_is_anchored_before_directory_change(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first"
            second = Path(folder) / "second"
            first.mkdir()
            second.mkdir()
            try:
                os.chdir(first)
                cache = DiskCache("cache")
                key = cache.key("chat", {"input": "fixture"})
                cache.put(key, {"response": "original"})
                os.chdir(second)
                self.assertEqual(cache.get(key), {"response": "original"})
                self.assertEqual(cache.directory, first / "cache")
                self.assertFalse((second / "cache").exists())
            finally:
                os.chdir(original)
