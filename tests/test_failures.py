"""Failed documents, lost paid responses and dish aliases."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hackapizza.budget import BudgetError
from hackapizza.cli import main
from hackapizza.entities import load_aliases, load_mapping
from hackapizza.extract.pipeline import extract_corpus
from hackapizza.extract.sections import build_vocabulary
from hackapizza.llm import LLMResult, LostResponseError, OpenAIGateway, ProviderError
from hackapizza.qa import pipeline

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gpt-5-nano-2025-08-07"


class Gateway:
    """Answers each request with ``responses[source text]``; an exception value is raised."""
    config = json.loads((ROOT / "config/models.json").read_text())

    def __init__(self, responses):
        self.responses, self.requests = responses, []

    def invoke(self, request, **kwargs):
        self.requests.append((request, kwargs["config_hash"]))
        user = request["messages"][1]["content"]
        value = next((value for key, value in self.responses.items() if key in user), {})
        if isinstance(value, Exception):
            raise value
        return LLMResult({"choices": [{"message": {"content": json.dumps(value)}}]}, {})


# One dish the source does not list: a rejected fact, not a failed document.
GHOST = {"dishes": [{"name": "ghost", "quote": "ghost"}]}


def manifest(*texts):
    return {"documents": [{"source": f"Menu/{i}.pdf", "source_sha256": str(i), "pages": [{"page": 1, "text": text}]}
                          for i, text in enumerate(texts)]}


class FailedDocumentTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name, value in (("mapping.json", {"dish": 1}), ("aliases.json", {}),
                            ("ingested.json", manifest("first\ndish", "second"))):
            (self.root / name).write_text(json.dumps(value))
        (self.root / "data/Misc").mkdir(parents=True)
        (self.root / "data/Misc/Distanze.csv").write_text(",P\nP,0\n")
        self.config = {"mapping": "mapping.json", "dish_aliases": "aliases.json", "ingested": "ingested.json",
                       "extraction": "extraction.json", "store": "store.sqlite", "index": "index.json", "chat_model": MODEL}
        (self.root / "config.json").write_text(json.dumps(self.config))

    def patched(self, gateway):
        def index(data, _gateway, out):
            out.write_text(json.dumps({"source_identity": pipeline.digest(data),
                                       "embedding_model": gateway.config["embedding_model"]}))
        return patch.multiple(pipeline, project_path=lambda value: self.root / value,
                              gateway_from=lambda *a: gateway, build_index=index)

    def cli(self, gateway, *argv):
        out, errors = io.StringIO(), io.StringIO()
        with self.patched(gateway), redirect_stdout(out), redirect_stderr(errors):
            try:
                code = main(list(argv))
            except SystemExit as stopped:
                code = stopped.code
        return code, out.getvalue(), errors.getvalue()

    def extract(self, gateway):
        return self.cli(gateway, "extract", "--config", str(self.root / "config.json"),
                        "--ingested", str(self.root / "ingested.json"), "--out", str(self.root / "out.json"))

    def test_extract_reports_failed_documents_and_exits_nonzero(self):
        code, out, _ = self.extract(Gateway({"first": GHOST, "second": ProviderError("fixed message")}))
        self.assertEqual(code, 1)
        summary = json.loads(out)
        self.assertEqual(summary["failed_documents"],
                         [{"source": "Menu/1.pdf", "error_type": "ProviderError", "message": "fixed message"}])
        self.assertEqual((summary["menus"], summary["rule_documents"], summary["rejected_facts"] > 0), (1, 0, True))
        self.assertTrue((self.root / "out.json").exists())

    def test_rejected_facts_alone_are_not_a_failure(self):
        code, out, _ = self.extract(Gateway({"first": GHOST}))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["failed_documents"], [])
        self.assertGreater(json.loads(out)["rejected_facts"], 0)

    def test_non_object_response_is_a_failed_document(self):
        for value in ([], "secret", None):
            with self.subTest(value=value):
                code, out, _ = self.extract(Gateway({"second": value}))
                self.assertEqual((code, json.loads(out)["failed_documents"]),
                                 (1, [{"source": "Menu/1.pdf", "error_type": "NonObjectResponse"}]))

    def test_only_own_error_messages_are_recorded(self):
        for error, message in ((BudgetError("fixed"), "fixed"), (RuntimeError("secret source text"), None)):
            with self.subTest(error=type(error).__name__):
                result = extract_corpus(manifest("first"), {"dish": 1}, Gateway({"first": error}), self.root / "o.json")
                self.assertEqual(result["failures"][0].get("message"), message)
                self.assertNotIn("secret", json.dumps(result))

    def test_lost_response_stops_before_the_next_request(self):
        gateway = Gateway({"first": LostResponseError("Paid response was lost")})
        with self.assertRaises(LostResponseError):
            extract_corpus(manifest("first", "second"), {"dish": 1}, gateway, self.root / "o.json")
        self.assertEqual(len(gateway.requests), 1)
        code, _, errors = self.extract(gateway)
        self.assertEqual((code, errors), (1, "LostResponseError: Paid response was lost\n"))

    def test_failed_cache_save_raises_the_lost_response_error(self):
        response = {"model": MODEL, "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        gateway = OpenAIGateway(self.root / "cache", self.root / "ledger.sqlite", ROOT / "config/models.json",
                                offline=False, transport=lambda *a: (response, None))
        request = {"model": MODEL, "messages": [{"role": "user", "content": "q"}], "max_completion_tokens": 10,
                   "reasoning_effort": gateway.config["models"][MODEL]["reasoning_effort"]}
        with patch.object(gateway.cache, "put", side_effect=OSError), \
                patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}), self.assertRaises(LostResponseError):
            gateway.invoke(request, run_id="r", stage="extract", config_hash="h")

    def test_new_incomplete_extraction_is_refused_and_removed(self):
        with self.patched(Gateway({"second": ProviderError("fixed message")})), \
                patch.object(pipeline, "build_store", side_effect=AssertionError("Store built")):
            with self.assertRaisesRegex(ValueError, r"Menu/1.pdf \(fixed message\).*--accept-failed"):
                pipeline.prepare_assets(self.config)
        self.assertFalse((self.root / "extraction.json").exists())
        with self.patched(Gateway({})):
            pipeline.prepare_assets(self.config)[2].close()
        self.assertTrue((self.root / "store.sqlite").exists())

    def test_extraction_chat_model_creates_and_reuses_the_extraction(self):
        newer = {**self.config, "chat_model": "newer", "extraction_chat_model": MODEL}
        plain, keyed = Gateway({}), Gateway({})
        with self.patched(plain):
            pipeline.prepare_assets(self.config)[2].close()
        (self.root / "extraction.json").unlink()
        with self.patched(keyed):
            pipeline.prepare_assets(newer)[2].close()
            self.assertEqual(keyed.requests, plain.requests)
            pipeline.prepare_assets(newer)[2].close()
            with self.assertRaisesRegex(ValueError, "Stale extraction"):
                pipeline.prepare_assets({**self.config, "chat_model": "newer"})

    def test_existing_extraction_is_kept_and_needs_explicit_acceptance(self):
        gateway = Gateway({"first": GHOST, "second": ProviderError("x")})
        self.extract(gateway)
        (self.root / "out.json").rename(self.root / "extraction.json")
        with self.patched(gateway):
            with self.assertRaisesRegex(ValueError, "failed documents"):
                pipeline.prepare_assets(self.config)
            self.assertTrue((self.root / "extraction.json").exists())
            self.assertFalse((self.root / "store.sqlite").exists())
            for config, accept in (({**self.config, "accepted_failed_documents": ["Menu/1.pdf"]}, ()),
                                   (self.config, ["Menu/1.pdf"])):
                pipeline.prepare_assets(config, accept_failed=accept)[2].close()

    def test_acceptance_and_alias_path_stay_out_of_the_request_identity(self):
        hashes = []
        for extra in ({}, {"accepted_failed_documents": ["Menu/1.pdf"], "extraction_chat_model": "other"}):
            (self.root / "config.json").write_text(json.dumps({"mapping": "mapping.json", **extra}))
            (self.root / "config").mkdir(exist_ok=True)
            (self.root / "config/dish-aliases.json").write_text("{}")
            gateway = Gateway({})
            self.extract(gateway)
            hashes.append([config_hash for _, config_hash in gateway.requests])
        (self.root / "config.json").write_text(json.dumps({"mapping": "mapping.json", "dish_aliases": "aliases.json"}))
        gateway = Gateway({})
        self.extract(gateway)
        self.assertEqual([hashes[0]] * 2, [hashes[1], [config_hash for _, config_hash in gateway.requests]])

    def test_cli_and_new_extraction_apply_the_configured_aliases(self):
        (self.root / "mapping.json").write_text('{"pizza nova": 1}')
        (self.root / "aliases.json").write_text('{"Pizza Nuova": "Pizza Nova"}')
        (self.root / "ingested.json").write_text(json.dumps(manifest("Menu\nPizza Nuova\nIngredienti:\nFarina")))
        raw = {"dishes": [{"name": "Pizza Nuova", "quote": "Pizza Nuova"}]}

        def check(path):
            result = json.loads((self.root / path).read_text())
            self.assertEqual([dish["name"] for dish in result["menus"][0]["value"]["dishes"]], ["Pizza Nova"])

        # The vocabulary must see the alias too: it is a dish title, not a term.
        with patch("hackapizza.extract.pipeline.build_vocabulary", wraps=build_vocabulary) as vocabulary:
            self.extract(Gateway({"Menu": raw}))
            check("out.json")
            with self.patched(Gateway({"Menu": raw})):
                pipeline.prepare_assets(self.config)[2].close()
            check("extraction.json")
        self.assertEqual([call.args[2].get("pizza nuova") for call in vocabulary.call_args_list], [1, 1])

    def test_answer_passes_repeated_acceptance(self):
        seen = []

        def prepare(config, **kwargs):
            seen.append(kwargs["accept_failed"])
            raise ProviderError("stop")

        with patch.object(pipeline, "prepare_assets", prepare):
            code, _, errors = self.cli(Gateway({}), "answer", "--config", str(self.root / "config.json"),
                                       "--out", "unused", "--accept-failed", "a", "--accept-failed", "b")
        self.assertEqual((code, errors, seen), (1, "ProviderError: stop\n", [["a", "b"]]))


class DishAliasTests(unittest.TestCase):
    MAPPING = {"pizza nova": 1, "torta": 2}
    TEXT = "Ristorante R\nMenu\nPizza Nuova\nIngredienti:\nFarina\nTorta\nTesto."

    def test_alias_heading_is_stored_under_the_canonical_name_without_changing_requests(self):
        # The provider may answer with either spelling.
        for spelling in ("Pizza Nuova", "Pizza Nova"):
            raw = {"dishes": [{"name": spelling, "quote": spelling, "ingredients": [{"name": "Farina", "quote": "Farina"}]}]}
            plain, aliased = Gateway({"Menu": raw}), Gateway({"Menu": raw})
            with self.subTest(spelling=spelling), tempfile.TemporaryDirectory() as folder:
                extract_corpus(manifest(self.TEXT), self.MAPPING, plain, Path(folder) / "a.json")
                result = extract_corpus(manifest(self.TEXT), self.MAPPING, aliased, Path(folder) / "b.json",
                                        aliases={"pizza nuova": "Pizza Nova"})
                dish = next(d for d in result["menus"][0]["value"]["dishes"] if d["dish_id"] == 1)
                self.assertEqual((dish["name"], dish["quote"]), ("Pizza Nova", "Pizza Nuova"))
                self.assertEqual([(fact["name"], fact["proposed"]) for fact in dish["ingredients"]], [("Farina", True)])
                self.assertEqual(result["canonical_dishes"], self.MAPPING)
                self.assertEqual(aliased.requests, plain.requests)

    def test_alias_change_makes_the_extraction_stale(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "mapping.json").write_text(json.dumps(self.MAPPING))
            (root / "ingested.json").write_text(json.dumps(manifest(self.TEXT)))
            (root / "aliases.json").write_text('{"Pizza Nuova": "Pizza Nova"}')
            extract_corpus(manifest(self.TEXT), self.MAPPING, Gateway({}), root / "extraction.json",
                           config={"chat_model": MODEL})
            config = {"mapping": "mapping.json", "dish_aliases": "aliases.json", "ingested": "ingested.json",
                      "extraction": "extraction.json", "chat_model": MODEL}
            gateway = SimpleNamespace(config=Gateway.config)
            with patch.multiple(pipeline, project_path=lambda value: root / value, gateway_from=lambda *a: gateway):
                with self.assertRaisesRegex(ValueError, "Stale extraction"):
                    pipeline.prepare_assets(config)

    def test_invalid_aliases_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "aliases.json"
            for value in ({"x": "absent"}, {"Torta": "Pizza Nova"}, {"x": "Torta", "X": "Torta"}, ["x"]):
                path.write_text(json.dumps(value))
                with self.subTest(value=value), self.assertRaises(ValueError):
                    load_aliases(path, self.MAPPING)

    def test_shipped_aliases_match_the_dish_mapping(self):
        mapping = load_mapping(ROOT / "data/Misc/dish_mapping.json")
        aliases = load_aliases(ROOT / "config/dish-aliases.json", mapping)
        self.assertEqual(mapping[aliases["mandragora e radici"].casefold()], 120)


if __name__ == "__main__":
    unittest.main()
