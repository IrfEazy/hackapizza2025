"""Synthetic corpus, temporary ledger and fake transport: no network, no labels."""
import csv
import importlib.util
import json
import threading
from pathlib import Path

import pytest

from hackapizza.budget import SpendLedger
from hackapizza.cache import DiskCache
from hackapizza.llm import OpenAIGateway

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("direct_reading", ROOT / "scripts/direct_reading.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
MODEL = "gpt-6-luna"


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder")
    documents = {"Misc/manual.pdf": "MANUAL TEXT", "Codice/code.pdf": "CODE PDF", "Codice/code.docx": "CODE DOCX",
                 "Blogpost/post.html": "BLOG TEXT", "Menu/b.pdf": "SECOND MENU Zuppa\nDue", "Menu/a.pdf": "FIRST MENU Zuppa Uno"}

    def write(name, value):
        (tmp_path / name).write_text(value, encoding="utf-8")

    write("ingested.json", json.dumps({"documents": [{"source": key, "pages": [{"text": value}]}
                                                    for key, value in documents.items()]}))
    write("distances.csv", "/,X\nX,0\n")
    write("mapping.json", json.dumps({"Zuppa Uno": 1, "Zuppa Due": 2}))
    write("aliases.json", json.dumps({"Zupa Due": "Zuppa Due"}))
    write("questions.csv", "row_id,domanda\n7,Q7\n8,Q8\n9,Q9\n")
    write("config.json", json.dumps({"chat_model": MODEL, "reasoning_effort": "medium",
                                     **{key: str(tmp_path / name) for key, name in (
                                         ("ingested", "ingested.json"), ("distances", "distances.csv"),
                                         ("mapping", "mapping.json"), ("dish_aliases", "aliases.json"))}}))
    calls, lock, replies = [], threading.Lock(), {}

    def transport(endpoint, request, key):
        menu = request["messages"][2]["content"][0]["text"]
        with lock:
            calls.append(request)
            number = len(calls)
        # A test overrides the reply of call n, or of every call with key 0.
        override = replies.get(number, replies.get(0))
        if isinstance(override, Exception):
            raise override
        if isinstance(override, float):
            threading.Event().wait(override)
        names = ["Zuppa Uno", "Inventata"] if "FIRST" in menu else ["ZUPA  DUE"]
        content = json.dumps({"dishes": [{"name": name, "quote": "q"} for name in names]})
        if isinstance(override, str):
            content = override
        return {"model": MODEL, "choices": [{"message": {"content": content}}], "usage": {
            "prompt_tokens": 100, "completion_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 40}}}, None

    def gateways(config, online=False):
        return OpenAIGateway(tmp_path / "cache", tmp_path / "spend.sqlite", ROOT / "config/models-gpt-6-luna.json",
                             offline=not online, transport=transport)

    def run(*extra):
        return runner.main(["--config", str(tmp_path / "config.json"), "--questions", str(tmp_path / "questions.csv"),
                            "--out", str(tmp_path / "out.csv"), *extra], gateways=gateways)

    run.replies = replies
    return run, calls, tmp_path, gateways


def test_order_mapping_and_free_resume(case, capsys):
    run, calls, root, _ = case
    assert run("--online") == 0
    assert len(calls) == 6
    first = calls[0]["messages"]
    assert [message["role"] for message in first] == ["system", "user", "user", "user"]
    # Breakpoints exactly on the references and the menu; the instruction and question stay strings.
    assert isinstance(first[0]["content"], str) and isinstance(first[3]["content"], str)
    [references], [menu] = first[1]["content"], first[2]["content"]
    assert references["prompt_cache_breakpoint"] == menu["prompt_cache_breakpoint"] == {"mode": "explicit"}
    references, menu = references["text"], menu["text"]
    assert "CODE DOCX" in references and "CODE PDF" not in references
    assert references.index("MANUAL TEXT") < references.index("CODE DOCX") < references.index("X,0")
    assert "FIRST MENU" in menu and "BLOG TEXT" in menu
    assert set(calls[0]) == {"model", "messages", "max_completion_tokens", "reasoning_effort", "response_format"}
    assert first[3]["content"] == "QUESTION:\nQ7"
    # Menus are consecutive and each one starts with the first question.
    assert ["FIRST" in call["messages"][2]["content"][0]["text"] for call in calls] == [True] * 3 + [False] * 3
    assert calls[3]["messages"][3]["content"] == "QUESTION:\nQ7"
    with (root / "out.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [{"row_id": row, "result": "[1, 2]"} for row in "789"]
    summary = json.loads((root / "out.evidence.json").read_text())["summary"]
    assert summary["unmapped_names"] == 3 and summary["cached_tokens"] == 240 and summary["input_tokens"] == 600
    assert float(summary["charged_usd"]) > 0
    capsys.readouterr()
    assert run("--max-usd", "0", "--rows", "8") == 0
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["cache_hits"] == 2 and resumed["charged_usd"] == "0" and len(calls) == 6


def test_prefix_request_completes_before_the_others():
    events, lock = [], threading.Lock()

    def call(references, menu, question, label):
        with lock:
            events.append(("start", menu, question))
        threading.Event().wait(0.02)
        with lock:
            events.append(("end", menu, question))

    runner.ask_all(call, "R", "", [("Menu/a", "a"), ("Menu/b", "b")], {"1": "q1", "2": "q2", "3": "q3"}, 4)
    assert len(events) == 12
    for start in (0, 6):
        assert [event[0::2] for event in events[start:start + 2]] == [("start", "q1"), ("end", "q1")]
        assert len({event[1] for event in events[start:start + 6]}) == 1


def test_offline_miss_never_dispatches(case):
    run, calls, root, _ = case
    with pytest.raises(SystemExit):
        run()
    assert not calls and not (root / "out.csv").exists() and not (root / "spend.sqlite").exists()


def test_spending_limit_stops_before_dispatch(case, capsys):
    run, calls, root, gateways = case
    with pytest.raises(SystemExit):
        run("--online", "--max-usd", "0.000001")
    assert not calls
    # Room for one worst-case reservation plus a little: stops part way and keeps what it paid.
    with pytest.raises(SystemExit):
        run("--online", "--max-usd", "0.01", "--workers", "1")
    paid = len(calls)
    assert 0 < paid < 6 and "--max-usd" in capsys.readouterr().err
    gateway = gateways({}, True)
    assert SpendLedger.summary(gateway.ledger())["statuses"] == {"complete": paid}
    assert run("--online") == 0 and len(calls) == 6


def rows(root):
    with (root / "out.csv").open(newline="") as stream:
        return {row["row_id"]: row["result"] for row in csv.DictReader(stream)}


def test_reservations_are_settled(case):
    run, calls, _, _ = case
    # Holds one worst-case reservation (about 0.009) plus five actual charges, not two reservations.
    assert run("--online", "--max-usd", "0.012", "--workers", "1") == 0 and len(calls) == 6


def test_limit_counts_concurrent_reservations(case, capsys):
    run, calls, _, _ = case
    run.replies[0] = 0.3
    with pytest.raises(SystemExit):
        run("--online", "--max-usd", "0.012", "--workers", "4")
    assert len(calls) == 2 and "--max-usd" in capsys.readouterr().err


def test_one_provider_error_continues(case, capsys):
    run, calls, root, _ = case
    run.replies[2] = OSError("boom")
    assert run("--online", "--workers", "1") == 1 and len(calls) == 6
    first = json.loads(capsys.readouterr().out)
    [failure] = first["failures"]
    assert failure["request_id"] and "Menu/a.pdf" == failure["menu"]
    assert first["incomplete_rows"] == [failure["row_id"]] and set(rows(root)) == set("789")
    # The rerun refuses the unresolved request, names it, and charges nothing.
    assert run("--online") == 1 and len(calls) == 6
    again = json.loads(capsys.readouterr().out)
    assert again["failures"][0]["request_id"] == failure["request_id"] and again["charged_usd"] == "0"


def test_five_consecutive_failures_stop(case, capsys):
    run, calls, root, _ = case
    run.replies[0] = OSError("boom")
    with pytest.raises(SystemExit):
        run("--online", "--workers", "1")
    assert len(calls) == 5 and not (root / "out.csv").exists()
    output = capsys.readouterr()
    assert len(json.loads(output.out)["failures"]) == 5 and "consecutive" in output.err


def test_unreadable_reply_gets_one_second_attempt(case, capsys):
    run, calls, _, _ = case
    run.replies[2] = "not json"
    assert run("--online", "--workers", "1") == 0 and len(calls) == 7
    capsys.readouterr()
    assert run() == 0 and len(calls) == 7
    assert json.loads(capsys.readouterr().out)["charged_usd"] == "0"


def test_unreadable_twice_is_a_failure(case, capsys):
    run, calls, _, _ = case
    run.replies.update({1: "not json", 2: "not json"})
    assert run("--online", "--workers", "1") == 1 and len(calls) == 7
    assert json.loads(capsys.readouterr().out)["incomplete_rows"] == ["7"]


def test_foreign_dish_and_unselected_rows(case, capsys):
    run, _, root, _ = case
    run.replies[0] = json.dumps({"dishes": [{"name": "Zuppa Due", "quote": "q"}]})
    assert run("--online", "--rows", "8") == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["foreign_names"] == 1 and summary["selected_rows"] == ["8"]
    assert rows(root) == {"7": "[]", "8": "[2]", "9": "[]"}


def test_unresolved_requests_do_not_count_toward_the_stop(case, capsys):
    run, calls, root, _ = case
    run.replies[0] = OSError("boom")
    with pytest.raises(SystemExit):
        run("--online", "--workers", "1")
    run.replies.clear()
    capsys.readouterr()
    # The five unresolved requests are refused in a row; the remaining healthy one still completes.
    assert run("--online", "--workers", "1") == 1 and len(calls) == 6
    assert len(json.loads(capsys.readouterr().out)["failures"]) == 5 and rows(root)["9"] == "[2]"


def test_success_resets_the_failure_streak(case, capsys):
    run, calls, root, _ = case
    (root / "questions.csv").write_text("row_id,domanda\n" + "".join(f"{n},Q{n}\n" for n in range(6)), encoding="utf-8")
    run.replies.update({number: OSError("boom") for number in range(2, 13, 2)})
    assert run("--online", "--workers", "1") == 1 and len(calls) == 12
    assert len(json.loads(capsys.readouterr().out)["failures"]) == 6


def test_lost_response_stops_dispatch_at_once(case, capsys, monkeypatch):
    run, calls, _, _ = case
    put = DiskCache.put

    def broken(cache, key, value):
        if len(calls) == 2:
            raise OSError("disk full")
        put(cache, key, value)

    monkeypatch.setattr(DiskCache, "put", broken)
    with pytest.raises(SystemExit):
        run("--online", "--workers", "1")
    assert len(calls) == 2 and "LostResponseError" in capsys.readouterr().err
