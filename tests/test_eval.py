import csv
import json

import pytest

from hackapizza.eval.scorer import evaluate, freeze, jaccard, parse_ids, split_manifest


def files(tmp_path):
    gt, submission = tmp_path / "gt.csv", tmp_path / "submission.csv"
    gt.write_text('row_id,result,Usage\n1,"1,2",Public\n2,3,Private\n')
    submission.write_text('row_id,result\n1,"1,2,2"\n2,3\n')
    return gt, submission


def test_metric_and_ids():
    assert jaccard(set(), set()) == 1
    assert jaccard({1}, set()) == 0
    assert jaccard({1, 2}, {2, 3}) == 1 / 3
    assert parse_ids("[1, 1, 2]", {1, 2}) == {1, 2}
    for invalid in ("-1", "1.0", "None", "1,,2", "99"):
        with pytest.raises(ValueError):
            parse_ids(invalid, {1, 2})


def test_public_does_not_parse_private_labels(tmp_path):
    gt, submission = files(tmp_path)
    gt.write_text('row_id,result,Usage\n1,"1,2",Public\n2,DO_NOT_PARSE,Private\n')
    artifact = evaluate(submission, gt, "public", {"name": "tiny"}, tmp_path / "public.json",
                        tmp_path / "registry.sqlite", allowed={1, 2, 3})
    assert artifact["mean_jaccard"] == 1
    assert [row["row_id"] for row in artifact["rows"]] == [1]
    assert split_manifest(gt) == {1: "public", 2: "private"}


def test_private_once_freeze_and_replay(tmp_path):
    gt, submission = files(tmp_path)
    config, registry, out = {"name": "frozen", "models": ["fixture-only"]}, tmp_path / "registry.sqlite", tmp_path / "private.json"
    with pytest.raises(ValueError, match="frozen"):
        evaluate(submission, gt, "private", config, out, registry, allowed={1, 2, 3})
    freeze(config, registry)
    artifact = evaluate(submission, gt, "private", config, out, registry, allowed={1, 2, 3})
    assert artifact["mean_jaccard"] == 1
    with pytest.raises(ValueError, match="unused"):
        evaluate(submission, gt, "private", config, out, registry, allowed={1, 2, 3})
    assert evaluate(submission, gt, "private", config, out, registry, allowed={1, 2, 3}, replay=True) == artifact
    with pytest.raises(ValueError, match="after Private"):
        freeze({"name": "post-holdout-tuning"}, registry)
    submission.write_text("row_id,result\n1,1\n2,2\n")
    with pytest.raises(ValueError, match="identical"):
        evaluate(submission, gt, "private", config, out, registry, allowed={1, 2, 3}, replay=True)
    statuses = [json.loads(line)["status"] for line in (tmp_path / "attempts.jsonl").read_text().splitlines()]
    assert "failed" in statuses and "replayed" in statuses


def test_missing_rows_and_duplicate_rows_fail(tmp_path):
    gt, submission = files(tmp_path)
    submission.write_text("row_id,result\n1,1\n")
    with pytest.raises(ValueError, match="coverage"):
        evaluate(submission, gt, "public", {}, tmp_path / "out.json", tmp_path / "reg.sqlite", allowed={1, 2, 3})
    submission.write_text("row_id,result\n1,1\n1,2\n")
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(submission, gt, "public", {}, tmp_path / "out.json", tmp_path / "reg.sqlite", allowed={1, 2, 3})


def test_exact_intersection_union_and_empty_counts(tmp_path):
    gt, submission = tmp_path / "gt.csv", tmp_path / "submission.csv"
    gt.write_text('row_id,result,Usage\n1,"2,3,4",Public\n2,,Public\n3,4,Public\n4,PRIVATE_UNPARSED,Private\n')
    submission.write_text('row_id,result\n1,"1,2,3,3"\n2,\n3,1\n4,\n')
    out = tmp_path / "counts.json"
    artifact = evaluate(submission, gt, "public", {"name": "count_fixture"}, out,
                        tmp_path / "registry.sqlite", allowed={1, 2, 3, 4})
    assert [(row["intersection_count"], row["union_count"], row["jaccard"])
            for row in artifact["rows"]] == [(2, 4, 0.5), (0, 0, 1.0), (0, 2, 0.0)]
    assert all(type(row[field]) is int for row in artifact["rows"]
               for field in ("intersection_count", "union_count"))
    with out.with_suffix(".csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    assert [(row["intersection_count"], row["union_count"]) for row in records] == [
        ("2", "4"), ("0", "0"), ("0", "2")]


def test_question_manifest_check_precedes_private_access(tmp_path):
    gt, submission = files(tmp_path)
    gt.write_text('row_id,result,Usage\n1,"1,2",Public\n2,PRIVATE_UNPARSED,Private\n')
    with pytest.raises(ValueError, match="known question manifest"):
        evaluate(submission, gt, "private", {"name": "missing_questions"}, tmp_path / "out.json",
                 tmp_path / "registry.sqlite", allowed={1, 2, 3}, expected_row_ids=set(range(1, 101)))
