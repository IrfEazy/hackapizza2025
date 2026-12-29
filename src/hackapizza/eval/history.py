"""Preserve and list superseded Public development rounds.

History is evidence only. Nothing here is consulted by freeze, winner selection
or Private scoring, and no function reads labels: rows come from committed score
artifacts and their exact-count sidecars.
"""
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

HISTORY_DIR = "history"
ROUND_PATTERN = re.compile(r"public-round-([1-9][0-9]*)")
SCORE_FILES = ("public.json", "public.replay.json", "public.csv", "public.md")
PUBLIC_FILES = SCORE_FILES + ("public-errors.json",)
MANIFEST = "round.json"
SUMMARY_FILES = ("summary.json", "summary.csv", "summary.md")
ROUND_FIELDS = ("round", "current", "configuration", "mean_jaccard", "questions", "zero_score_count",
                "package_hash", "configuration_id", "artifact_sha256")


def _sha256(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def _read(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))


def round_directories(output):
    """Archived rounds as (number, directory), ascending; unrelated entries are ignored."""
    root = Path(output) / HISTORY_DIR
    if not root.is_dir():
        return []
    found = []
    for entry in root.iterdir():
        match = ROUND_PATTERN.fullmatch(entry.name)
        if match and entry.is_dir():
            found.append((int(match.group(1)), entry))
    return sorted(found)


def _ordered(directories, names):
    known = [name for name in names if name in directories]
    return known + sorted(set(directories) - set(known))


def _configuration_dirs(directory):
    return {entry.name: entry for entry in directory.iterdir()
            if entry.is_dir() and (entry / "public.json").is_file()}


def _score_pair_complete(directory):
    """True when public.replay.json exists and binds the exact bytes of public.json."""
    score, sidecar = Path(directory) / "public.json", Path(directory) / "public.replay.json"
    if not (score.is_file() and sidecar.is_file()):
        return False
    try:
        return _read(sidecar).get("score_artifact_sha256") == _sha256(score)
    except (ValueError, AttributeError, OSError):
        return False


def _manifest_incomplete(directory):
    """Configuration names an archived round flags as half-written score pairs."""
    try:
        listed = _read(Path(directory) / MANIFEST).get("incomplete", [])
    except (OSError, ValueError, AttributeError):
        return set()
    return {name for name in listed if isinstance(name, str)} if isinstance(listed, list) else set()


def incomplete_history(output):
    """Archived entries flagged incomplete, as sorted ``public-round-N/configuration`` labels."""
    return sorted(f"{directory.name}/{name}" for _, directory in round_directories(output)
                  for name in _manifest_incomplete(directory) if (directory / name).is_dir())


def _row(round_number, current, configuration, score_path):
    artifact = _read(score_path)
    return {"round": round_number, "current": current, "configuration": configuration,
            "mean_jaccard": artifact["mean_jaccard"], "questions": artifact["question_count"],
            "zero_score_count": artifact["zero_score_count"],
            "package_hash": (artifact.get("configuration") or {}).get("package_hash"),
            "configuration_id": artifact.get("configuration_id"), "artifact_sha256": _sha256(score_path)}


def history_rows(output, names=()):
    """Public rows of archived rounds, read from preserved score artifacts."""
    rows = []
    for number, directory in round_directories(output):
        incomplete = _manifest_incomplete(directory)
        configurations = {name: entry for name, entry in _configuration_dirs(directory).items()
                          if name not in incomplete}  # unverifiable pairs are never listed as results
        for name in _ordered(configurations, names):
            rows.append(_row(number, False, name, configurations[name] / "public.json"))
    return rows


def current_round_number(output):
    rounds = round_directories(output)
    return rounds[-1][0] + 1 if rounds else 1


def current_rows(output, names):
    number = current_round_number(output)
    return [_row(number, True, name, Path(output) / name / "public.json")
            for name in names if (Path(output) / name / "public.json").is_file()]


def development_rounds(output, names):
    """Every Public development round: archived rounds first, then the current one."""
    return history_rows(output, names) + current_rows(output, names)


def rounds_markdown(rows, incomplete=()):
    if not rows and not incomplete:
        return ""
    current = [row for row in rows if row["current"]]
    text = ("\n## Public development rounds\n\n"
            "History is evidence only; winner selection and Private use the current round. "
            "Current rows are the artifacts presently in place, each labelled by its own package and configuration "
            "hash: after a `--configuration` subset run or an interrupted run they can come from different runs "
            "even though they share the current round number.\n\n")
    if len({row["package_hash"] for row in current}) > 1:
        text += "Warning: current rows carry differing package hashes; compare the hash columns.\n\n"
    if incomplete:
        text += ("Incomplete archived score pairs (reported, never listed as results or used for selection): "
                 + ", ".join(f"`{label}`" for label in incomplete) + ".\n\n")
    text += (
             "| Round | Configuration | Public mean Jaccard | Zero scores | Package hash | Configuration hash |\n"
             "| ---: | --- | ---: | ---: | --- | --- |\n")
    for row in rows:
        label = f"{row['round']} (current)" if row["current"] else str(row["round"])
        text += (f"| {label} | {row['configuration']} | {row['mean_jaccard']:.6f} | {row['zero_score_count']} "
                 f"| `{row['package_hash']}` | `{row['configuration_id']}` |\n")
    return text


def _unchanged(directory, source_dir):
    """True when a preserved copy holds exactly the same score files (public-errors.json is derived and ignored)."""
    files = [name for name in SCORE_FILES if (source_dir / name).is_file()]
    return bool(files) and all((directory / name).is_file() and _sha256(directory / name) == _sha256(source_dir / name)
                               for name in files) and not any(
        (directory / name).is_file() for name in SCORE_FILES if name not in files)


def _latest_copy(output, name):
    for _, directory in reversed(round_directories(output)):
        if (directory / name / "public.json").is_file():
            return directory / name
    return None


def _write_manifest(file, manifest):
    temporary = file.with_name(file.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(file)


def archive_public_round(output, names, *, keep_in_place=("original",), round_number=None):
    """Preserve existing Public artifacts of ``names`` as a history round.

    Proof files are copied into a staging directory, verified byte for byte, and
    published with one rename before any original is removed. Superseded
    configurations are moved so the current round is exactly what the new run
    writes; the immutable baseline stays in place and is not archived again while
    its bytes equal its latest preserved copy. A configuration whose score pair is
    half written (missing or stale ``public.replay.json``) is preserved too but
    flagged ``incomplete`` in ``round.json``. ``round_number`` lets one run add
    several configurations to the same round, one call each; it defaults to the
    next free number. Returns the round directory, or None when nothing needed
    preservation.
    """
    output = Path(output)
    pending, reused, redundant = [], [], []
    for name in names:
        source_dir = output / name
        if not (source_dir / "public.json").is_file():
            continue
        latest = _latest_copy(output, name)
        if latest is not None and _unchanged(latest, source_dir):
            (reused if name in keep_in_place else redundant).append(name)
        else:
            pending.append(name)
    for name in redundant:  # interrupted earlier move: the copy already exists
        for file in PUBLIC_FILES:
            (output / name / file).unlink(missing_ok=True)
    if not pending:
        return None
    number = round_number if round_number is not None else current_round_number(output)
    final = output / HISTORY_DIR / f"public-round-{number}"
    staging = output / HISTORY_DIR / f".public-round-{number}.partial"
    merging = round_number is not None and final.is_dir()
    if final.exists() and not merging:
        raise FileExistsError(f"History round already exists: {final}")
    if staging.exists():
        shutil.rmtree(staging)
    incomplete = [name for name in pending if not _score_pair_complete(output / name)]
    for name in pending:
        if (final / name).exists():
            raise FileExistsError(f"History entry already exists: {final / name}")
        (staging / name).mkdir(parents=True)
        for file in PUBLIC_FILES:
            if (output / name / file).is_file():
                shutil.copy2(output / name / file, staging / name / file)
                if _sha256(staging / name / file) != _sha256(output / name / file):
                    raise OSError(f"History copy differs: {name}/{file}")
    manifest = {"format_version": 1, "round": number, "configurations": pending, "incomplete": incomplete,
                "unchanged_not_archived": reused,
                "note": "Superseded Public development round; evidence only, never an input to freeze or Private"}
    if merging:
        previous = _read(final / MANIFEST)
        for key in ("configurations", "incomplete", "unchanged_not_archived"):
            manifest[key] = list(dict.fromkeys(previous.get(key, []) + manifest[key]))
        _write_manifest(final / MANIFEST, manifest)  # first: a listed entry without a directory is harmless
        for name in pending:
            (staging / name).rename(final / name)
        shutil.rmtree(staging)
    else:
        for file in SUMMARY_FILES:
            if (output / file).is_file():
                shutil.copy2(output / file, staging / file)
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(final)
    for name in pending:
        if name not in keep_in_place:
            for file in PUBLIC_FILES:
                (output / name / file).unlink(missing_ok=True)
    return final


def verify_history(output, expected_ids, verify_score, config_hash, label_identity=None, incomplete=None):
    """Integrity-check archived rounds without labels; returns the number verified.

    Entries flagged ``incomplete`` in their round manifest (half-written score
    pairs) are reported through the optional ``incomplete`` list and not
    verified, but the flag must be truthful: a flagged entry with a valid
    sidecar, or an unflagged one without, fails.

    ``verify_score`` and ``config_hash`` are injected by the replay module to keep
    this module free of circular imports. History may predate current code, so
    only artifact self-consistency and the Public split are enforced.
    """
    verified = 0
    for _, directory in round_directories(output):
        flagged = _manifest_incomplete(directory)
        for name, entry in _configuration_dirs(directory).items():
            if name in flagged:
                if _score_pair_complete(entry):
                    raise ValueError("History incomplete flag disagrees with preserved score pair")
                if incomplete is not None:
                    incomplete.append(f"{directory.name}/{name}")
                continue
            score = entry / "public.json"
            if not (entry / "public.replay.json").is_file():
                raise ValueError("History score pair is incomplete but not flagged")
            artifact, statistics = _read(score), _read(entry / "public.replay.json")
            if (artifact.get("split") != "public" or artifact.get("configuration_id") != config_hash(artifact["configuration"])
                    or statistics["score_artifact_sha256"] != _sha256(score)
                    or statistics["prediction_sha256"] != artifact["prediction_sha256"]):
                raise ValueError("History score identity differs")
            identity = artifact.get("ground_truth_sha256")
            if label_identity is not None and identity != label_identity:
                raise ValueError("History score disagrees on external label identity")
            verify_score(artifact, statistics, expected_ids=expected_ids)
            with score.with_suffix(".csv").open(newline="") as stream:
                csv_rows = list(csv.DictReader(stream))
            if csv_rows != [{key: ";".join(value) if key == "question_types" else str(value)
                             for key, value in row.items()} for row in artifact["rows"]]:
                raise ValueError("History CSV exact score statistics differ")
            verified += 1
    return verified
