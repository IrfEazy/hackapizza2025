#!/usr/bin/env python3
"""Validate Phase 0 evidence offline; never execute notebooks or load indices.

The evidence manifest is an audit snapshot, not an independent security scan.
No network, provider SDK, PDF dependency, or answer-key access is needed.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts/audit'
LABELS = ('ingredient', 'technique', 'negation', 'planet_distance', 'licence_legal', 'multi_hop')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def original_notebook_bytes(name):
    """Remove only the archive header, restoring the exact cleaned audit bytes."""
    path = ROOT / 'notebooks/hackathon' / name
    raw = path.read_bytes()
    marker = b'"cells": ['
    start = raw.index(marker) + len(marker)
    text = raw[start:].decode('utf-8')
    cell, end = json.JSONDecoder().raw_decode(text)
    if cell.get('cell_type') != 'markdown' or cell.get('metadata') != {'hackapizza_archive_header': True}:
        raise ValueError('Invalid notebook archive header')
    if text[end:end + 1] != ',':
        raise ValueError('Invalid notebook archive delimiter')
    return raw[:start] + text[end + 1:].encode('utf-8')


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.reader(stream))


def measure():
    questions = read_csv(ROOT / 'data/domande.csv')
    if questions[0] != ['domanda'] or any(len(row) != 1 for row in questions[1:]):
        raise ValueError('Unexpected questions schema')
    with (ART / 'question-labels.csv').open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['row_id', 'prompt_sha256', *LABELS, 'note']:
            raise ValueError('Unexpected annotation columns')
        annotations = list(reader)
    if len(annotations) != len(questions) - 1:
        raise ValueError('Annotation coverage mismatch')
    counts = Counter({label: 0 for label in LABELS})
    combinations = Counter()
    for row_id, (annotation, question) in enumerate(zip(annotations, questions[1:]), 1):
        if annotation['row_id'] != str(row_id):
            raise ValueError(f'Missing/duplicate/out-of-order row {row_id}')
        if annotation['prompt_sha256'] != hashlib.sha256(question[0].encode()).hexdigest():
            raise ValueError(f'Changed prompt {row_id}')
        if not annotation['note'].strip():
            raise ValueError(f'Missing manual rationale {row_id}')
        active = []
        for label in LABELS:
            if annotation[label] not in ('0', '1'):
                raise ValueError(f'Nonbinary label {row_id}/{label}')
            counts[label] += int(annotation[label])
            if annotation[label] == '1':
                active.append(label)
        if not active:
            raise ValueError(f'Unclassified prompt {row_id}')
        combinations['+'.join(active)] += 1
    menus = read_csv(ROOT / 'output/menus.csv')
    if any(len(row) != 2 for row in menus):
        raise ValueError('Unexpected headerless menu schema')
    names = [row[0] for row in menus]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate saved menu filename')
    pdf_names = {p.name for p in (ROOT / 'data/Menu').glob('*.pdf')}
    mapping = json.loads((ROOT / 'data/Misc/dish_mapping.json').read_text())
    if any(type(value) is not int for value in mapping.values()):
        raise ValueError('Noninteger dish ID')
    if len(set(mapping.values())) != len(mapping):
        raise ValueError('Duplicate dish ID')
    distances = read_csv(ROOT / 'data/Misc/Distanze.csv')
    planets = distances[0][1:]
    if len(set(planets)) != len(planets) or [r[0] for r in distances[1:]] != planets:
        raise ValueError('Distance axes mismatch')
    matrix = [[int(v) for v in row[1:]] for row in distances[1:]]
    if any(len(row) != len(planets) for row in matrix):
        raise ValueError('Distance shape mismatch')
    symmetric = all(matrix[i][j] == matrix[j][i] for i in range(len(planets)) for j in range(len(planets)))
    notebooks = {}
    for p in sorted((ROOT / 'notebooks/hackathon').glob('*.ipynb')):
        n = json.loads(original_notebook_bytes(p.name))
        notebooks[p.name] = {'cells': len(n['cells']), 'code_cells': sum(c['cell_type'] == 'code' for c in n['cells'])}
    submission = read_csv(ROOT / 'submission.csv')
    if submission[0] != ['row_id', 'result'] or [r[0] for r in submission[1:]] != [str(i) for i in range(1, 101)]:
        raise ValueError('Original submission row coverage/schema changed')
    return {
        'question_rows': len(questions) - 1, 'annotated_rows': len(annotations),
        'label_counts': dict(counts), 'ingredient_or_technique': sum(a['ingredient'] == '1' or a['technique'] == '1' for a in annotations), 'label_combinations': dict(sorted(combinations.items())),
        'menu_pdfs': len(pdf_names), 'saved_menu_rows': len(menus),
        'missing_saved_menu_names': sorted(pdf_names - set(names)),
        'unexpected_saved_menu_names': sorted(set(names) - pdf_names),
        'saved_menu_text_chars': sum(len(row[1]) for row in menus),
        'dish_mapping_entries': len(mapping), 'dish_id_min': min(mapping.values()),
        'dish_id_max': max(mapping.values()), 'distance_planets': len(planets),
        'distance_symmetric': symmetric, 'distance_zero_diagonal': all(matrix[i][i] == 0 for i in range(len(planets))),
        'distance_nonnegative': all(v >= 0 for row in matrix for v in row),
        'notebooks': notebooks, 'submission_rows': len(submission) - 1,
        'submission_sha256': digest(ROOT / 'submission.csv'), 'ground_truth_answer_reads': 0,
    }


def check_inventory(inventory, policy):
    """Check frozen bytes, permitting only declared absent regenerable artifacts."""
    optional = policy['allowed_absent_regenerable_files']
    if not isinstance(optional, list) or any(not isinstance(p, str) for p in optional):
        raise ValueError('Invalid audit policy')
    if len(optional) != len(set(optional)):
        raise ValueError('Duplicate audit policy path')
    optional = set(optional)
    absent = set()
    expected_paths = set()
    for item in inventory['files']:
        rel = Path(item['path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe manifest path')
        # Manifest cannot broaden reads to arbitrary paths or ground truth files.
        allowed = (len(rel.parts) == 1 and rel.name.endswith('.ipynb')) or rel.as_posix() == 'submission.csv' or rel.as_posix() == 'output/menus.csv' or rel.parts[0] in ('data', 'faiss_index_100', 'local_model_index', 'semantic_index')
        if not allowed or any(word in str(rel).lower() for word in ('ground_truth', 'groundtruth', 'solution')):
            raise ValueError('Out-of-scope manifest path')
        if str(rel) in expected_paths:
            raise ValueError('Duplicate manifest entry')
        expected_paths.add(str(rel))
        p = ROOT / rel
        if len(rel.parts) == 1 and rel.suffix == '.ipynb':
            raw = original_notebook_bytes(rel.name)
            if len(raw) != item['bytes'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
                raise ValueError(f'Archived original changed: {rel}')
            continue
        if str(rel) in optional and not p.exists() and not p.is_symlink():
            absent.add(str(rel))
            continue
        if p.is_symlink() or not p.is_file():
            raise ValueError(f'Missing/unsafe source: {rel}')
        if p.stat().st_size != item['bytes'] or digest(p) != item['sha256']:
            raise ValueError(f'Source changed: {rel}')
    actual_paths = {str(p.relative_to(ROOT)) for folder in ('data', 'faiss_index_100', 'local_model_index', 'semantic_index') for p in (ROOT / folder).rglob('*') if p.is_file()}
    actual_paths |= {p.name for p in (ROOT / 'notebooks/hackathon').glob('*.ipynb')} | {'submission.csv', 'output/menus.csv'}
    if not optional <= expected_paths:
        raise ValueError('Audit policy names files outside frozen inventory')
    if expected_paths - absent != actual_paths:
        raise ValueError('Source inventory coverage changed')
    return expected_paths, absent


def check():
    inventory = json.loads((ART / 'inventory.json').read_text())
    policy = json.loads((ROOT / 'config/audit-policy.json').read_text())
    expected_paths, absent = check_inventory(inventory, policy)
    actual = measure()
    expected = json.loads((ART / 'counts.json').read_text())
    if actual != expected:
        raise ValueError('Measured counts differ from frozen artifact')
    baseline = json.loads((ART / 'baseline.json').read_text())
    if baseline['submission_sha256'] != actual['submission_sha256']:
        raise ValueError('Original submission differs from baseline')
    annotation_hash = digest(ART / 'question-labels.csv')
    if baseline['annotations_sha256'] != annotation_hash:
        raise ValueError('Annotations differ from reviewed snapshot')
    pdfs = {p for p in expected_paths if p.endswith('.pdf')}
    coverage = inventory['pdf_extraction']
    if {item['path'] for item in coverage} != pdfs or len(coverage) != len(pdfs):
        raise ValueError('PDF extraction coverage mismatch')
    if any(item['status'] not in ('parsed', 'failed') for item in coverage):
        raise ValueError('Invalid extraction status')
    print(json.dumps({'status': 'pass', 'source_files': len(expected_paths), 'absent_regenerable_files': sorted(absent), 'question_rows': actual['question_rows'], 'label_counts': actual['label_counts'], 'ground_truth_answer_reads': 0}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', required=True)
    parser.parse_args()
    try:
        check()
    except (ValueError, OSError, KeyError, TypeError, IndexError, json.JSONDecodeError) as error:
        parser.exit(1, f'Audit check failed: {error}\n')
