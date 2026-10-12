"""Local source parsing with page-level provenance; opaque indexes are never opened."""

import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from bs4 import BeautifulSoup
from pypdf import PdfReader


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_document(path: Path) -> dict:
    suffix = path.suffix.lower()
    if suffix not in {".pdf", ".html", ".docx"}:
        raise ValueError("Unsupported source type")
    identity = sha256(path)
    if suffix == ".pdf":
        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
    elif suffix == ".html":
        soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        pages = [soup.get_text("\n", strip=True)]
    else:
        with ZipFile(path) as archive:
            xml = archive.read("word/document.xml")
        root = ET.fromstring(xml)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        pages = ["\n".join("".join(t.text or "" for t in p.findall(".//w:t", ns))
                           for p in root.findall(".//w:p", ns))]
    return {"source": str(path), "source_sha256": identity, "parser": suffix[1:],
            "pages": [{"page": i, "text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                       "span": [0, len(text)], "status": "parsed" if text else "empty"}
                      for i, text in enumerate(pages, 1)]}


def load_distances(path: Path) -> dict[tuple[str, str], int]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    names = rows[0][1:]
    if len(names) != len(set(names)) or [r[0] for r in rows[1:]] != names:
        raise ValueError("Distance axes must be unique and identical")
    values = [[int(v) for v in row[1:]] for row in rows[1:]]
    if any(len(row) != len(names) for row in values):
        raise ValueError("Distance matrix is not square")
    for i in range(len(names)):
        for j in range(len(names)):
            if values[i][j] < 0 or values[i][j] != values[j][i] or (i == j and values[i][j] != 0):
                raise ValueError("Invalid direct distance matrix")
    return {(a, b): values[i][j] for i, a in enumerate(names) for j, b in enumerate(names)}


def run_ingest(data_dir: Path, out: Path) -> dict:
    docs, failures = [], []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in {".pdf", ".html", ".docx"} or not path.is_file():
            continue
        try:
            doc = parse_document(path)
            doc["source"] = path.relative_to(data_dir).as_posix()
            docs.append(doc)
        except Exception as error:
            failures.append({"source": path.relative_to(data_dir).as_posix(), "source_sha256": sha256(path),
                             "error_type": type(error).__name__})
    manifest = {"format_version": 1, "documents": docs, "failures": failures,
                "distance_source_sha256": sha256(data_dir / "Misc/Distanze.csv")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
