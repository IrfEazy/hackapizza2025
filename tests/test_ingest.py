import zipfile

import pytest

from hackapizza.ingest.sources import load_distances, parse_document


def test_html_provenance_and_scripts(tmp_path):
    path = tmp_path / "menu.html"
    path.write_text("<h1>Caffè</h1><p>Sale cosmico</p><script>bad()</script>")
    doc = parse_document(path)
    assert doc["pages"][0]["text"] == "Caffè\nSale cosmico"
    assert len(doc["source_sha256"]) == 64
    assert doc["pages"][0]["span"] == [0, 18]


def test_docx_and_opaque_rejection(tmp_path):
    path = tmp_path / "manual.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>Regola</w:t></w:r></w:p></w:document>')
    assert parse_document(path)["pages"][0]["text"] == "Regola"
    with pytest.raises(ValueError, match="Unsupported"):
        parse_document(tmp_path / "index.pkl")


def test_direct_distance_not_shortest_path(tmp_path):
    path = tmp_path / "distance.csv"
    path.write_text("/,A,B,C\nA,0,3,20\nB,3,0,4\nC,20,4,0\n")
    values = load_distances(path)
    assert values["A", "C"] == 20
    assert values["C", "A"] == 20
    path.write_text("/,A,B\nA,0,3\nB,4,0\n")
    with pytest.raises(ValueError):
        load_distances(path)
