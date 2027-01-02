import pytest

from hackapizza.ingest.layout import read_layout
from hackapizza.ingest.sources import parse_document

LONG = "the quiet harbour keeps a slow kitchen where every evening the tide decides what is served"


def make_pdf(path, pages):
    """Minimal PDF: each page is a list of lines, each line a list of (x, y, size, bold, text)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None,
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
    kids = []
    for page in pages:
        stream = "".join(f"BT /F{2 if bold else 1} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n"
                         for line in page for x, y, size, bold, text in line)
        kids.append(f"{len(objects) + 1} 0 R")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {len(objects) + 2} 0 R "
                       "/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}endstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    data, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    path.write_bytes(data + f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{xref}trailer\n"
                     f"<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(data)}\n%%EOF".encode())
    return path


def layout(tmp_path, *pages):
    path = make_pdf(tmp_path / "doc.pdf", pages)
    parsed = parse_document(path)["pages"]
    blocks = read_layout(path, parsed)
    text = "\n".join(page["text"] for page in parsed)
    covered = [i for block in blocks for i in range(*block["span"])]
    assert len(covered) == len(set(covered))
    assert {i for i, c in enumerate(text) if not c.isspace()} <= set(covered)
    assert all(text[slice(*block["span"])] == block["text"] for block in blocks)
    return blocks


def flat(block):
    return " ".join(block["text"].split())


def line(y, text, x=50, size=10, bold=False):
    return [(x, y, size, bold, text)]


def test_heading_levels_inline_bold_and_wrapped_paragraph(tmp_path):
    blocks = layout(tmp_path, [
        line(800, "Harbour House", size=20, bold=True),
        line(760, "Evening", size=15, bold=True),
        line(730, "Smoked eel", size=10, bold=True),
        line(700, LONG), line(686, LONG),
        [(50, 672, 10, False, "served with "), (106, 672, 10, True, "black salt"), (156, 672, 10, False, " on the side.")],
        line(648, "A second paragraph stands alone."),
    ])
    assert [(b["kind"], b["level"]) for b in blocks] == [
        ("heading", 1), ("heading", 2), ("heading", 3), ("text", None), ("text", None)]
    assert flat(blocks[3]).endswith("black salt on the side.")
    assert flat(blocks[3]).count("harbour") == 2


def test_list_gives_one_item_per_line(tmp_path):
    blocks = layout(tmp_path, [
        line(800, "Pantry", size=12, bold=True),
        line(780, "Sea fennel", x=90), line(766, "Rye crumb", x=90), line(752, "Brown butter", x=90),
        line(720, LONG), line(706, LONG),
        line(682, "first unindented"), line(668, "second unindented"),
    ])
    assert [(b["kind"], flat(b)) for b in blocks if b["kind"] == "item"] == [
        ("item", "Sea fennel"), ("item", "Rye crumb"), ("item", "Brown butter"),
        ("item", "first unindented"), ("item", "second unindented")]


def test_table_rows_have_cells(tmp_path):
    def row(y, left, right, bold=False):
        return [(60, y, 10, bold, left), (300, y, 10, bold, " " + right)]

    long_name = "Overall rating of the instruments kept in this kitchen"
    blocks = layout(tmp_path, [line(800, LONG), row(770, "Craft", "Grade", True), row(754, "Fire", "III"),
                               row(738, long_name, "II"), line(700, LONG)])
    assert [b["cells"] for b in blocks if b["kind"] == "row"] == [
        ["Craft", "Grade"], ["Fire", "III"], [long_name, "II"]]


def test_full_width_line_next_to_a_table_stays_apart(tmp_path):
    def row(y, left, right):
        return [(50, y, 10, False, left), (300, y, 10, False, " " + right)]

    blocks = layout(tmp_path, [line(800, LONG), row(786, "Fire", "III"), row(772, "Frost", "II")])
    assert [(b["kind"], b.get("cells")) for b in blocks] == [
        ("text", None), ("row", ["Fire", "III"]), ("row", ["Frost", "II"])]


def test_page_break_inside_paragraph_and_list(tmp_path):
    blocks = layout(tmp_path,
                    [line(60, LONG), line(46, LONG)],
                    [line(800, "and so it ends."), line(770, "Sea fennel", x=90)],
                    [line(800, "Rye crumb", x=90)])
    assert [(b["kind"], b["page"]) for b in blocks] == [("text", 1), ("item", 2), ("item", 3)]
    assert flat(blocks[0]).endswith("and so it ends.")


def test_bold_line_after_a_finished_sentence_is_a_heading(tmp_path):
    blocks = layout(tmp_path, [line(800, LONG + "."), line(786, "Smoked eel", bold=True), line(772, "A short note.")])
    assert [(b["kind"], flat(b)) for b in blocks][1] == ("heading", "Smoked eel")
    assert len(blocks) == 3


@pytest.mark.parametrize("lines", [
    [line(800, LONG), line(786, "with black salt", bold=True)],
    [line(800, LONG + "."), line(786, LONG, bold=True), line(772, "on the side.")],
])
def test_wholly_bold_wrapped_line_stays_inline(tmp_path, lines):
    assert [b["kind"] for b in layout(tmp_path, lines)] == ["text"]


def test_larger_plain_line_is_a_heading(tmp_path):
    blocks = layout(tmp_path, [line(800, "Evening", size=15), line(770, LONG)])
    assert [(b["kind"], b["level"]) for b in blocks] == [("heading", 1), ("text", None)]


def test_single_indented_line_is_an_item(tmp_path):
    blocks = layout(tmp_path, [line(800, LONG), line(770, "Sea fennel", x=90), line(740, LONG)])
    assert [b["kind"] for b in blocks] == ["text", "item", "text"]


def test_adjacent_headings_of_different_weight_stay_apart(tmp_path):
    blocks = layout(tmp_path, [
        line(800, "The long evening menu of the quiet harbour house by the northern sea", size=14, bold=True),
        line(783, "served until late", size=14),
        line(750, LONG), line(736, LONG),
    ])
    assert [b["kind"] for b in blocks] == ["heading", "heading", "text"]


def test_pages_differing_only_in_whitespace_are_aligned(tmp_path):
    path = make_pdf(tmp_path / "doc.pdf", [[
        line(800, "Harbour House", size=20, bold=True),
        [(60, 770, 10, True, "Craft"), (300, 770, 10, True, " Grade")],
        [(60, 754, 10, False, "Fire"), (300, 754, 10, False, " III")],
    ]])
    pages = [{"text": "Harbour\nHouse\nCraft\nGrade\n Fire\nIII\n"}]
    blocks = read_layout(path, pages)
    assert [b.get("cells") or b["text"] for b in blocks] == ["Harbour\nHouse", ["Craft", "Grade"], ["Fire", "III"]]
    assert all(pages[0]["text"][slice(*b["span"])] == b["text"] for b in blocks)


def test_misaligned_text_is_rejected(tmp_path):
    path = make_pdf(tmp_path / "doc.pdf", [[line(800, "Harbour House")]])
    with pytest.raises(ValueError, match="align"):
        read_layout(path, [{"text": "Another House"}])
    with pytest.raises(ValueError, match="align"):
        read_layout(path, [])
