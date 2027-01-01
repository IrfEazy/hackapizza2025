"""Ordered layout blocks of a PDF, as spans of the ingested page text.

Every threshold is relative to the document's own font size, margin and line width.
"""

from collections import Counter

from pypdf import PdfReader

# Average glyph width in em.
# shortcut: one average glyph width (in em) instead of font metrics; read the font widths
# if a document with narrow or wide type splits or joins lines wrongly.
GLYPH = 0.47


def _lines(path, pages):
    """One record per non-empty text line: offsets in the joined text, geometry and cells.

    ``pages`` may come from another extractor version, so characters are matched by their
    order among the non-space ones; pypdf's own line breaks decide the grouping.
    """
    reader = PdfReader(path)
    if len(reader.pages) != len(pages):
        raise ValueError("PDF layout does not align with the ingested text: page count differs")
    lines, offset, width = [], 0, 0.0
    for number, (page, expected) in enumerate(zip(reader.pages, pages), 1):
        chunks = []

        def visit(text, cm, tm, font, size):
            if text:
                chunks.append((text, tm[4] * cm[0] + tm[5] * cm[2] + cm[4], tm[4] * cm[1] + tm[5] * cm[3] + cm[5],
                               size * abs(tm[3] * cm[3]), "bold" in str((font or {}).get("/BaseFont", "")).lower()))

        page.extract_text(visitor_text=visit)
        if "".join("".join(chunk[0] for chunk in chunks).split()) != "".join(expected["text"].split()):
            raise ValueError(f"PDF layout does not align with the ingested text on page {number}")
        width = max(width, float(page.mediabox.width))
        ink = (i for i, c in enumerate(expected["text"], offset) if not c.isspace())
        line = []
        for text, x, y, size, bold in chunks:
            for part in text.splitlines(keepends=True):
                found = [next(ink) for c in part if not c.isspace()]
                if found:
                    line.append((found[0], found[-1] + 1, part, x, y, size, bold))
                if part.endswith("\n") and line:
                    lines.append(_line(line, number))
                    line = []
        if line:
            lines.append(_line(line, number))
        offset += len(expected["text"]) + 1  # the "\n" that joins pages
    return lines, width


def _line(parts, page):
    cells, starts, end = [], [], None
    for at, _, part, x, y, size, bold in parts:
        starts.append((at, x))
        # A horizontal hole wider than two characters starts a new cell.
        if end is None or x - end > 2 * size:
            cells.append(starts[-1])
        end = x + len(part.rstrip()) * size * GLYPH
    first, last = parts[0], parts[-1]
    return {"start": cells[0][0], "end": last[1], "x": first[3], "y": first[4],
            # Sizes are compared to a tenth of a point, hiding matrix rounding noise.
            "size": round(max(p[5] for p in parts), 1), "bold": all(p[6] for p in parts),
            "page": page, "cells": cells, "starts": starts}


def read_layout(path, pages) -> list[dict]:
    """Blocks in reading order; ``pages`` is the manifest's page list for ``path``."""
    text = "\n".join(page["text"] for page in pages)
    lines, page_width = _lines(path, pages)
    if not lines:
        return []
    sizes = Counter()
    for line in lines:
        line["text"] = text[line["start"]:line["end"]]
        sizes[line["size"]] += len(line["text"])
    body = sizes.most_common(1)[0][0]
    margin = min(line["x"] for line in lines)  # leftmost text of the document
    # Text measure: the longest line, never under 60% of the page inside its margins.
    measure = max(0.6 * (page_width - 2 * margin), *(len(a["text"]) * a["size"] * GLYPH for a in lines))

    def adjacent(a, b):
        # Normal leading is below 1.9 font sizes; more is a paragraph break. A page break tells nothing.
        return a["page"] != b["page"] or 0 < a["y"] - b["y"] <= 1.9 * a["size"]

    def wraps(a, b):
        # The break is forced only if b's first word would not have fitted in 80% of the measure.
        # Same left edge means within one font size.
        return (a["size"] == b["size"] and abs(a["x"] - b["x"]) <= a["size"] and adjacent(a, b)
                and (len(a["text"]) + 1 + len(b["text"].split()[0])) * a["size"] * GLYPH > 0.8 * measure)

    for a, b in zip(lines, lines[1:]):
        # Table rows (columns within one font size): neighbouring lines whose later columns start at the same place.
        if (len(a["cells"]) > 1 and len(a["cells"]) == len(b["cells"]) and adjacent(a, b)
                and all(abs(c[1] - d[1]) <= a["size"] for c, d in zip(a["cells"][1:], b["cells"][1:]))):
            a["row"] = b["row"] = True
    # A long first cell can hide the hole: split it where the neighbouring row's columns start
    # (within one font size).
    for ordered in (lines, lines[::-1]):
        for a, b in zip(ordered, ordered[1:]):
            if a.get("row") and not b.get("row") and adjacent(*sorted((a, b), key=lambda n: n["start"])):
                found = [next((s for s in b["starts"][1:] if abs(s[1] - c[1]) <= a["size"]), None)
                         for c in a["cells"][1:]]
                if all(found):
                    b["cells"], b["row"] = [b["cells"][0], *found], True

    for line in lines:
        # Half a point separates a real size step from rounding.
        line["heading"] = not line.get("row") and (line["size"] > body + 0.5
                                                   or line["bold"] and line["size"] >= body - 0.5)
    for a, b in zip(lines, lines[1:]):
        # A fully bold body-size line that continues, or is continued by, plain prose is inline bold.
        # Bold after a finished sentence continues nothing: it is a heading.
        ended = b["bold"] and a["text"].rstrip("\"')\u00bb\u201d\u2019").endswith((".", "!", "?"))
        if a["size"] == b["size"] <= body + 0.5 and a["bold"] != b["bold"] and not ended and wraps(a, b):
            a["heading"] = b["heading"] = False

    groups = []
    for line in lines:
        last = groups[-1][-1] if groups else None
        if (last and not line.get("row") and not last.get("row") and last["heading"] == line["heading"]
                and (not line["heading"] or last["bold"] == line["bold"]) and wraps(last, line)):
            groups[-1].append(line)
        else:
            groups.append([line])

    def single(group):
        return len(group) == 1 and not group[0]["heading"] and not group[0].get("row")

    styles = sorted({(g[0]["size"], g[0]["bold"]) for g in groups if g[0]["heading"]}, reverse=True)
    blocks = []
    for index, group in enumerate(groups):
        first = group[0]
        block = {"id": index, "kind": "text", "level": None, "text": text[first["start"]:group[-1]["end"]],
                 "span": [first["start"], group[-1]["end"]], "page": first["page"]}
        if first.get("row"):
            starts = [at for at, _ in first["cells"]] + [first["end"]]
            block.update(kind="row", cells=[text[a:b].strip() for a, b in zip(starts, starts[1:])])
        elif first["heading"]:
            block.update(kind="heading", level=styles.index((first["size"], first["bold"])) + 1)
        # Indented by more than one font size, or neighbours aligned within one.
        elif first["x"] - margin > first["size"] or single(group) and any(
                0 <= i < len(groups) and single(groups[i]) and abs(groups[i][0]["x"] - first["x"]) <= first["size"]
                and adjacent(*sorted((first, groups[i][0]), key=lambda n: n["start"]))
                for i in (index - 1, index + 1)):
            block["kind"] = "item"  # indented, or one of a run of short separate lines
        blocks.append(block)
    return blocks
