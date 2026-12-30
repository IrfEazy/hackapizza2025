"""Percentages a blog review states, bound to a dish of one restaurant and to its ingredient.

These are the reviewer's statements, never menu facts. A dish is the last quoted text before
the percentage, with no other dish named in between; an ingredient is the name ending right
before the percentage's parenthesis (two names for "entrambi"), else the one after "N% di".
Only the wordings below, which state one exact share, are read; any other gives no fact.
"""
import re

from hackapizza.entities import normalize_name

PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
# Unlike a menu header title, a title in blog prose may wrap across source lines.
TITLE = re.compile(r"[\"“«]([^\"“”«»]*)[\"”»]")
ARTICLE = re.compile(r"^(?:(?:il|lo|la|i|gli|le)\s+|l')")


NUMBER = r"\d+(?:[.,]\d+)?\s*%"
# The whole parenthesis, whitespace collapsed.
SHARE = re.compile(r"(?:entramb[ie] )?(?:(?:che )?(?:occupa|rappresenta|costituisce) |utilizzat[oaie] )?"
                   r"(?:altro |(?:un|il|lo|al|allo) |all')?" + NUMBER +
                   r"(?: (?:del|in|di) (?:massa|volume)(?: di preparazione)?| della preparazione(?: totale)?)?",
                   re.IGNORECASE)
# The words ending right before the number of "N% di <ingredient>".
INCLUDES = re.compile(r"(?<!non )(?<!senza )\b(?:include|contiene|presenta|ha|usa|con) (?:(?:un|il|lo) |l')?$", re.IGNORECASE)
JOINER = r"(?:(?:i|il|lo|la|le|gli)\s+|l['’])?"


def _words(name: str):
    return re.compile(r"(?<!\w)" + r"\s+".join(re.escape(word).replace("'", "['’]")
                                                for word in normalize_name(name).split()) + r"(?!\w)", re.IGNORECASE)


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text).replace("’", "'")


def _dish_key(name: str) -> str:
    return ARTICLE.sub("", normalize_name(name))


def blog_quantities(text: str, dishes: list[dict], names) -> tuple[list[dict], dict]:
    """(facts, counts) for one blog; ``dishes`` are the named restaurant's, ``names`` every ingredient."""
    titles = list(TITLE.finditer(text))
    patterns = [_words(name) for name in names]
    facts, counts = [], {}

    def count(reason):
        counts[reason] = counts.get(reason, 0) + 1

    def longest(matches):
        return max(matches, key=lambda m: m.end() - m.start(), default=None)

    def ending_at(start, end):
        return longest([m for pattern in patterns for m in pattern.finditer(text, start, end)
                        if not text[m.end():end].strip()])

    for percent in PERCENT.finditer(text):
        title = next((t for t in reversed(titles) if t.end() <= percent.start()), None)
        matched = [d for d in dishes if title and _dish_key(d["name"]) == _dish_key(title.group(1))]
        other = title and any(_words(_dish_key(d["name"])).search(text, title.end(), percent.start())
                              for d in dishes if _dish_key(d["name"]) != _dish_key(title.group(1)))
        if len(matched) != 1 or other:
            count("unmatched_dish")
            continue
        mentions, segment, span = [], "", None
        opening = text.rfind("(", title.end(), percent.start())
        if opening >= 0 and ")" not in text[opening:percent.start()]:
            closing = text.find(")", percent.end())
            segment = text[opening + 1:closing] if closing >= 0 else ""
            if not SHARE.fullmatch(_plain(segment).strip()):
                count("unaccepted_wording")
                continue
            mentions = [ending_at(title.end(), opening)]
            joint = mentions[0] and re.compile(r"\s+e\s+" + JOINER + "$").search(text, title.end(), mentions[0].start())
            partner = joint and ending_at(title.end(), joint.start())
            if re.match(r"entramb", segment.strip(), re.IGNORECASE):
                mentions.insert(0, partner)
            elif partner:  # "A e B (1%)" may state a total
                mentions = [None]
            if all(mentions):
                span = (mentions[0].start(), closing + 1)
        else:
            link = re.compile(r"\s*(?:(?:in|del|di)\s+(?:massa|volume)\s+)?di\s+").match(text, percent.end())
            if not link or not INCLUDES.search(_plain(text[title.end():percent.start()])):
                count("unaccepted_wording")
                continue
            mentions = [longest([m for pattern in patterns if (m := pattern.match(text, link.end()))])]
            more = mentions[0] and re.compile(r"\s*,\s*|\s+e\s+" + JOINER).match(text, mentions[0].end())
            if more and any(pattern.match(text, more.end()) for pattern in patterns):
                mentions = [None]  # a total over several ingredients
            if mentions[0]:
                segment, span = link.group(), (percent.start(), mentions[0].end())
        ingredients = {normalize_name(i["name"]): i["name"] for i in matched[0]["ingredients"]}
        bound = [ingredients.get(normalize_name(m.group())) for m in mentions] if span else []
        if not bound or not all(bound):
            count("unmatched_ingredient")
            continue
        basis = " o ".join(word for word in ("massa", "volume") if re.search(word, segment, re.IGNORECASE))
        for name in bound:
            count("bound")
            facts.append({"dish_id": matched[0]["dish_id"], "name": name,
                          "percent": float(percent.group(1).replace(",", ".")), "basis": basis or None,
                          "quote": text[span[0]:span[1]]})
    return facts, counts
