"""Restaurant, planet and chef bound deterministically from a menu's header section.

The header is the menu text before the first canonical dish heading. Each value
carries the exact source span that supports it; unresolved or ambiguous values
stay None and are counted by reason, never guessed:

* restaurant: the header's first complete line (its quoted name, or the text
  after a ``Ristorante:`` label, else the whole title line);
* chef: the first explicit role clause ``Chef [Executive|Executivo][:] <Name>``
  (or ``Maestro Cuciniere <Name>``); the name is the run of capitalised or
  quoted tokens on that line. Another role clause naming a disjoint person makes
  the chef ambiguous;
* planet: only names of the closed planet vocabulary (the distance matrix axes),
  capitalised in the header. Exactly one planet in a locative clause
  (``su``/``sul pianeta``/``nel cuore di`` ...) binds; else exactly one in the
  restaurant's opening sentence. A planet named only elsewhere in the narrative
  is a weak mention and stays unbound (``planet_weak_mention``).

A blog post may fill a still-unknown planet or chef of the one restaurant it
names, under the same rules and only when that is unambiguous.
"""
import re
import unicodedata

QUOTED = re.compile(r"[\"“”«]([^\"“”«»\n]{2,80})[\"“”»]")
ROLE = re.compile(r"(?<!\w)(?:Chef(?:[ \t]+Executiv[eo])?|Maestro[ \t]+Cuciniere)[ \t]*:?[ \t]+")
NAME_TOKEN = re.compile(r"[A-ZÀ-Ý][\w'’-]*|[\"“][^\"”\n]{1,30}[\"”]")
HONORIFICS = frozenset({"maestro"})
LOCATIVE = re.compile(r"(?:(?<!\w)(?:su|sul|sulla|pianeta|(?:cuore|regno)(?: \w+)? di|sabbie di|superficie di)[ \t\n]+)$",
                      re.IGNORECASE)


def _clean(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).replace("’", "'").split())


def _evidence(text: str, start: int, end: int) -> dict:
    return {"span": [start, end], "text": text[start:end]}


def restaurant_title(header: str):
    """(name, start, end) of the header title line, or None.

    The title must be a complete line: a first line cut by the first dish
    heading (an inline menu) has no title.
    """
    match = re.search(r"\S[^\n]*", header)
    if match is None or "\n" not in header[match.end():]:
        return None
    line, offset = match.group().rstrip(), match.start()
    quoted = QUOTED.search(line)
    if quoted:
        start, end = quoted.span(1)
    else:
        label = re.match(r"Ristorante[ \t]*:[ \t]*", line)
        start, end = (label.end() if label else 0), len(line)
    name = line[start:end].strip()
    if not name or len(name.split()) > 10 or not any(char.isupper() for char in name):
        return None
    start += line[start:end].find(name)
    return name, offset + start, offset + start + len(name)


def _chef_clauses(text: str):
    """Every role clause as (name, start, end) of the name tokens."""
    clauses = []
    for role in ROLE.finditer(text):
        position, tokens = role.end(), []
        while True:
            token = NAME_TOKEN.match(text, position)
            if token is None:
                break
            tokens.append(token)
            gap = re.match(r"[ \t]+", text[token.end():])
            if gap is None:
                break
            position = token.end() + gap.end()
        while tokens and tokens[0].group().casefold() in HONORIFICS:
            tokens.pop(0)
        if tokens:
            start, end = tokens[0].start(), tokens[-1].end()
            clauses.append((_clean(text[start:end]), start, end))
    return clauses


def _words(name: str) -> set[str]:
    return {word.casefold() for word in re.findall(r"\w+", name)}


def chef_from_text(text: str):
    """(name, start, end) or (None, reason)."""
    clauses = _chef_clauses(text)
    if not clauses:
        return None, "chef_not_stated"
    name, start, end = clauses[0]
    if any(not (_words(other) & _words(name)) for other, _, _ in clauses[1:]):
        return None, "ambiguous_chef"
    return (name, start, end), None


def _opening(text: str) -> tuple[int, int]:
    """Span of the restaurant's own opening sentence: the first prose sentence after the chef line.

    Without a role clause it follows the title line. A mention here ("Sotto le lune di X, ...")
    situates the restaurant itself, unlike a planet named later in the narrative.
    """
    role = ROLE.search(text)
    anchor = text.find("\n", role.end() if role else 0)
    if anchor < 0:
        return 0, 0
    stop = re.search(r"[.!?]", text[anchor:])
    return anchor, len(text) if stop is None else anchor + stop.end()


def planet_from_text(text: str, planets):
    """(planet, start, end) or (None, reason) from the closed planet vocabulary.

    Evidence tiers, strongest first: a locative clause ("sul pianeta X", "su X", "nel cuore di X");
    else a mention inside the restaurant's own opening sentence. A tier naming exactly one planet
    binds at its earliest span; several make it ambiguous. A planet mentioned only elsewhere in
    the narrative ("spezie rare nei mercati di X") is a weak mention and stays unbound.
    """
    found = {}
    for planet in planets:
        for match in re.finditer(r"(?<!\w)" + re.escape(planet) + r"(?!\w)", text):
            found.setdefault(planet, []).append(match.span())
    if not found:
        return None, "planet_not_stated"
    opening = _opening(text)
    tiers = ({planet: [span for span in spans if LOCATIVE.search(text[max(0, span[0] - 40):span[0]])]
              for planet, spans in found.items()},
             {planet: [span for span in spans if opening[0] <= span[0] < opening[1]]
              for planet, spans in found.items()})
    for tier in tiers:
        bound = {planet: spans for planet, spans in tier.items() if spans}
        if len(bound) > 1:
            return None, "ambiguous_planet"
        if bound:
            (planet, spans), = bound.items()
            start, end = min(spans)
            return (planet, start, end), None
    return None, "ambiguous_planet" if len(found) > 1 else "planet_weak_mention"


def menu_metadata(text: str, header_end: int, planets) -> tuple[dict, dict, list[str]]:
    """Values, evidence (spans into ``text``) and unresolved reasons for one menu."""
    header = text[:header_end]
    values, evidence, unresolved = {"restaurant": None, "planet": None, "chef": None}, {}, []
    title = restaurant_title(header)
    if title is None:
        unresolved.append("restaurant_not_stated")
    else:
        values["restaurant"] = title[0]
        evidence["restaurant"] = _evidence(text, title[1], title[2])
    for field, found in (("chef", chef_from_text(header)), ("planet", planet_from_text(header, planets))):
        bound, reason = found
        if bound is None:
            unresolved.append(reason)
        else:
            values[field] = bound[0]
            evidence[field] = _evidence(text, bound[1], bound[2])
    return values, evidence, unresolved


def blog_metadata(text: str, restaurants, planets):
    """(restaurant, {field: (value, start, end)}) for the one restaurant a blog names, else None."""
    named = {name for name in restaurants
             if re.search(r"(?<!\w)" + re.escape(name.replace("'", "’")) + r"(?!\w)|(?<!\w)" +
                          re.escape(name) + r"(?!\w)", text)}
    if len(named) != 1:
        return None
    restaurant = named.pop()
    found = {}
    chef, _ = chef_from_text(text)
    if chef is None:
        # Blog prose writes the role in lower case ("Lo chef X").
        chef, _ = chef_from_text(re.sub(r"(?<!\w)chef(?!\w)", "Chef", text))
    planet, _ = planet_from_text(text, planets)
    if chef is not None:
        found["chef"] = chef
    if planet is not None:
        found["planet"] = planet
    return restaurant, found
