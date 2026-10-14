"""Per-rule validation of provider rule records; documents never fail as a whole."""
import re
from hackapizza.extract.schema import Rule, RuleCoverage, StrictModel
from hackapizza.extract.sections import ROMAN, fold, fold_term, term_pattern
from pydantic import Field, ValidationError


class ValidatedRules(StrictModel):
    rules: list[Rule] = Field(default_factory=list)
    coverage: list[RuleCoverage] = Field(default_factory=list)


def _source_span(quote: str, text: str, folded) -> tuple[int, int] | None:
    """Exact source span of a quote, tolerant only of fold() normalization."""
    start = text.find(quote)
    if start >= 0:
        return start, start + len(quote)
    needle = fold_term(quote)
    position = folded.text.find(needle) if needle else -1
    return folded.original(position, position + len(needle)) if position >= 0 else None


def _mentions(value: str, quote: str) -> bool:
    term = fold_term(value)
    return bool(term) and bool(term_pattern(term).search(fold_term(quote)))


def _number_in(number, quote: str) -> bool:
    tokens = [token.replace(",", ".") for token in re.findall(r"(?<!\w)\d+(?:[.,]\d+)?(?!\d)", quote)]
    return any(float(token) == number for token in tokens)


def _grade_in(grade: int, quote: str) -> bool:
    roman = {value: key for key, value in ROMAN.items()}.get(grade)
    folded = fold_term(quote)
    return _number_in(grade, quote) or bool(roman and term_pattern(roman).search(folded))


def salvage_rules(raw, text: str) -> tuple[ValidatedRules, list[dict]]:
    """Keep each rule whose quote is a source span naming its subject and value.

    ``value`` must be quoted unless it is the normalized per-dish scope
    ``dish`` of an ingredient limit. Unquoted grade, amount or unit become unknown
    and are counted; they are never repaired from context.
    """
    rejected = []

    def reject(location, reason):
        rejected.append({"location": location, "reason": reason})

    result = ValidatedRules()
    if not isinstance(raw, dict):
        reject([], "model_type")
        return result, rejected
    if any(key not in ("rules", "coverage") for key in raw):
        reject(["<field>"], "extra_forbidden")
        return result, rejected
    folded = fold(text)
    for field, model in (("rules", Rule), ("coverage", RuleCoverage)):
        values = raw.get(field, [])
        if not isinstance(values, list):
            reject([field], "list_type")
            continue
        for i, value in enumerate(values):
            location = [field, i]
            try:
                record = model.model_validate(value, strict=True)
            except ValidationError as error:
                fields = set(model.model_fields)
                for item in error.errors(include_url=False, include_input=False, include_context=False):
                    reject(location + [part if type(part) is int or part in fields else "<field>"
                                       for part in item["loc"]], item["type"])
                continue
            span = _source_span(record.quote, text, folded)
            if span is None:
                reject(location, "unsupported_rule_evidence")
                continue
            record.quote = text[span[0]:span[1]]
            if not _mentions(record.subject, record.quote):
                reject(location, "unsupported_rule_subject")
                continue
            if model is Rule:
                if not (record.kind == "ingredient_limit" and record.value == "dish") and not _mentions(
                        record.value, record.quote):
                    reject(location, "unsupported_rule_value")
                    continue
                if record.grade is not None and not _grade_in(record.grade, record.quote):
                    reject(location + ["grade"], "unsupported_rule_grade")
                    record.grade = None
                if record.amount is not None and not _number_in(record.amount, record.quote):
                    reject(location + ["amount"], "unsupported_rule_amount")
                    record.amount = None
                if record.unit is not None and not (_mentions(record.unit, record.quote) or re.search(
                        r"\d\s*" + re.escape(fold_term(record.unit)) + r"(?!\w)", fold_term(record.quote))):
                    reject(location + ["unit"], "unsupported_rule_unit")
                    record.unit = None
            getattr(result, field).append(record)
    return result, rejected
