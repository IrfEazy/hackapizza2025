# Public error analysis

`scripts/report_results.py` writes category counts and five Public example triage
records per configuration. Empty predictions, invalid/unsupported plans,
disjoint sets and partial overlaps are observable symptoms. Source hash/page
references accompany evidence where available. Reference IDs and source quotes
remain local.

Automatic categories do not establish causes. Review three to five examples
against source pages and frozen planner/retrieval evidence, paraphrase the
relevant facts, and record likely extraction, retrieval, constraint scope or
missing-rule causes with uncertainty where evidence is insufficient. Selection
and changes use Public feedback only; Private results never guide revisions.

Generate automatic triage before writing reviewed annotations. Store reviewed
Public examples in a separate `<configuration>/public-reviewed-errors.json`
under the experiment artifact directory, with source hashes/pages, paraphrases,
review status and uncertainty, never label sets or raw source text. Finish all
reviews before `scripts/report_results.py --seal`; sealing validates existing
reports and includes annotation JSON/CSV/Markdown files without regenerating
triage. Once sealed, use artifact replay to verify the unchanged bundle.
