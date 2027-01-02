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

## Causes of the Public errors with the text rules

Reviewed on 2027-01-01 for the three `medium` runs of planner v12, by comparing each wrong answer with the plan, the stored facts and the answer of direct reading. Fourteen questions are wrong in at least one run.

| Cause | Questions | Evidence |
| --- | --- | --- |
| Missing fact | 38, 52, 70, 72, 84, 92, 100 | The plan is right, but a technique or a chef licence of an expected dish is not stored. In 38, 52, 84 and 92 it is a technique in a menu without explicit lists; in 70, 72 and 100 a licence stated in prose. |
| Plan | 28, 58 | In one run of 28 a negation was applied twice. In 58 an exact grade was used where a higher grade is accepted. |
| Not in the sources | 86, 98 | The base grade of the temporal licence and most ingredient quantities are not stated. |
| Ambiguous question | 26, 44, 78 | "Double application", "exclusively" and the scope of a cutting technique admit more than one reading; direct reading does not match the labels either. |

Missing facts are the largest cause, and direct reading answers five of those seven questions exactly (all but 70 and 92). The causes of 70 and 72 are inferred from the stored licences, not from a labelled source.

### After the menu reader

Three `medium` runs with the [menu reader](architecture.md#menu-reader) answer 38, 52, 72 and 92 exactly in every run, and 84 when its plan is right. Causes below come from comparing the plans and the stored facts with the expected dishes.

| Cause | Questions |
| --- | --- |
| Missing fact | 70: one technological grade is not read |
| Plan, in every run | 58: an exact grade where a higher one is accepted |
| Plan, in some runs | 16: a negation applied twice. 84: two required technique families joined as alternatives. 100: a supported condition declared unsupported |
| Not in the sources | 86, 98, as above |
| Undecided condition | 100, in the two runs with a right plan: most expected dishes stay unknown, because whether the chef holds every required licence is not settled |
| Ambiguous question | 26, 44, 78 |

What remains is about plans and undecided conditions more than about reading menus. Each plan error costs up to 0.02 of the mean, so it explains the whole variation between the runs.
