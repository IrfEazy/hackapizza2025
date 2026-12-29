# Implementation progress

## First experiment closed — Public results only

All six configurations have 50-row Public measurements; `structured` is the selected cheap winner and `structured_mini` is the separate approved ablation. See the [README comparison](../README.md) and [closing record](../artifacts/experiments/completion-status.json), and the [summary](../artifacts/experiments/summary.md) of all development rounds. Three Public errors per configuration now have targeted source/evidence reviews with uncertainty.

The experiment was closed on 2026-12-29 without a Private evaluation; the reason is in [decisions](decisions.md). Generation had stopped at structured row 87 on a `query_plan` request with unknown exposure and no verified cache. Vector and hybrid have 100 predicted rows, structured 93, fallback and mini 50 each. The frozen registry entries are kept unchanged; no prediction seal, Private score or result bundle exists. Accounted spend is USD 0.689289, including USD 0.016147 of unknown exposure, under the USD 5 ceiling.

## Published

The package, the closed experiment and the cleaned history are on `main`. The exposed credentials are revoked; see [security](security.md). Both GitHub workflows run on every push and pull request.

The score of the original hackathon submission is in [its evaluation artifact](../artifacts/eval/hackathon-public.json).

## Open

- Known defects and planned work are tracked in the [GitHub issues](https://github.com/IrfEazy/hackapizza2025/issues), not here.
- No official score: the labels come from another participant's public repository and their provenance is unverified.
- Redistribution rights for the source data and the external labels are unverified.

Earlier checkpoints of this page are in its Git history.
