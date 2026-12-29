"""Offline completed-artifact verification; optional local prediction cross-check."""
import argparse
import json
from pathlib import Path
from hackapizza.eval.replay import replay as verify_artifacts, verify_score as verify_score

ROOT = Path(__file__).resolve().parents[1]


def replay(package_path, *, require_predictions=False):
    return verify_artifacts(package_path, root=ROOT, require_predictions=require_predictions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=ROOT / "config/runs/package.json")
    parser.add_argument("--offline", action="store_true", required=True)
    parser.add_argument("--require-predictions", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(replay(args.package, require_predictions=args.require_predictions), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
