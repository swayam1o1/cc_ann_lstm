"""Export the top-ranked experiments into grouped folders with their configs and predictions."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable

ROOT = Path(__file__).resolve().parent
TOP10_FILE = ROOT / "top10_models.json"
GROUPS = {"ann": ROOT / "ann", "lstm": ROOT / "lstm"}


def load_top10(summary_file: Path) -> Dict[str, Iterable[dict]]:
    if not summary_file.exists():
        raise SystemExit(f"Missing {summary_file}")
    payload = json.loads(summary_file.read_text(encoding="utf-8"))
    return payload


def copy_experiment(group: str, exp_id: str, output_dir: Path) -> None:
    source_base = GROUPS[group]
    source_dir = source_base / exp_id
    if not source_dir.exists():
        raise FileNotFoundError(f"Experiment folder missing: {source_dir}")

    dest_dir = output_dir / group / exp_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    for name in ("config_and_metrics.json", "test_predictions.csv"):
        src = source_dir / name
        if src.exists():
            shutil.copy2(src, dest_dir / name)
        else:
            print(f"warning: {src} missing")


def summarize_entries(entries: Iterable[dict]) -> list[dict]:
    result = []
    for entry in entries:
        data = {
            "exp_id": entry["exp_id"],
            "r2": entry["metrics"]["r2"],
            "mae": entry["metrics"]["mae"],
        }
        result.append(data)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export top ANN/LSTM experiments")
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=ROOT / "top_models",
        help="Target directory for copied experiments",
    )
    parser.add_argument(
        "--summary-file",
        "-s",
        type=Path,
        default=TOP10_FILE,
        help="Summary JSON with top experiments",
    )
    args = parser.parse_args()

    top10 = load_top10(args.summary_file)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for group, entries in top10.items():
        summary[group] = summarize_entries(entries)
        for entry in entries:
            copy_experiment(group, entry["exp_id"], output_dir)

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Exported {sum(len(v) for v in summary.values())} top experiments to {output_dir}")


if __name__ == "__main__":
    main()
