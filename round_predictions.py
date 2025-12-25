"""Round stored predictions for every ANN and LSTM experiment."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "ann": ROOT / "ann",
    "lstm": ROOT / "lstm",
}
SOURCE_FILE = "test_predictions.csv"
TARGET_FILE = "test_predictions_rounded.csv"


def iter_experiments(directory: Path, limit: Optional[int]) -> Iterable[Path]:
    entries = [p for p in sorted(directory.iterdir()) if p.is_dir()]
    if limit is not None:
        entries = entries[:limit]
    return entries


def round_value(value: str) -> str:
    try:
        return str(int(round(float(value))))
    except (ValueError, TypeError):
        return value


def process_predictions(exp_dir: Path, *, force: bool, dry_run: bool) -> bool:
    src = exp_dir / SOURCE_FILE
    dst = exp_dir / TARGET_FILE

    if not src.exists():
        print(f"  skipping {exp_dir.name}: no {SOURCE_FILE}")
        return False
    if dst.exists() and not force:
        print(f"  skipping {exp_dir.name}: {TARGET_FILE} already exists")
        return False

    if dry_run:
        print(f"  would round predictions for {exp_dir.name}")
        return True

    with src.open(newline="", encoding="utf-8") as rf, dst.open("w", newline="", encoding="utf-8") as wf:
        reader = csv.DictReader(rf)
        if reader.fieldnames is None or "y_pred" not in reader.fieldnames:
            print(f"  skipping {exp_dir.name}: missing y_pred column")
            return False

        writer = csv.DictWriter(wf, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            row["y_pred"] = round_value(row["y_pred"])
            writer.writerow(row)

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Round predictions for ANN/LSTM experiments")
    parser.add_argument("--group", "-g", choices=list(GROUPS), nargs="+", default=list(GROUPS))
    parser.add_argument("--limit", "-n", type=int, help="Limit how many experiments to process per group")
    parser.add_argument("--force", action="store_true", help="Recompute the rounded file even if it exists")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be done without touching files")
    args = parser.parse_args()

    summary: dict[str, dict[str, int]] = {}

    for group in args.group:
        directory = GROUPS[group]
        if not directory.exists():
            print(f"Skipping missing group {group}")
            continue

        print(f"Processing group {group} (limit={args.limit})")
        processed = 0
        skipped = 0
        for exp_dir in iter_experiments(directory, args.limit):
            result = process_predictions(exp_dir, force=args.force, dry_run=args.dry_run)
            if result:
                processed += 1
            else:
                skipped += 1
        summary[group] = {"processed": processed, "skipped": skipped}

    print("Summary")
    for group, stats in summary.items():
        print(f"  {group}: processed={stats['processed']} skipped={stats['skipped']}")


if __name__ == "__main__":
    main()
