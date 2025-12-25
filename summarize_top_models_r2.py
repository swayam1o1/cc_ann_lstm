"""Summarize the top ANN and LSTM experiments by R²."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

ROOT = Path(__file__).resolve().parent
ANN_DIR = ROOT / "ann"
LSTM_DIR = ROOT / "lstm"
OUTPUT_FILE = ROOT / "top10_models_r2.json"


def load_experiments(directory: Path) -> Iterable[Dict[str, object]]:
    for exp_dir in sorted(directory.iterdir()):
        if not exp_dir.is_dir():
            continue
        cfg_path = exp_dir / "config_and_metrics.json"
        if not cfg_path.exists():
            continue
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        metrics = data.get("metrics")
        if not metrics:
            continue
        config = data.get("config", {})
        yield {
            "exp_id": exp_dir.name,
            "config": config,
            "metrics": metrics,
        }


def describe_entry(entry: Dict[str, object]) -> str:
    cfg = entry["config"]
    activation = cfg.get("activation") or cfg.get("head_activation") or "n/a"
    return (
        f"{entry['exp_id']} | tr={cfg.get('train_ratio')} | ep={cfg.get('epochs')} | bs={cfg.get('batch_size')} | "
        f"lr={cfg.get('learning_rate')} | act={activation} | opt={cfg.get('optimizer')} | r2={entry['metrics']['r2']:.4f}"
    )


def top_n(entries: Iterable[Dict[str, object]], n: int = 10) -> List[Dict[str, object]]:
    return sorted(
        entries,
        key=lambda x: (
            -(x["metrics"].get("r2", float("-inf"))),
            x["metrics"].get("mae", float("inf")),
        ),
    )[:n]


def summarize() -> None:
    categories = {
        "ann": load_experiments(ANN_DIR),
        "lstm": load_experiments(LSTM_DIR),
    }

    results: Dict[str, List[Dict[str, object]]] = {}

    for name, iterator in categories.items():
        best = top_n(iterator)
        results[name] = best
        print(f"Top {len(best)} for {name.upper()} (sorted by R² desc):")
        for entry in best:
            print(describe_entry(entry))
        print()

    OUTPUT_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Persisted summary to {OUTPUT_FILE}")


if __name__ == "__main__":
    summarize()
