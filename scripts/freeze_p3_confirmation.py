"""Freeze generation settings using the indicated split and report the expansion gate."""

import argparse
import csv
import json
from pathlib import Path

from probllada.assets import write_json


def select(selection, rows, split):
    cohort = [row for row in rows if row["partition"] == split]
    if not cohort:
        raise ValueError(f"No measured generation rows from {split}")

    def order(row):
        return -float(row["accuracy"]), float(row["median_latency_seconds"]), row["strategy"]

    commitments = sorted([r for r in cohort if r["strategy"].startswith("commitment_lambda_")], key=order)
    known = {"remask_random", "remask_low_uncertainty", "remask_high_uncertainty",
             "remask_confidence_conflict", "remask_confidence_remask"}
    remasks = sorted([r for r in cohort if r["strategy"].startswith("remask_") and r["strategy"] not in known],
                     key=order)
    if split == "exploration":
        if not commitments or not remasks:
            raise ValueError("The exploratory generation pilot did not produce both intervention families")
        return {**selection, "confirmed_generation_weights":
                [float(row["strategy"].split("_")[-1]) for row in commitments[:2]],
                "confirmed_remask_methods": [row["strategy"].removeprefix("remask_") for row in remasks[:2]],
                "generation_tuning_split": "exploration"}
    benchmark = next(row for row in cohort if row["strategy"] == "compute_matched_confidence")
    margin = [r for r in cohort if r["strategy"] == "margin"]
    passed = [r["strategy"] for r in commitments + remasks + margin if r["paired_lo"]
              and float(r["paired_lo"]) > 0 and float(r["accuracy"]) > float(benchmark["accuracy"])]
    return {**selection, "confirmation_split": split, "expandable_strategies": passed,
            "confirm_generation_extension": bool(passed)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("selection", type=Path)
    cli.add_argument("generation_summary", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--split", choices=("exploration", "confirmation"), default="exploration")
    args = cli.parse_args()
    with args.generation_summary.open(newline="", encoding="utf-8") as stream:
        result = select(json.loads(args.selection.read_text()), list(csv.DictReader(stream)), args.split)
    result["generation_selection_run"] = args.generation_summary.parent.parent.parent.name
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
