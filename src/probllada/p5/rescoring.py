"""Stream immutable local P3/P4 exports and write versioned private P5 rescoring."""

import argparse
import hashlib
import json
import math
import random
import re
import statistics
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from probllada.assets import MODEL_DIR, write_json
from probllada.p2fix.data import read_split
from probllada.p2fix.generation import numeric_answer
from probllada.p4.evaluation import paired
from probllada.p4.output import csv_table

from .answer_extraction import VERSION, answer_protocols, score
from .historical import audit_core, interventions

EVALUATORS = ("E0", "E1", "E2", "E3", "E4")
SCORE_FIELDS = ("answer", "correct", "exact_match", "parse_failure", "official_exact_match", "legacy_correct",
                "extractors_disagree", "official_compatible", "explicit_final", "legacy_last_number", "prediction")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def json_line(stream, row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def history(root):
    p4 = root / "results/p4/2026-12-15"
    for name in ("smoke", "core", "pilot", "original/smoke", "original/core", "original/pilot-interrupted"):
        path = p4 / name
        yield "p4_" + name.replace("/", "_"), path / "results/p4", path / "config.json"
    p3 = root / "results/p2fix/by_run"
    for name in ("p3_bf16_dispatch", "p3_pilot", "p3_confirmation"):
        path = p3 / name
        yield name, path, path / "config_snapshot.yaml"


def source_record(path, root, **extra):
    return {"path": path.relative_to(root).as_posix(), "sha256": sha(path), "bytes": path.stat().st_size, **extra}


def reshape(row, config, tokenizer=None):
    if "sample_id" in row:
        return {k: row.get(k) for k in ("sample_id", "partition", "length", "steps", "state_id",
                                        "strategy", "text", "generated_ids", "truncated", "first_eos",
                                        "actual_length", "wall_seconds", "forward_rows", "reference_answer")}
    _, partition, sample = row["state_id"].split("-")
    params = config["parameters"]
    length, steps = params["length"], params["steps"]
    if row["strategy"] == "compute_matched_confidence":
        steps = min(length, steps + math.ceil(steps / 4) * params["k"])
    text = tokenizer.decode(row["generated_ids"][:row["actual_output_tokens"]], skip_special_tokens=True)
    if numeric_answer(text) != row["prediction"]:
        raise ValueError(f"Pinned tokenizer decode does not reproduce the original P3 numerical prediction: {row['state_id']}")
    return {"sample_id": int(sample), "partition": partition, "length": length, "steps": steps,
            "state_id": row["state_id"], "strategy": row["strategy"], "text": text,
            "text_origin": "decoded preserved token IDs with pinned tokenizer and saved EOS index",
            "generated_ids": row["generated_ids"], "truncated": row["actual_output_tokens"] == length,
            "first_eos": row["actual_output_tokens"] if row["actual_output_tokens"] < length else None,
            "actual_length": row["actual_output_tokens"], "wall_seconds": row["wall_seconds"],
            "forward_rows": row["forward_rows"], "reference_answer": row["reference"]}


def rescore_row(raw, original, reference_text):
    results = answer_protocols(raw["text"], truncated=raw["truncated"])
    reference = str(Fraction(raw["reference_answer"]))
    official_ref = answer_protocols(reference_text)["E0"].answer
    outputs = {}
    for key, result in results.items():
        correct = (result.answer is not None and result.answer == official_ref if key == "E0"
                   else None if key == "E5" else score(result, reference))
        outputs[key] = {**asdict(result), "correct": correct}
    return {**raw, "reference_answer": reference,
            "original_scoring": {key: original[key] for key in SCORE_FIELDS if key in original},
            "evaluations": outputs,
            "format_compliant": bool(raw["text"].rstrip().splitlines() and
                re.fullmatch(r"####\s+[+-]?(?:\d[\d,.]*|\.\d+)",
                                            raw["text"].rstrip().splitlines()[-1].strip()))}


def _group(records):
    groups = defaultdict(dict)
    for r in records:
        key = (r["source"], r["partition"], r["length"], r["steps"], r["strategy"])
        if r["sample_id"] in groups[key]:
            raise ValueError(f"Duplicate original question within a run and method: {key}")
        groups[key][r["sample_id"]] = r
    return groups


def summary(groups):
    results = []
    for (source, part, length, steps, strategy), index in groups.items():
        for evaluator in EVALUATORS:
            rows = list(index.values())
            evals = [r["evaluations"][evaluator] for r in rows]
            n = len(rows)
            parsed = sum(e["status"] == "parsed" for e in evals)
            correct = sum(e["correct"] for e in evals)
            results.append({"source": source, "partition": part, "length": length, "steps": steps,
                            "strategy": strategy, "evaluator": evaluator, "questions": n, "correct": correct,
                            "accuracy": correct/n, "parse_failure_rate": (n-parsed)/n,
                            "ambiguous_rate": sum(e["ambiguous"] for e in evals)/n,
                            "truncation_rate": sum(r["truncated"] for r in rows)/n,
                            "format_compliance": sum(r["format_compliant"] for r in rows)/n,
                            "accuracy_among_parsed": correct/parsed if parsed else None,
                            "median_wall_seconds": statistics.median(r["wall_seconds"] for r in rows),
                            "median_forward_rows": statistics.median(r["forward_rows"] for r in rows),
                            "original_accuracy": sum(r["original_scoring"]["correct"] for r in rows)/n})
    return results


def comparisons(groups, *, seed, resamples):
    rows = []
    for (source, part, length, steps, method), index in groups.items():
        anchors = [(s, strategy, bases) for (run, fold, size, s, strategy), bases in groups.items()
                   if (run, fold, size) == (source, part, length) and (
                       strategy in {"confidence", "official_confidence", "margin", "compute_matched_confidence",
                                    "commit_now"} or strategy.startswith("confidence_"))
                   and (s, strategy) != (steps, method)]
        for base_steps, base_method, baseline in anchors:
            ids = sorted(index.keys() | baseline.keys())
            for evaluator in EVALUATORS:
                data = [{"cluster": f"gsm8k:{sample}",
                         "method_correct": index.get(sample, {}).get("evaluations", {}).get(evaluator, {}).get("correct"),
                         "baseline_correct": baseline.get(sample, {}).get("evaluations", {}).get(evaluator, {}).get("correct")}
                        for sample in ids]
                rows.append({"source": source, "partition": part, "length": length, "steps": steps,
                             "strategy": method, "baseline_steps": base_steps, "baseline": base_method,
                             "evaluator": evaluator, **paired(data, seed=seed, resamples=resamples)})
    return rows


def frontier(metrics):
    selected = defaultdict(list)
    for row in metrics:
        selected[row["source"], row["partition"], row["length"], row["evaluator"]].append(row)
    for rows in selected.values():
        for row in rows:
            latency, acc = row["median_wall_seconds"], row["accuracy"]
            yield {**row, "pareto": not any(
                other["median_wall_seconds"] <= latency and other["accuracy"] >= acc
                and (other["median_wall_seconds"] < latency or other["accuracy"] > acc) for other in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = json.loads((root/"configs/p5_rescore.yaml").read_text())
    args.bootstrap = cfg["bootstrap"] if args.bootstrap is None else args.bootstrap
    output = (args.output or root / cfg["archive"]).resolve()
    if any(output.is_relative_to(path.resolve()) for path in (root/"results/p4", root/"results/p2fix")):
        raise ValueError("P5 outputs must not enter historical result directories")
    output.mkdir(parents=True, exist_ok=True)
    question_table, _ = read_split("gsm8k")
    sources, compact, review, disagreements, branches = [], [], [], [], defaultdict(dict)
    seed = cfg["review_seed"]
    rng = random.Random(seed)
    tokenizer = None
    with (output/"rescored_generation_results.jsonl").open("w", encoding="utf-8") as stream:
        for name, folder, cfg_file in history(root):
            config = json.loads(cfg_file.read_text())
            state = json.loads((folder/"status.json").read_text())
            run = state.get("run_id", state.get("run"))
            if not run or not config.get("commit") or not config.get("model"):
                raise ValueError(f"Missing provenance in {folder}")
            gen = folder/"generation_results.jsonl"
            inputs = [source_record(cfg_file, root), source_record(folder/"status.json", root)]
            count = 0
            if name.startswith("p3_") and tokenizer is None:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
            for line, original in enumerate(jsonl(gen), 1):
                raw = reshape(original, config, tokenizer)
                question = question_table[raw["sample_id"]]
                row = {"source": name, "original_run_id": run, "commit": config["commit"],
                       "model_revision": config["model"], "source_line": line,
                       **rescore_row(raw, original, question["answer"])}
                json_line(stream, row)
                count += 1
                picks = {k: row["evaluations"][k]["answer"] for k in EVALUATORS}
                statuses = {k: row["evaluations"][k]["status"] for k in EVALUATORS}
                flag = (picks["E2"] != picks["E4"] or picks["E2"] != picks["E3"] or
                        picks["E2"] != picks["E1"] or any(v in {"ambiguous","conflicting_answers"} for v in statuses.values()))
                if flag:
                    disagreements.append({k:row[k] for k in ("source","original_run_id","source_line","sample_id",
                                                              "length","steps","strategy")} |
                                         {"answers": picks, "statuses": statuses})
                if flag or rng.random() < .05 or (name=="p4_core" and row["strategy"] in {"commit_now","defer"}):
                    # Answer candidates are shown without scoring policy labels or a correctness indicator.
                    options = sorted({p for p in picks.values() if p is not None})
                    review.append(({"question":question["question"],"generated_response":row["text"],
                                    "candidate_answers":options,"ambiguous":any(row["evaluations"][k]["ambiguous"]
                                        for k in ("E2","E3")), "human_answer":"","reasoning_error":"",
                                    "status":"manual_review_pending"},
                                   {k:row[k] for k in ("original_run_id","source","source_line","sample_id","strategy",
                                                       "state_id","length","steps")}))
                if name == "p4_core" and row["strategy"] in {"commit_now","defer"}:
                    branches[row["state_id"]][row["strategy"]] = row
                compact.append({k:v for k,v in row.items() if k not in {"text","generated_ids"}})
            inputs.append(source_record(gen, root, rows=count))
            for sub in ("counterfactual_results.jsonl","decision_projection.csv","matched_mc_fidelity.csv",
                        "tangent_results.csv","vjp_results.csv","bootstrap_ci.csv","visible_replacement.csv",
                        "future_readouts.parquet","future_trajectory_metrics.parquet","runtime_profile.csv",
                        "selection.json","budget.json","manifest.jsonl"):
                if (folder/sub).is_file():
                    inputs.append(source_record(folder/sub,root))
            sources.append({"source":name,"run_id":run,"state":state["state"],"commit":config["commit"],
                            "model_revision":config["model"],"generations":count,"inputs":inputs})
    pilot = next(r for r in sources if r["source"]=="p4_pilot")
    if pilot["generations"] != 960 or pilot["state"] != "completed":
        raise ValueError(f"Expected all 960 actual P4 pilot generations, found {pilot['generations']}")
    for item in sources:
        for file in item["inputs"]:
            if sha(root/file["path"]) != file["sha256"]:
                raise RuntimeError("Historical source changed during reanalysis")
    archives = [source_record(path, root) for name in ("probllada-p4-gpu-20261215-results.tar.gz",
                                                        "probllada-p2fix-p3-results.tar.gz")
                if (path := root/".cache"/name).is_file()]
    write_json(output/"source_manifest.json", {"immutable_sources":sources,"archives":archives,
        "reference_dataset":"pinned GSM8K train","generations":len(compact),"originals_modified":False,
        "tokenizer_sha256": {name:sha(MODEL_DIR/name) for name in ("tokenizer.json","tokenizer_config.json")}})
    write_json(output/"extractor_version.json", {"version":VERSION,"implementation_sha256":
        sha(Path(__file__).with_name("answer_extraction.py")),"manual":"manual_review_pending",
        "unit_validation":"when a reference unit is available, archived GSM8K numeric references do not certify units",
        "historical_status":"exploratory"})
    rng.shuffle(review)
    cards, mapping = [], []
    for card, metadata in review:
        rid = f"p5-{rng.getrandbits(96):024x}"
        cards.append({"review_id":rid,**card})
        mapping.append({"review_id":rid,**metadata})
    csv_table(output/"blind_review.csv",cards)
    write_json(output/"blind_review_mapping.private.json",mapping)
    grouped = _group(compact)
    metrics = summary(grouped)
    csv_table(output/"rescoring_summary.csv",metrics)
    csv_table(output/"rescoring_disagreements.csv",disagreements)
    csv_table(output/"rescored_paired_comparisons.csv",comparisons(grouped,seed=seed,resamples=args.bootstrap))
    csv_table(output/"accuracy_latency_frontier.csv",list(frontier(metrics)))
    cf = root/"results/p4/2026-12-15/core/results/p4"
    interventions(cf, branches, output, seed, args.bootstrap)
    audit_core(cf,output,seed,args.bootstrap)
    print(f"Rescored {len(compact)} original generations, full P4 pilot {pilot['generations']}, "
          f"and queued {len(cards)} blinded human reviews.")


if __name__ == "__main__":
    main()
