"""Run the bounded offline LLaDA smoke suite on one CUDA GPU."""

import argparse
import csv
import json
import re
import signal
import subprocess
import time
import traceback
from datetime import datetime, timezone
from decimal import Decimal

import pyarrow.parquet
import torch

from probllada.adapter import Adapter
from probllada.assets import DATASETS, DATASET_SPECS, LOGS, MODEL_REVISION, RUNS, write_json
from probllada.candidates import Moments
from probllada.llada import generate, load_checkpoint, prompt_ids

PROMPTS = (
    "What is 17 times 23? Show the calculation.",
    "A shop sells three notebooks at $4 each and two pencils at $1 each. What is the total?",
    "All jays are birds. No birds are mammals. Can a jay be a mammal?",
    "What is the capital of Canada?",
    "Write a Python function that returns the factorial of a nonnegative integer.",
    "Describe a quiet train station in two sentences.",
    "Why does the Moon appear to change shape?",
    "Sort 11, 3, 19, 2 and 5 from smallest to largest.",
)


def load_rows(name):
    _, revision, _, filename = DATASET_SPECS[name]
    directory = DATASETS / name / revision
    ids = json.loads((directory / "dataset_manifest.json").read_text())["development_row_ids"]
    data = pyarrow.parquet.read_table(directory / filename)
    return list(zip(ids, data.take(ids).to_pylist(), strict=True))


def last_number(text):
    values = re.findall(r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)", text)
    return format(Decimal(values[-1].replace(",", "")).normalize(), "f") if values else None


def masked_metrics(errors, score):
    order = score.argsort(descending=True, stable=True)
    errors = errors[order].double().cpu()
    ordered = score[order].cpu()
    group_end = torch.cat((ordered[:-1] != ordered[1:], torch.ones(1, dtype=torch.bool)))
    ranks = torch.arange(1, 1 + len(errors), dtype=torch.float64)[group_end]
    tp = errors.cumsum(0)[group_end]
    coverage_metrics = {
        "error_rate": errors.mean().item(), "precision_at_5": errors[:5].mean().item(),
        "risk_coverage": [
            [coverage, errors[-max(1, int(coverage * len(errors))):].mean().item()]
            for coverage in (0.25, 0.5, 0.75, 1.0)
        ],
    }
    if tp[-1] == 0 or tp[-1] == len(errors):
        return {"auroc": None, "auprc": None, **coverage_metrics}
    recall = torch.cat((torch.zeros(1), tp / tp[-1]))
    fpr = torch.cat((torch.zeros(1), (ranks - tp) / (len(errors) - tp[-1])))
    precision = tp / ranks
    return {
        "auroc": torch.trapezoid(recall, fpr).item(),
        "auprc": (recall.diff() * precision).sum().item(),
        **coverage_metrics,
    }


@torch.inference_mode()
def sample(model, tokenizer, adapter, job):
    kind = job["kind"]
    if kind == "recovery":
        plain = tokenizer(job["text"], return_tensors="pt", truncation=True, max_length=128).input_ids.to(model.device)
        editable = torch.ones_like(plain, dtype=torch.bool)
        for token_id in tokenizer.all_special_ids:
            editable &= plain != token_id
        positions = editable.nonzero(as_tuple=True)[1]
        rng = torch.Generator(device=model.device).manual_seed(42 + job["row_id"])
        indexes = positions[torch.randperm(len(positions), device=model.device, generator=rng)]
        indexes = indexes[:max(1, round(len(indexes) * job["ratio"]))]
        if not len(indexes):
            raise ValueError("Masked recovery sample has no editable tokens")
        tokens = plain.clone()
        tokens[:, indexes] = model.config.mask_token_id
        native = model(tokens)
        report = adapter.analyse(tokens, native.logits.argmax(-1), editable, seed=4242)
        logits = report["output"].logits[0, indexes].float()
        if not torch.equal(native.logits, report["output"].logits):
            raise RuntimeError("Variance propagation changed deterministic logits")
        scores, prediction = logits.softmax(-1).topk(2, dim=-1)
        errors = prediction[:, 0] != plain[0, indexes]
        metrics = {
            "confidence": 1 - scores[:, 0],
            "entropy": -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1),
            "margin": logits.topk(2, dim=-1).values.diff(dim=-1).squeeze(-1),
            "boundary": report["boundary"][0, indexes].sqrt().mean(-1),
            "propagated": report["final"][0, indexes].sqrt().mean(-1),
        }
        return {"masked_count": len(indexes), "accuracy": (~errors).float().mean().item(),
                "metrics": {name: masked_metrics(errors, score) for name, score in metrics.items()}}

    prompt = prompt_ids(tokenizer, model, job["question"])
    if kind == "matched":
        captured = {}

        def capture(step, tokens, logits):
            if step == job["step"]:
                captured["tokens"] = tokens.clone()
                captured["prediction"] = logits.argmax(-1)

        generate(model, tokenizer, prompt, callback=capture)
        tokens = captured["tokens"]
        editable = torch.arange(tokens.shape[-1], device=model.device)[None, :] >= prompt.shape[-1]
        for token_id in tokenizer.all_special_ids:
            if token_id != model.config.mask_token_id:
                editable &= tokens != token_id
        stats = adapter.analyse(tokens, captured["prediction"], editable,
                                count=job["count"], seed=42 + job["count"], matched=True)
        reference = stats["candidate_final"]
        summary = {}
        for key in ("boundary", "final"):
            error = stats[key] - reference
            summary[key] = {"absolute_error": error.abs().mean().item(), "relative_l2": (
                error.norm() / reference.norm().clamp_min(1e-12)).item()}
        native = model(tokens, output_hidden_states=True)
        disabled = adapter(tokens, output_hidden_states=True)
        zero, zero_variance, _ = adapter.propagate(tokens, torch.zeros_like(stats["boundary"]))
        equality = {
            "disabled_logits": torch.equal(native.logits, disabled.logits),
            "disabled_hidden": all(torch.equal(a, b) for a, b in
                                   zip(native.hidden_states, disabled.hidden_states, strict=True)),
            "zero_logits": torch.equal(native.logits, zero.logits),
            "zero_variance": zero_variance.count_nonzero().item() == 0,
            "nonzero_logits": torch.equal(native.logits, stats["output"].logits),
        }
        if not all(equality.values()):
            raise RuntimeError(f"Deterministic equivalence failed: {equality}")
        result = {"equivalence": equality, "comparisons": summary,
                  "mean_mismatch_rms": stats["mean_mismatch"].square().mean().sqrt().item(),
                  "layer_scores": [row.mean().item() for row in stats["layer_scores"]]}
        if job["count"] == 32:
            anchor = adapter.hidden(tokens)
            scale = 0.1
            rng = torch.Generator(device=tokens.device).manual_seed(719)
            gaussian = Moments()
            for _ in range(32):
                noise = torch.randn(anchor.shape, device=anchor.device, generator=rng)
                boundary_input = (anchor.float() + noise * stats["boundary"].sqrt() * scale).to(anchor.dtype)
                gaussian.update(adapter.hidden(tokens, final=True, boundary_input=boundary_input))
            reference = gaussian.variance()
            result["gaussian"] = {
                "scale": scale, "count": 32,
                "relative_l2": ((stats["final"] * scale ** 2 - reference).norm()
                                / reference.norm().clamp_min(1e-12)).item(),
            }
            k4 = adapter.analyse(tokens, captured["prediction"], editable, count=4, seed=46)
            result["boundary_k4_vs_k32_relative_l2"] = (
                (k4["boundary"] - stats["boundary"]).norm() / stats["boundary"].norm().clamp_min(1e-12)
            ).item()
        return result

    result = generate(model, tokenizer, prompt, length=job.get("length", 64), steps=job.get("steps", 16))
    if kind == "gsm8k":
        extracted = last_number(result["text"])
        reference = last_number(job["answer"].split("####")[-1])
        result.update(extracted=extracted, reference=reference,
                      correct=reference is not None and extracted == reference)
    return result


def jobs(profile):
    extended = profile == "extended"
    count = 100 if extended else 16
    for i, question in enumerate(PROMPTS):
        yield f"generation_{i:02}", {"kind": "generation", "question": question}
    for row_id, row in load_rows("gsm8k")[:count]:
        yield f"gsm8k_{row_id}", {"kind": "gsm8k", "row_id": row_id, **row}
    for length, steps in ((64, 16), (128, 32), (256, 64)):
        yield f"profile_{length}", {"kind": "profile", "question": PROMPTS[0], "length": length, "steps": steps}
    for i, question in enumerate(PROMPTS[:8 if extended else 2]):
        for step in (0, 7, 14):
            yield f"matched_{i}_{step}", {"kind": "matched", "question": question, "step": step, "count": 4}
        if i < (4 if extended else 2):
            yield f"monte_carlo_{i}", {"kind": "matched", "question": question, "step": 7, "count": 32}
    for name in DATASET_SPECS:
        for row_id, row in load_rows(name)[:count]:
            for ratio in (0.25, 0.5, 0.75):
                yield f"recovery_{name}_{row_id}_{ratio}", {
                    "kind": "recovery", "dataset": name, "row_id": row_id,
                    "ratio": ratio, "text": row.get("text", row.get("question")),
                }


def summarize(run, results):
    groups = {kind: [(key, data) for key, data in results.items() if data["job"]["kind"] == kind]
              for kind in ("generation", "gsm8k", "profile", "matched", "recovery")}
    with (run / "generation_smoke.jsonl").open("w", encoding="utf-8") as stream:
        for item in groups["generation"]:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    baseline = [data["result"]["correct"] for _, data in groups["gsm8k"]]
    write_json(run / "gsm8k_summary.json", {"development_count": len(baseline),
                                          "correct": sum(baseline),
                                          "accuracy": sum(baseline) / len(baseline) if baseline else None})
    with (run / "baseline_profile.csv").open("w", newline="") as stream:
        columns = ["length", "steps", "total_sequence_length", "latency_s", "forward_count",
                   "peak_allocated_bytes", "peak_reserved_bytes", "tokens_per_second"]
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for _, data in groups["profile"]:
            row = {**data["job"], **data["result"]}
            row["tokens_per_second"] = row["length"] / row["latency_s"]
            writer.writerow({name: row[name] for name in columns})
    write_json(run / "forward_equivalence.json",
               {key: data["result"]["equivalence"] for key, data in groups["matched"]})
    for filename, headers, rows in (
        ("candidate_initialization.csv", ("sample", "count", "mean_mismatch_rms"),
         ((key, data["job"]["count"], data["result"]["mean_mismatch_rms"])
          for key, data in groups["matched"])),
        ("propagation_layer_metrics.csv", ("sample", "suffix_layer", "mean_token_uncertainty"),
         ((key, layer, score) for key, data in groups["matched"]
          for layer, score in enumerate(data["result"]["layer_scores"], start=1))),
        ("masked_recovery_metrics.csv", ("sample", "score", "auroc", "auprc", "accuracy", "error_rate"),
         ((key, score, value["auroc"], value["auprc"], data["result"]["accuracy"], value["error_rate"])
          for key, data in groups["recovery"] for score, value in data["result"]["metrics"].items())),
    ):
        with (run / filename).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-hours", type=float, default=8)
    parser.add_argument("--sample-timeout", type=int, default=900)
    parser.add_argument("--profile", choices=("smoke", "extended"), default="smoke")
    args = parser.parse_args()
    if not 0 < args.max_hours <= 168 or args.sample_timeout < 1:
        parser.error("Expected max-hours in (0, 168] and positive sample-timeout")
    recent = sorted(RUNS.glob("gpu-*-*"))
    if args.profile == "extended" and not any(
        status.is_file() and json.loads(status.read_text())["state"] == "completed"
        for path in RUNS.glob("gpu-smoke-*") for status in [path / "status.json"]
    ):
        parser.error("Complete the smoke run before starting extended")
    matching = [path for path in recent if path.name.startswith(f"gpu-{args.profile}-")]
    if args.resume and not matching:
        parser.error("No run for this profile to resume")
    run = matching[-1] if args.resume else RUNS / datetime.now(timezone.utc).strftime(
        f"gpu-{args.profile}-%Y%m%dT%H%M%S%fZ")
    config = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "model": MODEL_REVISION, "datasets": DATASET_SPECS, "profile": args.profile, "seed": 42,
              "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}
    config = json.loads(json.dumps(config))
    if args.resume and json.loads((run / "config.json").read_text()) != config:
        parser.error("Run uses different code, assets or configuration")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        parser.error("Commit or set aside local project changes before a GPU run")
    write_json(run / "config.json", config)
    (run / "samples").mkdir(exist_ok=True)
    start = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    results = {path.stem: json.loads(path.read_text()) for path in sorted((run / "samples").glob("*.json"))}
    plan = list(jobs(args.profile))
    status_file = run / "status.json"
    old = json.loads(status_file.read_text()) if status_file.exists() else {}
    previous_hours = old.get("elapsed_hours", 0)
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    def timeout(*_):
        raise TimeoutError("Sample exceeded its wall-clock budget")

    def status(state, **details):
        write_json(status_file, {
            "state": state, "done": len(results), "total": len(plan), "started_at": started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_hours": previous_hours + (time.monotonic() - start) / 3600, **details,
        })

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGALRM, timeout)
    status("running")
    try:
        subprocess.run(["bash", "scripts/preflight_gpu.sh"], check=True)
        write_json(run / "environment_gpu.json", json.loads((LOGS / "environment_gpu.json").read_text()))
        torch.manual_seed(42)
        model, tokenizer = load_checkpoint()
        warm_up = generate(model, tokenizer, prompt_ids(tokenizer, model, PROMPTS[0]), length=16, steps=4)
        write_json(run / "warmup.json", {"latency_s": warm_up["latency_s"], "attention": "PyTorch SDPA"})
        adapter = Adapter(model)
        for key, job in plan:
            if key in results:
                continue
            if stop or previous_hours + (time.monotonic() - start) / 3600 >= args.max_hours:
                break
            status("running", sample=key)
            print(key, flush=True)
            signal.alarm(args.sample_timeout)
            try:
                data = {"seed": 42, "job": job, "result": sample(model, tokenizer, adapter, job)}
            finally:
                signal.alarm(0)
            write_json(run / "samples" / f"{key}.json", data)
            results[key] = data
            if job["kind"] == "generation" and all(f"generation_{i:02}" in results for i in range(len(PROMPTS))):
                phase_file = LOGS / "phase_status.json"
                phase = json.loads(phase_file.read_text()) if phase_file.exists() else {}
                phase["GPU_RUNTIME_READY"] = True
                write_json(phase_file, phase)
        summarize(run, results)
        write_json(run / "compute_budget.json", {"max_hours": args.max_hours,
                   "sample_timeout_s": args.sample_timeout, "wall_hours": previous_hours
                   + (time.monotonic() - start) / 3600})
        write_json(run / "numerical_stability.json", {"completed_samples": len(results),
                   "finite_variance_checked_per_block": True})
        status("completed" if len(results) == len(plan) else "interrupted", exit_code=0)
    except Exception:
        status("failed", exit_code=1, traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
