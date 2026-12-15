"""Historical P4 analyses with question/article clusters and recorded provenance."""

import csv
import json
import statistics
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from probllada.assets import write_json
from probllada.p2fix.statistics import normalized_ranks, row_key, summarize
from probllada.p4.evaluation import compare_scores, paired
from probllada.p4.output import csv_table

FAMILIES = ("future_confidence_weighted", "future_lexical_cold", "future_native_stochastic", "future_random")
PREDICTORS = ("future_random_future_flip", "future_random_adaptation_value",
              "future_random_future_anchor_risk", "target_confidence", "target_margin")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def correlation(x, y):
    if len(x) < 3 or min(np.std(x), np.std(y)) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def interventions(core, branches, output, seed, resamples):
    records = []
    with (core/"counterfactual_results.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            joined = branches.get(row["state_id"], {})
            if joined.keys() != {"commit_now","defer"}:
                records.append({**row,"join_status":"missing_branch"})
                continue
            left, right = joined["commit_now"], joined["defer"]
            a, b = left["generated_ids"], right["generated_ids"]
            diff = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
            if diff != row["token_changes"]:
                raise ValueError("Saved token edit count disagrees with historical branches")
            comparisons = {}
            for eval_name in ("E0","E1","E2","E3","E4"):
                once, twice = left["evaluations"][eval_name], right["evaluations"][eval_name]
                both = once["status"] == twice["status"] == "parsed"
                comparisons[eval_name] = {
                    "baseline_correct":once["correct"],"method_correct":twice["correct"],
                    "both_parsed":both, "numeric_changed": (once["answer"] != twice["answer"]) if both else None,
                    "format_only_change": (diff > 0 and once["answer"] == twice["answer"]
                                           and twice["answer"] is not None and
                                           (left["format_compliant"] != right["format_compliant"]
                                            or left["evaluations"]["E1"]["status"] != right["evaluations"]["E1"]["status"]))
                                           if both else None,
                    "output_changed_same_number": (diff > 0 and once["answer"] == twice["answer"]) if both else None,
                    "one_parse_missing": (once["status"]=="parsed") != (twice["status"]=="parsed"),
                }
            records.append({**row,"join_status":"paired","output_token_changes_verified":diff,
                            "rescored":comparisons})
    valid = [r for r in records if r["join_status"]=="paired"]
    if len(valid) != 16:
        raise ValueError(f"Expected 16 preserved P4 core branch pairs, got {len(valid)}")
    metric = []
    for name in ("E0","E1","E2","E3","E4"):
        items = [{"cluster":r["cluster"],**r["rescored"][name]} for r in valid]
        score = paired(items, seed=seed, resamples=resamples)
        metric.append({"evaluator":name, "commit_correct":sum(x["baseline_correct"] for x in items),
                       "defer_correct":sum(x["method_correct"] for x in items),
                       "identical_tokens":sum(r["output_token_changes_verified"]==0 for r in valid),
                       "numeric_pairs":sum(x["both_parsed"] for x in items),
                       "numeric_changed":sum(x["numeric_changed"] is True for x in items),
                       "one_parse_missing":sum(x["one_parse_missing"] for x in items),
                       "format_only_change":sum(x["format_only_change"] is True for x in items),
                       "changed_tokens_same_number":sum(x["output_changed_same_number"] is True for x in items),
                       "beneficial_rate":score["incorrect_to_correct"]/len(valid),
                       "harmful_rate":score["correct_to_incorrect"]/len(valid), **score})
    csv_table(output/"rescored_counterfactual_summary.csv",metric)
    with (output/"rescored_counterfactual_outputs.jsonl").open("w", encoding="utf-8") as stream:
        for row in records:
            print(json.dumps(row,allow_nan=False),file=stream)
    signs = {"target_confidence":-1, "target_margin":-1}
    descriptions = []
    for field in PREDICTORS:
        obs = [r for r in valid if r.get(field) is not None]
        x = [r[field] for r in obs]
        y = [r["output_token_changes_verified"] for r in obs]
        rows = [{"state_id":r["state_id"],"cluster":r["cluster"],"is_error":bool(n),
                 "uncertainty_score":r[field]*signs.get(field,1)} for r,n in zip(obs,y,strict=True)]
        stats = summarize(rows) if rows else {}
        descriptions.append({"predictor":field,"pairs":len(obs),"output_changed":sum(value>0 for value in y),
                             "pearson_token_distance":correlation(x,y),
                             "spearman_token_distance":correlation(normalized_ranks(x),normalized_ranks(y)) if x else None,
                             "output_change_auroc":stats.get("auroc"),"output_change_auprc":stats.get("auprc"),
                             "missing":len(valid)-len(obs),"exploratory":True})
    csv_table(output/"intervention_susceptibility.csv",descriptions)


def audit_core(core, output, seed, resamples):
    # Only the handful of requested readouts enter the in-memory cluster bootstrap.
    groups, baselines, rows_by_type = defaultdict(list), {}, defaultdict(int)
    columns = ("state_id","cluster","position","partition","readout","method","confidence","uncertainty_score","is_error")
    for batch in pq.ParquetFile(core/"future_readouts.parquet").iter_batches(columns=columns,batch_size=2048):
        for row in batch.to_pylist():
            rows_by_type[row["readout"]] += 1
            if row["partition"] != "exploration" or row["method"] not in FAMILIES:
                continue
            if row["readout"] in {"future_anchor_risk","future_support_gain"} and row["uncertainty_score"] is not None:
                groups[row["method"],row["readout"]].append(row)
                baselines[row_key(row)] = 1 - row["confidence"]
    grouped_stats = []
    for method in FAMILIES:
        risk = groups[method,"future_anchor_risk"]
        signed_shift = {row_key(r):r["uncertainty_score"] for r in groups[method,"future_support_gain"]}
        shared = [r for r in risk if row_key(r) in signed_shift]
        if not shared:
            raise ValueError(f"No common historical future readouts for {method}")
        identity_error = max(abs(r["uncertainty_score"]-baselines[row_key(r)]+signed_shift[row_key(r)]) for r in shared)
        for label, rows in (
            ("confidence", [{**r,"uncertainty_score":baselines[row_key(r)]} for r in shared]),
            ("negative_mean_shift", [{**r,"uncertainty_score":-signed_shift[row_key(r)]} for r in shared]),
            ("future_anchor_risk", shared),
        ):
            grouped_stats.append({"method":method,"readout":label,"scope":"P4 historical exploration","max_identity_error":
                                  identity_error,"excluded_for_common_support":len(risk)-len(shared),
                                  **compare_scores(rows,baselines,seed=seed,resamples=resamples)})
    csv_table(output/"historical_future_belief.csv",grouped_stats)

    projection, gaussian, visibility = defaultdict(list), defaultdict(list), defaultdict(lambda:[0,0,0])
    states = set()
    for row in csv_rows(core/"decision_projection.csv"):
        if row["distribution"]=="discrete" and row["center"]=="anchor" and row["relative_l2_defined"]=="True":
            projection[row["projection"]].append(float(row["relative_l2"]))
            states.add(row["state_id"])
    for row in csv_rows(core/"tangent_results.csv"):
        if row["distribution"]=="gaussian" and row["relative_l2_defined"]=="True":
            gaussian[row["center"]].append(float(row["relative_l2"]))
    for row in csv_rows(core/"visible_replacement.csv"):
        counts = visibility[row["method"]]
        counts[0] += 1
        counts[1] += int(row["visible_replacements"])
        counts[2] += row["protected_changed"]=="True"
    traj = pq.ParquetFile(core/"future_trajectory_metrics.parquet").metadata.num_rows
    write_json(output/"historical_protocol_audit.json",{
        "decision_source_states":len(states),"decision_projection":{k:{"n":len(v),"median_relative_l2":statistics.median(v)}
                                                                      for k,v in projection.items()},
        "gaussian_jvp_by_scale":{k:{"n":len(v),"median_relative_l2":statistics.median(v)} for k,v in gaussian.items()},
        "visible_replacement":{k:dict(zip(("candidates","replaced_visible","exposed_targets"),v,strict=True))
                               for k,v in visibility.items()},
        "future_readout_counts":dict(rows_by_type),"natural_trajectory_rows":traj,
        "variance_incremental_historical":"unavailable: candidate anchor-probability variance was not exported",
        "independent_replication":"pending; historical inputs were used in P4 exploration",
    })
