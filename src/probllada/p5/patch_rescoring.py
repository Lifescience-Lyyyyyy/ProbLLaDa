"""Rescore immutable v1 replays and draw a reproducible answer-only review sample."""

import argparse
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from probllada.assets import write_json
from probllada.p2fix.data import read_split
from probllada.p4.evaluation import paired
from probllada.p4.output import csv_table
from probllada.p4.scheduler import read

from . import answer_v2
from .answer_extraction import VERSION, score
from .rescoring import EVALUATORS, _group, comparisons, json_line, jsonl, sha, summary


def review_priority(rows, questions, limit=140, seed=55071):
    strata = defaultdict(list)
    changed_pairs = {r["state_id"] for r in rows if r["source"]=="p4_core"
                     and r["strategy"] in {"commit_now","defer"}
                     and len({r["evaluations"]["E3"]["correct"],r["v1"]["E3"]["correct"],
                              r["evaluations"]["E4"]["correct"]})>1}
    for row in rows:
        e3,e4 = (row["evaluations"][k] for k in ("E3","E4"))
        v1=row["v1"]["E3"]
        flags = (
            ("counterfactual",row["state_id"] in changed_pairs and row["source"]=="p4_core"
             and row["strategy"] in {"commit_now","defer"}),
            ("conflict",e3["earlier_answer_conflict"] or e3["ambiguous"]),
            ("terminal_equality",e3["extraction_rule"]=="verified_terminal_equality"),
            ("natural_conclusion",e3["extraction_rule"]=="terminal_natural_statement"),
            ("e3_only_correct",e3["correct"] and not e4["correct"]),
            ("e4_only_correct",e4["correct"] and not e3["correct"] and e3["answer"] is not None),
            ("unparsed",e3["answer"] is None),
            ("version_change",(e3["answer"],e3["correct"])!=(v1["answer"],v1["correct"])),
        )
        strata[next((label for label,enabled in flags if enabled),"agreement")].append(row)
    rng=random.Random(seed)
    picked=[(row,"counterfactual",1.) for row in strata.pop("counterfactual",[])]
    if len(picked)>limit:
        raise ValueError("Priority review capacity is below the number of mandatory paired cards")
    allocations={k:0 for k in strata}
    while len(picked)+sum(allocations.values())<min(limit,len(rows)):
        for k in sorted(strata):
            if len(picked)+sum(allocations.values())==min(limit,len(rows)):
                break
            allocations[k]+=int(allocations[k]<len(strata[k]))
    for k,pool in sorted(strata.items()):
        n=allocations[k]
        picked.extend((row,k,n/len(pool)) for row in rng.sample(pool,n))
    rng.shuffle(picked)
    cards,mapping=[],[]
    for row,stratum,probability in picked:
        key=f"p51-{rng.getrandbits(96):024x}"
        candidates=sorted({r["answer"] for version in (row["evaluations"],row["v1"])
                           for k,r in version.items() if k in EVALUATORS and r["answer"] is not None})
        cards.append({"review_id":key,"question":questions[row["sample_id"]]["question"],
                      "generated_text":row["text"],"candidate_answers":candidates,
                      "human_answer":"","ambiguity_label":"","status":"manual_review_pending"})
        mapping.append({"review_id":key,"source":row["source"],"run":row["original_run_id"],
                        "source_line":row["source_line"],"sampling_stratum":stratum,"probability":probability})
    return cards,mapping


def run(source,output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new directory for the v2 rescore")
    if read(source/"extractor_version.json")["version"]!=VERSION:
        raise ValueError("Expected a reproduced v1 archive")
    path=source/"rescored_generation_results.jsonl"
    before=sha(path)
    questions,_=read_split("gsm8k")
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    with (output/"rescored_generation_results.jsonl").open("w",encoding="utf-8") as stream:
        for row in jsonl(path):
            label=answer_v2.reference(questions[row["sample_id"]]["answer"])
            results,conflicts=answer_v2.protocols(row["text"],truncated=row["truncated"])
            v1=row["evaluations"]
            if label["canonical_reference"]!=row["reference_answer"]:
                raise ValueError(f"Reference mismatch on pinned GSM8K sample {row['sample_id']}")
            v2={**v1,**{k:{**asdict(results[k]),"earlier_answer_conflict":conflicts[k],
                         "correct":score(results[k],label["canonical_reference"])} for k in ("E2","E3")}}
            upgraded={**row,**label,"v1":v1,"evaluations":v2}
            json_line(stream,upgraded)
            rows.append(upgraded)
    if sha(path)!=before:
        raise RuntimeError("The v1 replay changed while computing v2")
    grouped=_group(rows)
    csv_table(output/"rescoring_summary.csv",summary(grouped))
    csv_table(output/"rescored_paired_comparisons.csv",comparisons(grouped,seed=55071,resamples=2000))
    merged=defaultdict(list)
    for row in rows:
        merged[row["source"]].append(row)
    comparison=[]
    for source_name,items in sorted(merged.items()):
        for key in EVALUATORS:
            pair=[{"cluster":f"gsm8k:{r['sample_id']}","baseline_correct":r["v1"][key]["correct"],
                   "method_correct":r["evaluations"][key]["correct"]} for r in items]
            comparison.append({"source":source_name,"evaluator":key,"rows":len(items),
                "v1_correct":sum(r["baseline_correct"] for r in pair),"v2_correct":sum(r["method_correct"] for r in pair),
                "v1_unparsed":sum(r["v1"][key]["status"]!="parsed" for r in items),
                "v2_unparsed":sum(r["evaluations"][key]["status"]!="parsed" for r in items),
                **paired(pair,seed=55071,resamples=2000)})
    csv_table(output/"evaluator_comparison.csv",comparison)
    branches=defaultdict(dict)
    for row in rows:
        if row["source"]=="p4_core" and row["strategy"] in {"commit_now","defer"}:
            branches[row["state_id"]][row["strategy"]]=row
    counterfactual=[]
    for version in ("v1","evaluations"):
        for k in EVALUATORS:
            pairs=[{"cluster":f"gsm8k:{b['commit_now']['sample_id']}",
                    "baseline_correct":b["commit_now"][version][k]["correct"],
                    "method_correct":b["defer"][version][k]["correct"]} for b in branches.values()]
            counterfactual.append({"version":VERSION if version=="v1" else answer_v2.VERSION,"evaluator":k,
                "commit_correct":sum(r["baseline_correct"] for r in pairs),
                "defer_correct":sum(r["method_correct"] for r in pairs),**paired(pairs,seed=55071,resamples=2000)})
    csv_table(output/"counterfactual_evaluator_comparison.csv",counterfactual)
    cards,mapping=review_priority(rows,questions)
    csv_table(output/"blind_review_priority.csv",cards)
    write_json(output/"blind_review_mapping.private.json",mapping)
    write_json(output/"extractor_version.json",{"version":answer_v2.VERSION,"v1":VERSION,
        "v2_sha256":sha(Path(answer_v2.__file__)),"source_sha256":before,"rows":len(rows),
        "review_cards":len(cards),"review_seed":55071,"manual":"manual_review_pending"})
    print(f"Compared v1 and v2 on {len(rows)} historical generations, with {len(cards)} blind review cards.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.v1,args.output)


if __name__=="__main__":
    main()
