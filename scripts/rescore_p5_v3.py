"""Check the frozen E3 scores before writing a separate v3 sensitivity analysis."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from probllada.assets import write_json
from probllada.p4.evaluation import paired
from probllada.p4.output import csv_table
from probllada.p5 import answer_v2, answer_v3
from probllada.p5.answer_extraction import score
from probllada.p5.output import json_rows
from probllada.p5.rescoring import sha


def run(history, matched, output):
    totals=defaultdict(Counter)
    changed=[]
    matched_scores=defaultdict(dict)
    sources={}
    for cohort,path,expected in (("history",history,2163),("matched",matched,320)):
        count=0
        for row in json_rows(path):
            strategy=row["strategy"]
            group=row["source"] if cohort=="history" else strategy
            saved=row["evaluations"]["E3"] if cohort=="history" else {
                "answer":row["answer"],"status":row["parse_status"],"correct":row["correct"],
            }
            text,reference,truncation=row["text"],row["reference_answer"],row["truncated"]
            old,conflict=answer_v2.extract(text,contextual=True,truncated=truncation)
            before=score(old,reference)
            if (old.answer,old.status,before)!=(saved["answer"],saved["status"],saved["correct"]):
                raise ValueError(f"Frozen E3 mismatch in {cohort} at row {count+1}")
            new,_=answer_v3.extract(text,truncated=truncation)
            after=score(new,reference)
            if (old.answer is not None or conflict) and new!=old:
                raise ValueError("v3 changed an already parsed or conflicting output")
            units=totals[cohort,group]
            units.update({"rows":1,"old_correct":int(before),"v3_correct":int(after),
                          "old_parsed":int(old.answer is not None),"v3_parsed":int(new.answer is not None),
                          "gains":int(after and not before),"losses":int(before and not after)})
            if new!=old:
                changed.append({"cohort":cohort,"group":group,"sample_id":row["sample_id"],
                                "source_line":row.get("source_line",count+1),"strategy":strategy,
                                "old_answer":old.answer,"v3_answer":new.answer,"old_status":old.status,
                                "old_source_span":old.source_span,"v3_source_span":new.source_span,
                                "v3_rule":new.extraction_rule,"old_correct":before,"v3_correct":after})
            if cohort=="matched":
                if row["sample_id"] in matched_scores[strategy]:
                    raise ValueError("Duplicate strategy outcome in the paired cohort")
                matched_scores[strategy][row["sample_id"]]=(before,after)
            count+=1
        if count!=expected:
            raise ValueError(f"{cohort} has {count} outputs, expected {expected}")
        sources[cohort]={"rows":count,"sha256":sha(path)}

    margin,candidate=(matched_scores[name] for name in ("margin","mean_var_b"))
    if len(matched_scores)!=5 or len(margin)!=64 or any(values.keys()!=margin.keys() for values in matched_scores.values()):
        raise ValueError("Matched cohort must contain five strategies and 64 common questions")
    contrasts={}
    for index,label in enumerate(("E3_v2","E3_v3")):
        contrasts[label]=paired([{"cluster":f"gsm8k:{qid}","baseline_correct":margin[qid][index],
                                  "method_correct":candidate[qid][index]} for qid in margin],seed=55071)
    output.mkdir(parents=True,exist_ok=True)
    by_group=[{"cohort":cohort,"group":group,**counts} for (cohort,group),counts in sorted(totals.items())]
    csv_table(output/"scoring_changes.csv",changed)
    csv_table(output/"scoring_groups.csv",by_group)
    report={"version":answer_v3.VERSION,"sources":sources,"groups":by_group,"paired_margin_vs_mean_var":contrasts,
            "new_rule_counts":dict(Counter(item["v3_rule"] for item in changed))}
    write_json(output/"scoring_summary.json",report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history",type=Path)
    parser.add_argument("matched",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    report=run(args.history,args.matched,args.output)
    print("Audited",sum(source["rows"] for source in report["sources"].values()),"frozen outputs")
