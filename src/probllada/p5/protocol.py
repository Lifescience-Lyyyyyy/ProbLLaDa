"""Pinned prompts, validated schedules and disjoint development partitions."""

import hashlib
import json
import os
import random
from pathlib import Path

from probllada.assets import DATA, DATASET_SPECS, RUNS, write_json
from probllada.p2fix.data import partitions
from probllada.p4.generation import Schedule
from probllada.p4.scheduler import digest

ROOT = Path(__file__).resolve().parents[3]
PROMPT = ("Solve the following problem step by step.\n"
          "Give your final numerical answer on the last line\n"
          "in the format: #### <number>.\n\n")
SCHEDULES = {"legacy_short":(64,16,64),"legacy_medium":(128,32,128),"standard":(256,64,128),
             "standard_efficient":(256,32,128),"long_reasoning":(512,128,128)}
PROFILES = {"smoke":"smoke","core":"core","pilot":"generation","intervention":"intervention",
            "diversification":"diversification","confirmation":"confirmation"}


def prompt(question, variant):
    if variant=="legacy":
        return question
    if variant=="numerical_final_line":
        return PROMPT+question
    raise ValueError(f"Unknown prompt protocol {variant}")


def settings(profile):
    cfg=json.loads((ROOT/f"configs/p5_{PROFILES[profile]}.yaml").read_text())
    for name in cfg["schedules"]:
        Schedule(1,*SCHEDULES[name]).counts()
    if cfg["prompt"] not in {"legacy","numerical_final_line"}:
        raise ValueError("Unknown prompt")
    return cfg


def sources(root,runs):
    yield from sorted((root/"results/p4").glob("**/results/p4/protocol_audit.json"))
    yield from sorted((runs/"p4").glob("*/results/p4/protocol_audit.json"))


def freeze_splits(*, root=ROOT, runs=RUNS, seed=55071):
    tables, old, clusters=partitions()
    excluded=set().union(*old["gsm8k"].values())
    wiki_excluded={clusters["wikitext103"][i] for ids in old["wikitext103"].values() for i in ids}
    checked=set()
    for path in sources(root,runs):
        audit=json.loads(path.read_text())
        if "partitions" in audit and audit.get("gsm8k_split")=="train":
            excluded.update(i for values in audit["partitions"].values() for i in values)
            checked.add(digest(audit["partitions"]))
    if not checked:
        raise ValueError("Cannot freeze P5 without P4 partition provenance")
    old_prefix=("results/p2fix/by_run/*/manifest.jsonl","results/p4/**/results/p4/manifest.jsonl")
    manifests=[path for glob in old_prefix for path in root.glob(glob)]
    for glob in ("p2fix-*/results/p2fix/manifest.jsonl","p3-*/results/p2fix/manifest.jsonl",
                 "p4/*/results/p4/manifest.jsonl"):
        manifests.extend(runs.glob(glob))
    for path in sorted(manifests):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row=json.loads(line)
                if isinstance(row.get("sample_id"),int):
                    sample=row["sample_id"]
                    if row.get("dataset")=="gsm8k":
                        excluded.add(sample)
                    elif row.get("dataset")=="wikitext103":
                        wiki_excluded.add(clusters["wikitext103"][sample])
    total=len(tables["gsm8k"])
    if any(not 0<=i<total for i in excluded):
        raise ValueError("A historical sample is outside the pinned split")
    pool=random.Random(seed).sample(sorted(set(range(total))-excluded),128+32+256)
    folds={"exploration":pool[:128],"diagnostic":pool[128:160],"confirmation":pool[160:]}
    available={article for index,article in clusters["wikitext103"].items()
               if article not in wiki_excluded and article!=-1
               and len(tables["wikitext103"][index]["text"].strip())>=160}
    audit={"seed":seed,"gsm8k_split":"train","official_test":"sealed","folds":folds,
           "hashes":{name:digest(ids) for name,ids in folds.items()},
           "excluded_gsm8k_count":len(excluded),"excluded_gsm8k_sha256":digest(sorted(excluded)),
           "historical_manifest_count":len(manifests),"p4_partitions_sha256":sorted(checked),
           "wikitext_untouched_eligible_articles":len(available),
           "text_recovery_source":"unused original GSM8K train questions",
           "dataset_specs":DATASET_SPECS}
    return tables["gsm8k"],audit


def protect_split(path,audit):
    if path.exists():
        saved=json.loads(path.read_text())
        if (saved["hashes"]!=audit["hashes"] or saved["dataset_specs"]!=json.loads(json.dumps(audit["dataset_specs"]))):
            raise ValueError("Frozen P5 partition differs. Investigate historical exclusions before replacing it.")
        return saved
    write_json(path,audit)
    return json.loads(path.read_text())


def plan(profile,cfg,audit):
    split={"smoke":"diagnostic","core":"diagnostic","pilot":"exploration","intervention":"diagnostic",
           "diversification":"exploration","confirmation":"confirmation"}[profile]
    ids=audit["folds"][split]
    if not 1<=cfg["questions"]<=len(ids):
        raise ValueError("Configured count exceeds disjoint cohort")
    for j, sample in enumerate(ids[:cfg["questions"]]):
        for name in cfg["schedules"]:
            yield {"key":f"{profile}-{sample}-{name}","profile":profile,"partition":split,
                   "cluster":f"gsm8k:{sample}","dataset":"gsm8k","split":"train","sample_id":sample,
                   "schedule":name,"length":SCHEDULES[name][0],"steps":SCHEDULES[name][1],
                   "block":SCHEDULES[name][2],"diagnostic_index":j,"task":profile}
