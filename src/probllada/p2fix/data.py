"""Pinned disjoint development sets and leakage-safe masked states."""

import hashlib
import json
import random
import re
from dataclasses import dataclass
from fractions import Fraction

import pyarrow.parquet as parquet
import torch

from probllada.assets import DATASET_SPECS, DATASETS
from probllada.llada import prompt_ids


def read_split(name):
    _, revision, split, filename = DATASET_SPECS[name]
    root = DATASETS / name / revision
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    if (manifest["revision"], manifest["split"]) != (revision, split):
        raise ValueError(f"Dataset manifest mismatch for {name}")
    return parquet.read_table(root / filename).to_pylist(), manifest["development_row_ids"]


def partitions():
    tables, ids, documents = {}, {}, {}
    for name in DATASET_SPECS:
        table, pinned = read_split(name)
        legacy = pinned[:16]
        if name == "gsm8k":
            cluster = {index: index for index in range(len(table))}
            exploration, confirmation = pinned[16:56], pinned[56:100]
        else:
            starts = [index for index, row in enumerate(table)
                      if re.fullmatch(r"\s*= (?![=])[^=]+ =\s*", row["text"])]
            if not starts:
                raise ValueError("WikiText article headings could not be identified")
            starts = set(starts)
            cluster, article = {}, -1
            for index in range(len(table)):
                if index in starts:
                    # Repeated titles remain in the same statistical unit.
                    article = " ".join(table[index]["text"].strip(" =\n").casefold().split())
                cluster[index] = article
            consumed = {cluster[index] for index in legacy}
            selected = []
            shuffled = random.Random(82).sample(range(len(table)), len(table))
            for index in shuffled:
                article = cluster[index]
                if article in consumed or article == -1 or len(table[index]["text"].strip()) < 160:
                    continue
                selected.append(index)
                consumed.add(article)
            exploration, confirmation = selected[:40], selected[40:84]
        parts = {"legacy": legacy, "exploration": exploration, "confirmation": confirmation}
        units = [{cluster[index] for index in group} for group in parts.values()]
        if min(map(len, units)) < 1 or any(group & units[j] for j, right in enumerate(units)
                                          for group in units[:j]):
            raise ValueError(f"{name} partitions overlap by original statistical unit")
        tables[name], ids[name], documents[name] = table, parts, cluster
    return tables, ids, documents


def stable_seed(*parts):
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=4).digest(), "little")


def arithmetic_questions(count, seed):
    rng = random.Random(seed)
    templates = (
        ("Compute {a} + {b}.", lambda a, b, c: a + b),
        ("Compute {a} - {b}.", lambda a, b, c: a - b),
        ("Compute {a} × {b}.", lambda a, b, c: a * b),
        ("Compute {p} ÷ {b}.", lambda a, b, c: Fraction(a * b, b)),
        ("Compute ({a} + {b}) × {c}.", lambda a, b, c: (a + b) * c),
        ("Find x in x + {b} = {s}.", lambda a, b, c: a),
    )
    for index in range(count):
        a, b, c = (rng.randint(2, 32) for _ in range(3))
        template, solve = templates[index % len(templates)]
        yield {"question": template.format(a=a, b=b, c=c, p=a * b, s=a + b),
               "answer": str(solve(a, b, c))}


@dataclass
class MaskedState:
    tokens: torch.Tensor
    reference: torch.Tensor
    editable: torch.Tensor
    targets: torch.Tensor
    kinds: list
    seed: int


def state(tokenizer, model, job):
    tok = tokenizer
    source = job["row"]
    if job["task"] in {"solution", "arithmetic"}:
        prompt = prompt_ids(tok, model, source["question"])[0]
        text = source["answer"]
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True,
                      truncation=True, max_length=128)
        answer = torch.tensor(encoded["input_ids"], device=model.device)
        full = torch.cat((prompt, answer))
        editable = torch.arange(len(full), device=model.device) >= len(prompt)
        offset = text.rfind("####")
        kinds = ["prompt"] * len(prompt)
        for start, end in encoded["offset_mapping"]:
            fragment = text[start:end].strip()
            if job["task"] == "arithmetic" or (offset >= 0 and end > offset + 4):
                kinds.append("final_answer")
            elif re.search(r"\d", fragment):
                kinds.append("numerical")
            elif re.fullmatch(r"[-+*/=×÷^()]+", fragment):
                kinds.append("operator")
            else:
                kinds.append("reasoning")
    else:
        full = tok(source.get("text", source.get("question")), return_tensors="pt",
                   truncation=True, max_length=128).input_ids[0].to(model.device)
        editable = torch.ones_like(full, dtype=torch.bool)
        kinds = ["text"] * len(full)
    for token_id in tok.all_special_ids:
        editable &= full.ne(token_id)
    positions = editable.nonzero(as_tuple=True)[0]
    if not len(positions):
        raise ValueError("No editable tokens")
    seed = 42 + job["sample_id"] if job["partition"] == "legacy" else stable_seed(
        job["dataset"], job["task"], job["sample_id"], job["partition"]
    )
    rng = torch.Generator(device=full.device).manual_seed(seed)
    positions = positions[torch.randperm(len(positions), device=full.device, generator=rng)]
    targets = torch.zeros_like(editable)
    targets[positions[:max(1, round(len(positions) * job["ratio"]))]] = True
    return MaskedState(full.masked_fill(targets, model.config.mask_token_id), full, editable, targets, kinds, seed)
