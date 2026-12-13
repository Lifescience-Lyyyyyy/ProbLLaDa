"""Pinned public inputs and local storage paths."""

import json
import os
import tempfile
from pathlib import Path

DATA = Path(os.environ.get("PROBLLADA_DATA", "/root/autodl-tmp"))
MODELS = Path(os.environ.get("PROBLLADA_MODELS", DATA / "models"))
DATASETS = Path(os.environ.get("PROBLLADA_DATASETS", DATA / "datasets"))
LOGS = Path(os.environ.get("PROBLLADA_LOGS", DATA / "logs"))
RUNS = Path(os.environ.get("PROBLLADA_RUNS", DATA / "runs"))
UPSTREAM = Path(os.environ.get("PROBLLADA_UPSTREAM", DATA / "upstream"))

MODEL_REPO = "GSAI-ML/LLaDA-8B-Instruct"
MODEL_REVISION = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
MODEL_DIR = MODELS / "LLaDA-8B-Instruct" / MODEL_REVISION
MODEL_INDEX = "model.safetensors.index.json"
MODEL_FILES = (
    MODEL_INDEX, "config.json", "generation_config.json", "configuration_llada.py",
    "modeling_llada.py", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "README.md",
    *(f"model-{i:05d}-of-00006.safetensors" for i in range(1, 7)),
)

# Development splits. IDs are zero-based positions within these exact parquet files.
DATASET_SPECS = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
              "train", "main/train-00000-of-00001.parquet"),
    "wikitext103": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
                    "validation", "wikitext-103-v1/validation-00000-of-00001.parquet"),
}


def write_json(path, value):
    """Publish manifests atomically after serialization."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
