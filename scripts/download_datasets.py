"""Download the pinned development parquet files and record fixed split row IDs."""

import argparse
import random

import pyarrow.parquet as parquet
from huggingface_hub import HfApi, hf_hub_download

from probllada.assets import DATASETS, DATASET_SPECS, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--use-hf-login", action="store_true")
    args = parser.parse_args()
    token = None if args.use_hf_login else False
    for name, (repo, revision, split, filename) in DATASET_SPECS.items():
        directory = DATASETS / name / revision
        path = directory / filename
        readme = directory / "README.md"
        if not args.offline:
            resolved = HfApi().dataset_info(repo, revision=revision, token=token).sha
            if resolved != revision:
                raise ValueError(f"Expected {revision}, received {resolved}")
            for asset in (filename, "README.md"):
                hf_hub_download(repo, asset, repo_type="dataset", revision=revision,
                                local_dir=directory, token=token)
        if not readme.is_file():
            raise FileNotFoundError(readme)
        data = parquet.ParquetFile(path)
        count = data.metadata.num_rows
        if name == "gsm8k":
            ids = random.Random(42).sample(range(count), 100)
        else:
            ids = [i for i, text in enumerate(data.read(columns=["text"])["text"].to_pylist())
                   if text and len(text.strip()) >= 80][:100]
        if len(ids) != 100:
            raise ValueError(f"{repo} has fewer than 100 eligible rows")
        write_json(directory / "dataset_manifest.json", {
            "dataset": repo, "revision": revision, "split": split, "parquet": filename,
            "bytes": path.stat().st_size, "split_rows": count, "development_row_ids": ids,
        })
        print(f"{repo}@{revision}: {split}, {count:,} rows, 100 fixed development IDs")


if __name__ == "__main__":
    main()
