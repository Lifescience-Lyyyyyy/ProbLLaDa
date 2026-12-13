"""Download and verify the pinned checkpoint without allocating model tensors."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.constants import ENDPOINT
from huggingface_hub.errors import HfHubHTTPError

from probllada.assets import MODEL_DIR, MODEL_FILES, MODEL_INDEX, MODEL_REPO, MODEL_REVISION, write_json


def sized(path, size):
    return path.is_file() and path.stat().st_size == size


def verify_checkpoint(directory, files):
    for filename, details in files.items():
        if not sized(directory / filename, details["bytes"]):
            raise ValueError(f"Missing or incomplete file: {directory / filename}")
    index = json.loads((directory / MODEL_INDEX).read_text(encoding="utf-8"))["weight_map"]
    shards = {filename for filename in files if filename.endswith(".safetensors")}
    if set(index.values()) != shards:
        raise ValueError("The checkpoint index and downloaded shard list disagree")
    for filename in sorted(shards):
        with (directory / filename).open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 2 <= length <= 100_000_000:
                raise ValueError(f"Invalid safetensors header length in {filename}")
            tensors = json.loads(stream.read(length))
        tensors.pop("__metadata__", None)
        expected = {name for name, shard in index.items() if shard == filename}
        if tensors.keys() != expected:
            raise ValueError(f"Safetensors header disagrees with index in {filename}")
        intervals = sorted(tensor["data_offsets"] for tensor in tensors.values())
        end = 0
        for start, stop in intervals:
            if start != end or stop < start:
                raise ValueError(f"Invalid tensor offsets in {filename}")
            end = stop
        if end + 8 + length != files[filename]["bytes"]:
            raise ValueError(f"Safetensors header disagrees with shard size in {filename}")
        digest = files[filename]["lfs_sha256"]
        if not digest:
            raise ValueError(f"Missing official SHA-256 for {filename}")
        sha = hashlib.sha256()
        with (directory / filename).open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                sha.update(chunk)
        if sha.hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch in {filename}; move it aside before retrying")
        print(f"Verified SHA-256: {filename}", flush=True)


def download(args):
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "model_manifest.json"
    if args.use_hf_login and ENDPOINT != "https://huggingface.co":
        raise ValueError("Authenticated downloads require the official Hugging Face endpoint")
    token = None if args.use_hf_login else False
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["repo"], manifest["revision"], set(manifest["files"])) != (
            MODEL_REPO, MODEL_REVISION, set(MODEL_FILES)
        ):
            raise ValueError(f"Pinned model differs from existing manifest: {manifest_path}")
    else:
        if args.offline or ENDPOINT != "https://huggingface.co":
            raise ValueError(f"First generate the official manifest and model metadata at {manifest_path}")
        info = HfApi().model_info(MODEL_REPO, revision=MODEL_REVISION,
                                  files_metadata=True, token=token)
        if info.sha != MODEL_REVISION:
            raise ValueError(f"Expected {MODEL_REVISION}, received {info.sha}")
        files = {
            file.rfilename: {"bytes": file.size, "lfs_sha256": file.lfs.sha256 if file.lfs else None}
            for file in info.siblings if file.rfilename in MODEL_FILES
        }
        if files.keys() != set(MODEL_FILES) or any(not item["bytes"] for item in files.values()):
            raise ValueError("Pinned Hugging Face listing lacks requested files or sizes")
        manifest = {"repo": MODEL_REPO, "revision": info.sha, "files": files,
                    "checkpoint_verified": False, "metadata_endpoint": ENDPOINT}
        write_json(manifest_path, manifest)

    files = manifest["files"]
    missing = sum(item["bytes"] for name, item in files.items() if not sized(directory / name, item["bytes"])
                  and (not args.metadata_only or not name.endswith(".safetensors")))
    available = shutil.disk_usage(directory).free
    gib = 1024 ** 3
    print(f"{MODEL_REPO}@{MODEL_REVISION}\nDestination: {directory}\n"
          f"Free: {available / gib:.1f} GiB; selected files missing: {missing / gib:.2f} GiB",
          flush=True)
    if missing and available < missing + 2 * gib:
        raise OSError("Insufficient data disk space for selected files plus 2 GiB headroom")
    if available < 50 * gib:
        print("Data disk has less than 50 GiB available for the first experiments.", flush=True)

    for name in MODEL_FILES:
        if args.metadata_only and name.endswith(".safetensors"):
            continue
        path = directory / name
        if not sized(path, files[name]["bytes"]):
            if args.offline:
                raise FileNotFoundError(f"Missing or incomplete file: {path}")
            if ENDPOINT != "https://huggingface.co" and not name.endswith(".safetensors"):
                raise ValueError(f"Mirror mode requires official small files already present: {path}")
            print(f"Downloading {name} ({files[name]['bytes']:,} bytes)", flush=True)
            hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION,
                            local_dir=directory, token=token, force_download=path.exists())
        if not sized(path, files[name]["bytes"]):
            raise ValueError(f"Unexpected byte count: {path}")
    if not args.metadata_only:
        verify_checkpoint(directory, files)
        manifest["checkpoint_verified"] = True
        if missing:
            manifest["weight_download_endpoint"] = ENDPOINT
        write_json(manifest_path, manifest)
        print(f"Verified {len(files)} files and all safetensors index entries.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=MODEL_DIR)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--use-hf-login", action="store_true")
    args = parser.parse_args()
    try:
        download(args)
    except HfHubHTTPError as exc:
        if getattr(exc.response, "status_code", None) in {401, 403}:
            raise SystemExit(
                f"Hugging Face returned HTTP {exc.response.status_code}. "
                "Check the public endpoint. If it requires login, run hf auth login "
                "on this machine, then retry with --use-hf-login."
            ) from exc
        raise


if __name__ == "__main__":
    main()
