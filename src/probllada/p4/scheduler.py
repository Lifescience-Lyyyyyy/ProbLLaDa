"""Local, serial experiment execution on the persistent data disk."""

import contextlib
import fcntl
import hashlib
import json
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

from probllada.assets import write_json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Cache:
    """Small derived values only. Keys include experiment identity and exact probe inputs."""
    def __init__(self, root, namespace):
        self.root = Path(root)
        self.namespace = namespace

    def _path(self, key):
        return self.root / (digest([self.namespace, key]) + ".json")

    def get(self, key):
        path = self._path(key)
        return read(path) if path.is_file() else None

    def put(self, key, value):
        write_json(self._path(key), value)


@contextlib.contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".scheduler.lock").open("a", encoding="utf-8") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another P4 runner owns the persistent budget and GPU lease") from exc
        yield


class Run:
    def __init__(self, root, setting, max_hours, resume, retry_failed=False):
        if not 0 < max_hours <= 8:
            raise ValueError("P4 cumulative budget must be > 0 and <= 8 hours")
        self.root = root
        self.identity = digest(setting)
        runs = sorted(root.glob("p4-*/config.json"))
        matches = [path.parent for path in runs if read(path)["hash"] == self.identity]
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.path = matches[-1] if resume and matches else root / f"p4-{now}-{self.identity[:8]}"
        self.path.mkdir(parents=True, exist_ok=True)
        for name in ("samples", "failures", "results/p4"):
            (self.path / name).mkdir(parents=True, exist_ok=True)
        self.results = self.path / "results/p4"
        self.status = self.results / "status.json"
        if not (self.path / "config.json").exists():
            write_json(self.path / "config.json", {"hash": self.identity, **setting})
        self.prior = 0.
        self.used = 0.
        self.limit = max_hours * 3600.
        for path in root.glob("p4-*/results/p4/status.json"):
            info = read(path)
            elapsed = info["elapsed_seconds"] + info.get("uncheckpointed_reservation_seconds", 0.)
            if path == self.status:
                self.used = elapsed
            else:
                self.prior += elapsed
        self.begin = time.monotonic()
        self.deadline = self.begin + max(0., self.limit - self.prior - self.used)
        self.retry_failed = retry_failed
        self.stopping = False
        self.hard_failure = False
        self.inflight_start = None

    def elapsed(self):
        return self.used + (time.monotonic() - self.begin)

    def update(self, phase, *, job=None, reserve=0., total=0):
        elapsed = self.elapsed()
        if self.inflight_start is not None:
            elapsed = self.inflight_start
        state = {"run_id": self.path.name, "state": phase, "config_hash": self.identity,
                 "completed": len(list((self.path / "samples").glob("*.json"))),
                 "failed": sum(not (self.path / "samples" / path.name).exists()
                               for path in (self.path / "failures").glob("*.json")),
                 "total": total, "active_job": job, "elapsed_seconds": elapsed,
                 "uncheckpointed_reservation_seconds": reserve}
        write_json(self.status, state)
        write_json(self.results / "budget.json", {
            "scope": "P4 cumulative recorded run wall seconds on this disk",
            "previous_runs_seconds": self.prior, "this_run_seconds": elapsed,
            "max_hours": self.limit / 3600, "uncheckpointed_reservation_seconds": reserve,
        })

    def pending(self, jobs):
        for job in jobs:
            if self.stopping or time.monotonic() >= self.deadline:
                break
            key = job["key"]
            if (self.path / "samples" / f"{key}.json").exists():
                continue
            if not self.retry_failed and (self.path / "failures" / f"{key}.json").exists():
                continue
            yield job

    @contextlib.contextmanager
    def signals(self):
        def stop(*_):
            self.stopping = True
        previous = [(kind, signal.signal(kind, stop)) for kind in (signal.SIGINT, signal.SIGTERM)]
        try:
            yield
        finally:
            for kind, handler in previous:
                signal.signal(kind, handler)

    def terminal_state(self, jobs):
        if self.hard_failure:
            return "failed"
        done = sum((self.path / "samples" / f"{j['key']}.json").exists() for j in jobs)
        if done == len(jobs):
            return "completed"
        errors = sum((self.path / "failures" / f"{j['key']}.json").exists()
                     and not (self.path / "samples" / f"{j['key']}.json").exists() for j in jobs)
        if errors + done == len(jobs):
            return "completed_with_failures"
        return "budget_exhausted" if time.monotonic() >= self.deadline else "interrupted"
