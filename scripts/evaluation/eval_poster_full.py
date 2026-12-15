"""Run the complete paired POSTER++ evaluation in independently verified shards."""
import argparse
from collections import Counter
from importlib.metadata import version
import os
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import cv2
import torch

from scripts.analysis.verify_poster_interpretability import verify
from scripts.evaluation.eval_poster_interpretability import git_head, process_id
from scripts.utils.poster_interpretability.inputs import CONFIG, ROOT, discover, run_path, sha256, write_csv, write_json
from scripts.utils.poster_interpretability.model import BACKBONES, configure_device, load_model

EXPECTED = {"RAF-DB": 3068, "AffectNet+": 3500}
BASE_SLUGS = {"RAF-DB": "rafdb", "AffectNet+": "affectnet"}
TABLES = ("predictions", "gradcam", "perturbations", "diagnostics")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, payload):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, payload)
    temporary.replace(path)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="full")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--shard-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--parallel-bases", action="store_true", help="Resume both datasets with two workers.")
    parser.add_argument("--base-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--base", nargs="+", choices=tuple(EXPECTED), default=list(EXPECTED),
                        help="Datasets to process in this invocation; retain both for a complete run.")
    parser.add_argument("--max-shards", type=int, help="Stop after at most this many new shards.")
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.shard_size, args.max_shards or 1) < 1:
        parser.error("Thread, batch and shard counts must be positive.")
    if args.parallel_bases and (not args.resume or set(args.base) != set(EXPECTED) or args.max_shards):
        parser.error("--parallel-bases requires --resume, both datasets, and no shard limit.")
    args.mode = "both"
    args.predicted_cam = True
    return args


def plans(config, shard_size):
    conditions = config["conditions"]
    if len(conditions) != 10 or len(set(conditions)) != 10:
        raise ValueError("Expected ten distinct conditions.")
    indices, audits, selections, shards = {}, {}, {}, []
    for base, count in EXPECTED.items():
        spec = config["bases"][base]
        pairs, audit = discover(base, spec, conditions)
        populations = [conditions_info["n"] for conditions_info in audit["conditions"].values()]
        if len(pairs) != count or any(n != count for n in populations):
            raise ValueError(f"Incomplete or ambiguous pairs for {base}: {len(pairs)} of {count}.")
        indices[base], audits[base] = pairs, audit
        anchor = spec["paper_id"]
        examples = {anchor}
        for label in spec["classes"]:
            examples.add(next(key for key, pair in pairs.items() if pair[0] == label and key != anchor))
        selections[base] = sorted(examples)
        keys = [anchor] + [key for key in pairs if key != anchor]
        for start in range(0, len(keys), shard_size):
            shards.append({"base": base, "name": f"{BASE_SLUGS[base]}_{1 + start // shard_size:04}",
                           "ids": keys[start:start + shard_size]})
    return indices, audits, selections, shards


def run_shard(path, keys, base, config, args, audit, pairs, example_ids, checkpoint_hash, model, device):
    started = time.perf_counter()
    spec = config["bases"][base]
    payloads = ([], [], [], [])
    for key in keys:
        process_id(model, device, base, key, pairs[key], "all_eligible", spec, args, config, path,
                   checkpoint_hash, *payloads, fast=True, render=key in example_ids,
                   allow_unverified_pairs=True)
    for table, rows in zip(TABLES, payloads):
        if rows:
            write_csv(path / f"{table}.csv", rows)
    summary = {
        "checkpoint_sha256": checkpoint_hash,
        "selection": dict.fromkeys(keys, "all_eligible"),
        "predictions": len(payloads[0]),
        "cam_status": dict(Counter(row["status"] for row in payloads[1])),
        "perturbation_status": dict(Counter(row["status"] for row in payloads[2])),
    }
    write_json(path / "effective_config.json", config)
    write_json(path / "pairing.json", {base: audit})
    write_json(path / "run.json", {"conditions": config["conditions"], "bases": {base: summary},
                                   "seconds": time.perf_counter() - started})
    verify(path, redraw=False)


def environment(args, device, config):
    return {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "versions": {dep: version(dep) for dep in (
            "torch", "torchvision", "numpy", "pillow", "opencv-python", "matplotlib", "timm", "thop")},
        "batch_size": args.batch_size,
        "shard_size": args.shard_size,
        "threads": args.threads,
        "project_commit": git_head(ROOT),
        "upstream_commit": git_head(ROOT / "external/POSTER_V2"),
        "checkpoints": {base: sha256(ROOT / spec["checkpoint"]) for base, spec in config["bases"].items()},
        "backbones": {name: sha256(ROOT / "external/POSTER_V2/models/pretrain" / name) for name in BACKBONES},
    }


def run(args, output):
    config = load_json(CONFIG)
    device = configure_device(args.device, args.threads, config["seed"])
    cv2.setNumThreads(1)
    metadata = environment(args, device, config)
    indices, audits, selections, shards = plans(config, args.shard_size)
    manifest = {"expected": EXPECTED, "conditions": config["conditions"], "runtime": metadata,
                "config": config, "shards": shards, "figure_ids": selections}
    manifest_path = output / "manifest.json"
    if args.resume:
        if load_json(manifest_path) != manifest:
            raise ValueError("The input roster or runtime configuration changed since the first invocation.")
    else:
        if manifest_path.exists():
            raise FileExistsError(f"Use --resume for the existing run at {output}.")
        atomic_json(manifest_path, manifest)
        atomic_json(output / "pairing.json", audits)
        atomic_json(output / "invocation.json", {"argv": [*sys.argv[1:]]})
    shard_dir = output / "shards"
    shard_dir.mkdir(exist_ok=True)
    completed = {base: 0 for base in EXPECTED}
    durations = Counter()
    todo = []
    for item in shards:
        destination = shard_dir / item["name"]
        if destination.exists():
            if not load_json(destination / "verification.json")["verified"]:
                raise ValueError(f"Unverified completed shard: {destination}.")
            completed[item["base"]] += len(item["ids"])
            durations[item["base"]] += load_json(destination / "run.json")["seconds"]
        elif item["base"] in args.base:
            todo.append(item)
    print(f"Verified IDs before this invocation: {completed}", flush=True)

    model, current = None, None
    for item in todo[:args.max_shards]:
        base, name, keys = item["base"], item["name"], item["ids"]
        if base != current:
            del model
            model = load_model(ROOT / config["bases"][base]["checkpoint"], device)
            current = base
        stage = shard_dir / (name + ".partial")
        if stage.exists():
            stage.rename(shard_dir / f"{name}.interrupted_{time.time_ns()}")
        stage.mkdir()
        run_shard(stage, keys, base, config, args, audits[base], indices[base], selections[base],
                  metadata["checkpoints"][base], model, device)
        stage.rename(shard_dir / name)
        elapsed = load_json(shard_dir / name / "run.json")["seconds"]
        completed[base] += len(keys)
        durations[base] += elapsed
        progress = {"verified_ids": completed, "expected_ids": EXPECTED, "shard_seconds": dict(durations),
                    "complete": completed == EXPECTED, "last_shard": name}
        status_name = f"progress_{BASE_SLUGS[base]}.json" if args.base_worker else "progress.json"
        atomic_json(output / status_name, progress)
        print(f"{name}: verified {completed}, took {elapsed:.1f} s", flush=True)


def publish_worker_progress(output, manifest):
    verified = Counter()
    durations = Counter()
    for entry in manifest["shards"]:
        path = output / "shards" / entry["name"]
        if (path / "verification.json").is_file():
            status = load_json(path / "verification.json")
            if not status["verified"]:
                raise ValueError(f"Unverified completed shard: {path}")
            verified[entry["base"]] += len(entry["ids"])
            durations[entry["base"]] += load_json(path / "run.json")["seconds"]
    counts = {base: verified[base] for base in EXPECTED}
    atomic_json(output / "progress.json", {"verified_ids": counts, "expected_ids": EXPECTED,
                                          "shard_seconds": dict(durations), "complete": counts == EXPECTED})
    return counts


def supervise(args, output):
    manifest = load_json(output / "manifest.json")
    command = [sys.executable, "-B", "-u", "-m", "scripts.evaluation.eval_poster_full",
               "--out", args.out, "--device", args.device, "--threads", str(args.threads),
               "--batch-size", str(args.batch_size), "--shard-size", str(args.shard_size),
               "--resume", "--base-worker", "--base"]
    env = {**os.environ, "POSTER_FULL_SUPERVISOR": str(os.getpid())}
    workers = {}
    try:
        for base in EXPECTED:
            workers[base] = subprocess.Popen([*command, base], env=env)
        while True:
            results = {base: worker.poll() for base, worker in workers.items()}
            counts = publish_worker_progress(output, manifest)
            if any(code for code in results.values() if code is not None):
                raise RuntimeError(f"A dataset worker failed: {results}. Verified IDs: {counts}")
            if all(code is not None for code in results.values()):
                if counts != EXPECTED:
                    raise RuntimeError(f"Workers exited without covering the complete roster: {counts}")
                return
            time.sleep(10)
    finally:
        for worker in workers.values():
            if worker.poll() is None:
                worker.terminate()
        for worker in workers.values():
            worker.wait()


def main():
    args = arguments()
    output = run_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "active.lock"
    if args.base_worker:
        if (len(args.base) != 1 or not args.resume or not lock.is_file() or
                lock.read_text(encoding="utf-8") != os.environ.get("POSTER_FULL_SUPERVISOR")):
            raise ValueError("A dataset worker must be started by the active full-run supervisor.")
        run(args, output)
        return
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        if args.parallel_bases:
            write_json(output / "parallel_invocation.json", {"argv": [*sys.argv[1:]]})
            supervise(args, output)
        else:
            run(args, output)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()

