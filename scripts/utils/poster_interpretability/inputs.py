import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "POSTER_V2" / "interpretability"
RUNS = RESULTS / "runs"
PUBLICATION = RESULTS / "publication"
CONFIG = ROOT / "configs" / "poster_interpretability.json"
VALID = {"SUCCESS", "MANUAL_SUCCESS", "AUDITED"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run_path(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Run name must use ASCII letters, digits, hyphens or underscores.")
    return RUNS / name


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if fields:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)


def partition(spec):
    source = ROOT / spec["labels"]
    classes = spec["classes"]
    if source.is_file():
        rows = [line.split() for line in source.read_text().splitlines() if line.strip()]
        return {Path(name).stem: classes[int(label) - 1] for name, label in rows
                if name.startswith(spec["split"] + "_")}
    labels = {}
    for path in sorted(source.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        label = int(record["human-label"])
        if 0 <= label < len(classes):
            labels[path.stem] = classes[label]
    if not labels:
        raise ValueError(f"Missing or empty annotations: {source}")
    return labels


def discover(base, spec, conditions):
    images = {}
    for condition in conditions:
        folder = ROOT / spec["processed"] / condition / spec["split"]
        index = {}
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in sorted(folder.glob("*/*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            if path.parent.name not in spec["classes"] or path.stem in index:
                raise ValueError(f"Unknown label or duplicate ID: {path}")
            index[path.stem] = path
        if not index:
            raise ValueError(f"Empty condition: {folder}")
        images[condition] = index

    with (ROOT / spec["geometry"]).open(encoding="utf-8-sig", newline="") as stream:
        geometry = {}
        for row in csv.DictReader(stream):
            key = Path(row["image_name"]).stem
            if key in geometry or row["split"] != spec["split"]:
                raise ValueError(f"Duplicate ID or unexpected split in metadata: {key}")
            geometry[key] = row
    official = partition(spec)
    baseline = images["Baseline"]
    shared = set.intersection(*(set(index) for index in images.values()))
    disagreements = []
    pairs = {}
    for key in sorted(shared):
        paths = {condition: index[key] for condition, index in images.items()}
        row = geometry.get(key, {})
        label = baseline[key].parent.name
        if {path.parent.name for path in paths.values()} != {label} or official.get(key) != label:
            disagreements.append(key)
            continue
        if row.get("status") not in VALID or row.get("emotion_label") != label:
            continue
        pairs[key] = (label, paths, row)
    audit = {
        "base": base, "split": spec["split"], "classes": spec["classes"],
        "official_seven_classes_count": len(official), "geometry_count": len(geometry),
        "geometry_status": dict(Counter(row["status"] for row in geometry.values())),
        "common_ids": len(shared), "eligible_ids": len(pairs),
        "class_conflict_ids": disagreements, "shared_but_ineligible": sorted(shared - pairs.keys()),
        "conditions": {
            condition: {
                "n": len(index),
                "class_counts": dict(Counter(p.parent.name for p in index.values())),
                "missing_vs_baseline": sorted(set(baseline) - index.keys()),
                "extra_vs_baseline": sorted(set(index) - baseline.keys())
            } for condition, index in images.items()
        }
    }
    return pairs, audit
