"""Consolidate verified shards and publish the complete POSTER++ delivery."""
import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from scripts.analysis.package_poster_interpretability import SOURCES
from scripts.analysis.verify_poster_interpretability import CLASSES, historical_reports
from scripts.utils.poster_interpretability.inputs import RESULTS, ROOT, run_path, write_csv, write_json

TABLES = (
    "predictions", "gradcam", "perturbations", "diagnostics", "paired_contrasts",
    "cam_by_region", "cam_perturbation_agreement", "fill_sensitivity",
)
PATH_FIELDS = {"saved_image", "map_npy", "overlay_png", "mask_npz"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def verified_shards(run, manifest, partial):
    verified = []
    observed = set()
    counts = Counter()
    for entry in manifest["shards"]:
        path = run / "shards" / entry["name"]
        if not path.is_dir():
            continue
        status = read_json(path / "verification.json")
        base = entry["base"]
        shard_run = read_json(path / "run.json")
        ids = set(shard_run["bases"][base]["selection"])
        expected_rows = {(base, key, condition) for key in ids for condition in manifest["conditions"]}
        actual_rows = {(row["base"], row["id"], row["condition"]) for row in csv_rows(path / "predictions.csv")}
        if (not status["verified"] or set(entry["ids"]) != ids or expected_rows != actual_rows
                or status["predictions"] != len(expected_rows) or observed & actual_rows):
            raise ValueError(f"Coverage or integrity mismatch: {path}")
        observed |= actual_rows
        counts[base] += len(ids)
        verified.append((path, status))
    normalized = {base: counts[base] for base in manifest["expected"]}
    if not all(counts.values()) or not verified:
        raise ValueError("No verified shards to consolidate.")
    if not partial and normalized != manifest["expected"]:
        raise ValueError(f"Run is incomplete: {normalized}; expected {manifest['expected']}.")
    return verified, normalized


class Summary:
    def __init__(self):
        self.class_order = {label: index for index, label in enumerate(CLASSES)}
        self.matrices = defaultdict(lambda: np.zeros((7, 7), dtype=np.int64))
        self.cam = Counter()
        self.pairing = Counter()
        self.perturb = Counter()
        self.perturb_drops = defaultdict(list)
        self.contrasts = defaultdict(lambda: ([], []))
        self.agreement = defaultdict(list)
        self.diagnostics = Counter()
        self.ok_errors = 0
        self.max_logit_diff = 0.0

    def add(self, table, row):
        base = row.get("base")
        condition = row.get("condition")
        if table == "predictions":
            self.matrices[base, condition][self.class_order[row["true_class"]],
                                           self.class_order[row["predicted_class"]]] += 1
            pairing = row.get("pairing_status", "verified")
            method = row.get("pairing_method") or "outside_guard_band"
            self.pairing[base, pairing, method] += 1
            if row["correct"] == "False" and pairing == "verified":
                self.ok_errors += 1
            if row.get("cam_logit_max_abs_diff"):
                self.max_logit_diff = max(self.max_logit_diff, float(row["cam_logit_max_abs_diff"]))
        elif table == "gradcam":
            self.cam[base, row["target_role"], row["status"]] += 1
        elif table == "perturbations":
            group = (base, condition, row["region"], row["method"] or "unavailable")
            self.perturb[(*group, row["status"])] += 1
            if row["status"] == "ok":
                self.perturb_drops[group].append(float(row["drop"]))
        elif table == "paired_contrasts":
            original, restored = self.contrasts[base]
            original.append(float(row["hmd_minus_baseline_logit"]))
            restored.append(float(row["real_eyes_minus_hmd_logit"]))
        elif table == "cam_perturbation_agreement":
            self.agreement[base, row["method"]].append(float(row["concordance"]))
        elif table == "diagnostics":
            self.diagnostics[base, row["step"]] += 1


def merge_tables(run, output, shards, summary):
    output.mkdir(parents=True)
    for table in TABLES:
        sources = [(path, path / f"{table}.csv") for path, _ in shards if (path / f"{table}.csv").is_file()]
        if not sources:
            continue
        fields = {}
        for _, source in sources:
            with source.open(encoding="utf-8-sig", newline="") as stream:
                fields.update(dict.fromkeys(next(csv.reader(stream))))
        with (output / f"{table}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fields))
            writer.writeheader()
            for path, source in sources:
                prefix = path.relative_to(run)
                for row in csv_rows(source):
                    for key in PATH_FIELDS & row.keys():
                        if row[key]:
                            row[key] = (prefix / row[key]).as_posix()
                    summary.add(table, row)
                    writer.writerow(row)


def classification(summary, output):
    metrics, classes, cells = [], [], []
    for (base, condition), matrix in sorted(summary.matrices.items()):
        hits = matrix.diagonal()
        support, predicted = matrix.sum(1), matrix.sum(0)
        n = int(matrix.sum())
        f1 = 2 * hits / np.maximum(1, support + predicted)
        metrics.append({"base": base, "condition": condition, "n": n,
                        "accuracy_pct": float(100 * hits.sum() / n), "macro_f1": float(f1.mean())})
        for i, label in enumerate(CLASSES):
            classes.append({"base": base, "condition": condition, "class": label, "support": int(support[i]),
                            "recall_pct": float(100 * hits[i] / max(1, support[i])),
                            "precision_pct": float(100 * hits[i] / max(1, predicted[i])), "f1": float(f1[i])})
            for j, other in enumerate(CLASSES):
                cells.append({"base": base, "condition": condition, "true_class": label,
                              "predicted_class": other, "count": int(matrix[i, j])})
    write_csv(output / "classification_metrics.csv", metrics)
    write_csv(output / "per_class_metrics.csv", classes)
    write_csv(output / "confusion_matrices.csv", cells)
    return metrics


def interpretability(summary, output):
    write_csv(output / "gradcam_summary.csv", [
        {"base": base, "target_role": target, "status": status, "n": n}
        for (base, target, status), n in sorted(summary.cam.items())])
    write_csv(output / "pairing_summary.csv", [
        {"base": base, "status": status, "method": method, "inputs": n}
        for (base, status, method), n in sorted(summary.pairing.items())])
    write_csv(output / "perturbation_summary.csv", [
        {"base": base, "condition": condition, "region": region, "method": method, "status": status, "n": n,
         "median_logit_drop": float(np.median(values)) if values else None,
         "mean_logit_drop": float(np.mean(values)) if values else None,
         "positive_drop_count": sum(value > 0 for value in values) if values else None}
        for (base, condition, region, method, status), n in sorted(summary.perturb.items())
        for values in [summary.perturb_drops.get((base, condition, region, method), []) if status == "ok" else []]])
    write_csv(output / "paired_logit_summary.csv", [
        {"base": base, "ids": len(original), "median_hmd_minus_baseline": float(np.median(original)),
         "median_real_eyes_minus_hmd": float(np.median(restored))}
        for base, (original, restored) in sorted(summary.contrasts.items())])
    write_csv(output / "cam_perturbation_agreement_summary.csv", [
        {"base": base, "method": method, "inputs": len(values), "median_concordance": float(np.median(values))}
        for (base, method), values in sorted(summary.agreement.items())])


def report(destination, scope, summary, counts, metrics, manifest, shards):
    inputs = sum(row["n"] for row in metrics)
    verified = sum(n for (_, status, _), n in summary.pairing.items() if status == "verified")
    cam_ok = sum(n for key, n in summary.cam.items() if key[-1] == "ok")
    true_ok = sum(n for key, n in summary.cam.items() if key[-2:] == ("true", "ok"))
    perturb_ok = sum(n for key, n in summary.perturb.items() if key[-1] == "ok")
    header = "Complete POSTER++ evaluation" if scope == "complete" else "Interim POSTER++ results"
    parts = [f"# {header}", "",
             "New inference results from the existing checkpoints. The earlier article's Figure 6 remains an illustrative simulation.", "",
             "## Coverage", "", "| Dataset | Verified ID records | Requested IDs |",
             "| --- | ---: | ---: |"]
    parts += [f"| {base} | {count:,} | {manifest['expected'][base]:,} |" for base, count in counts.items()]
    parts += ["", f"Classification covered {inputs:,} inputs. Pixel or exact rerender checks verified "
              f"{verified:,} paired inputs for interpretability. There were {cam_ok:,} valid Grad-CAM grids, "
              f"including {true_ok:,} true-class grids, and {perturb_ok:,} perturbations with changed pixels.",
              f"The maximum recorded absolute instrumented-logit difference was {summary.max_logit_diff:.3g}. "
              f"The run used {manifest['runtime']['gpu'] or manifest['runtime']['device']} and "
              f"PyTorch {manifest['runtime']['versions']['torch']}.",
              "", "## Classification results", "",
              "| Dataset | Condition | Inputs | Accuracy (%) | Macro F1 |", "| --- | --- | ---: | ---: | ---: |"]
    parts += [f"| {r['base']} | {r['condition']} | {r['n']:,} | {r['accuracy_pct']:.2f} | {r['macro_f1']:.4f} |"
              for r in metrics]
    parts += ["", "### Core comparisons", ""]
    lookup = {(row["base"], row["condition"]): row["accuracy_pct"] for row in metrics}
    for base in counts:
        if all((base, name) in lookup for name in ("Baseline", "HMD", "Real_Eyes")):
            baseline, hmd, eyes = (lookup[base, name] for name in ("Baseline", "HMD", "Real_Eyes"))
            parts.append(f"- {base}: HMD changed accuracy by {hmd - baseline:+.2f} percentage points "
                         f"from Baseline; Real_Eyes changed accuracy by {eyes - hmd:+.2f} points from HMD.")
    if ("RAF-DB", "Baseline") in summary.matrices and counts["RAF-DB"]:
        disgust = summary.class_order["Disgust"]
        recalls = {
            condition: 100 * matrix[disgust, disgust] / matrix[disgust].sum()
            for (base, condition), matrix in summary.matrices.items()
            if base == "RAF-DB" and condition in ("Baseline", "HMD", "Real_Eyes") and matrix[disgust].sum()
        }
        if len(recalls) == 3:
            parts.append(f"- RAF-DB Disgust recall: {recalls['Baseline']:.2f}% in Baseline, "
                         f"{recalls['HMD']:.2f}% in HMD and {recalls['Real_Eyes']:.2f}% in Real_Eyes.")
    parts += ["", "## Interpretability", "",
              "The true class was held fixed for Grad-CAM and all perturbations. The map was computed "
              "before IR50 feature fusion and describes spatial contributions to the final class score. "
              "Altered input pixels affected the complete model.", ""]
    for base, (hmd, real) in sorted(summary.contrasts.items()):
        parts.append(f"- {base}: median true-class logit change was {np.median(hmd):+.3f} from Baseline to HMD "
                     f"and {np.median(real):+.3f} from HMD to Real_Eyes across {len(hmd):,} verified IDs.")
    parts += ["", "| Dataset | HMD region | Blur | Local RGB median | Fixed gray |",
              "| --- | --- | ---: | ---: | ---: |"]
    for base in counts:
        for region in ("lower_face", "hmd_edge", "control"):
            samples = [summary.perturb_drops.get((base, "HMD", region, method), []) for method in
                       ("blur", "uniform_local", "uniform_gray")]
            numbers = [f"{np.median(values):+.3f}" if values else "—" for values in samples]
            parts.append(f"| {base} | {region} | " + " | ".join(numbers) + " |")
    parts += ["", "The table reports median logit drop. Positive values indicate a lower score after perturbation. "
              "Control and region masks were equal-area within each eligible ID. The fill can introduce its own "
              "boundary or change contrast, so the results remain intervention-specific.", "",
              "## Diagnostics", ""]
    parts += [f"- {base}, {status} pairing with {method}: {n:,} inputs."
              for (base, status, method), n in sorted(summary.pairing.items())]
    status_counts = Counter()
    for key, n in summary.perturb.items():
        status_counts[key[-1]] += n
    parts += [f"- Perturbations with status `{status}`: {n:,}."
              for status, n in sorted(status_counts.items()) if status != "ok"]
    parts += [f"- {base}, {stage}: {n:,} diagnostic entries."
              for (base, stage), n in sorted(summary.diagnostics.items())]
    parts += ["", f"Verified shards: {len(shards)}. Raw maps, masks, copied inputs and individual intervention rows "
              "are retained locally in the ignored results tree. Relative artifact paths in the merged tables "
              "start at the full run root. The historical comparison is listed separately in `historical_matrices.csv`.",
              "", "No historical per-image predictions or original per-variant alpha masks were available. "
              "Regional findings remain descriptive and do not isolate a causal contribution of the ViT.", ""]
    destination.write_text("\n".join(parts), encoding="utf-8")
    return {"scope": scope, "ids": counts, "inputs": inputs, "paired_inputs": verified,
            "valid_true_cams": true_ok, "valid_maps": cam_ok, "valid_perturbations": perturb_ok,
            "max_logit_diff": summary.max_logit_diff, "shards": len(shards)}


def make_delivery(run, folder, manifest):
    filename = "poster_interpretability_full.zip"
    destination = folder / filename
    compact = {"classification_metrics", "per_class_metrics", "confusion_matrices", "historical_matrices",
               "gradcam_summary", "perturbation_summary", "paired_logit_summary",
               "cam_perturbation_agreement_summary", "pairing_summary"}
    files = set(SOURCES) | {Path(__file__), ROOT / "scripts/evaluation/eval_poster_full.py",
                            ROOT / "scripts/utils/poster_interpretability/render_check.py"}
    files.update(folder / "tables" / f"{name}.csv" for name in compact
                 if (folder / "tables" / f"{name}.csv").exists())
    files.update([folder / "report.md", folder / "summary.json", run / "manifest.json", run / "pairing.json",
                  run / "invocation.json", run / "progress.json"])
    parallel = run / "parallel_invocation.json"
    if parallel.is_file():
        files.add(parallel)
    for shard in manifest["shards"]:
        base = shard["base"]
        for key in set(shard["ids"]) & set(manifest["figure_ids"][base]):
            anchor = run / "shards" / shard["name"]
            panel = anchor / "figures" / base / f"{key}.png"
            if panel.is_file():
                files.add(panel)
            if key == manifest["config"]["bases"][base]["paper_id"]:
                files.update((anchor / "samples" / base / key).glob("*/cam_true_*.npy"))
    with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise ValueError("The delivery ZIP failed its checksum.")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="full")
    parser.add_argument("--wait", action="store_true", help="Wait for the full-run worker to finish.")
    parser.add_argument("--partial", action="store_true", help="Generate a clearly labeled interim report.")
    args = parser.parse_args()
    run = run_path(args.run)
    manifest = read_json(run / "manifest.json")
    if args.wait:
        if args.partial:
            parser.error("--wait and --partial cannot be combined.")
        while (run / "active.lock").exists():
            time.sleep(15)
    shards, counts = verified_shards(run, manifest, args.partial)
    scope = "interim" if args.partial else "complete"
    target = run / scope
    if target.exists():
        raise FileExistsError(f"Publication already exists: {target}")
    staging = run / (scope + ".partial")
    staging.mkdir()
    tables = staging / "tables"
    summary = Summary()
    merge_tables(run, tables, shards, summary)
    metrics = classification(summary, tables)
    if not args.partial and any(row["n"] != manifest["expected"][row["base"]] for row in metrics):
        raise ValueError("A pooled condition count differs from the verified dataset population.")
    verified_inputs = sum(count for (_, status, _), count in summary.pairing.items() if status == "verified")
    true_attempts = sum(count for (_, role, _), count in summary.cam.items() if role == "true")
    alternate_attempts = sum(count for (_, role, _), count in summary.cam.items() if role == "predicted_on_error")
    if true_attempts != verified_inputs or alternate_attempts != summary.ok_errors:
        raise ValueError("Some verified image conditions lack the expected Grad-CAM record.")
    if not args.partial and len(metrics) != len(manifest["expected"]) * len(manifest["conditions"]):
        raise ValueError("Missing dataset/condition rows in the consolidated metrics.")
    interpretability(summary, tables)
    historical_reports(tables, read_json(run / "pairing.json"))
    write_json(staging / "summary.json", report(staging / "report.md", scope, summary, counts, metrics, manifest, shards))
    staging.rename(target)
    if not args.partial:
        package = make_delivery(run, target, manifest)
        delivery = RESULTS / "poster_interpretability_delivery.zip"
        previous = RESULTS / "archive" / "sample_delivery_before_full.zip"
        if delivery.exists() and not previous.exists():
            previous.parent.mkdir(exist_ok=True)
            shutil.copy2(delivery, previous)
        temporary = delivery.with_suffix(".tmp")
        shutil.copy2(package, temporary)
        temporary.replace(delivery)
    print(target, read_json(target / "summary.json"), flush=True)


if __name__ == "__main__":
    main()

