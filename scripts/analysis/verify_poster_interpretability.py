import argparse
import csv
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from scripts.utils.poster_interpretability.figures import panel
from scripts.utils.poster_interpretability.inputs import ROOT, run_path, sha256, write_csv, write_json
from scripts.utils.poster_interpretability.perturbation import METHODS, REGIONS

KEY = ("base", "id", "condition")
CLASSES = ("Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral")


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return tuple(row[column] for column in KEY)


def historical_reports(output, audit):
    rows = []
    for base, info in audit.items():
        directory = ROOT / "results/POSTER_V2" / ("AffectNet" if base == "AffectNet+" else base)
        for path in sorted(directory.glob("report_*.txt")):
            condition = path.stem.removeprefix("report_")
            if condition not in info["conditions"]:
                continue
            text = path.read_text(encoding="utf-8")
            raw = text.split("Raw Confusion Matrix (Universal Order):", 1)[1]
            matrix = np.array([int(n) for n in re.findall(r"\d+", raw)]).reshape(7, 7)
            true_count, pred_count = matrix.sum(axis=1), matrix.sum(axis=0)
            diag = matrix.diagonal()
            printed_support = {m.group(1): int(m.group(2)) for m in re.finditer(
                r"^\s*(\w+)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+(\d+)\s*$", text, re.MULTILINE)
                if m.group(1) in CLASSES}
            matrix_support = dict(zip(CLASSES, map(int, true_count)))
            n = int(matrix.sum())
            rows.append({
                "source": path.relative_to(ROOT).as_posix(), "base": base, "condition": condition,
                "n_historical": n, "accuracy_pct_matrix": 100 * int(diag.sum()) / n,
                "macro_f1_matrix": float((2 * diag / np.maximum(1, true_count + pred_count)).mean()),
                "disgust_recall_pct_matrix": 100 * int(diag[2]) / int(true_count[2]),
                "matrix_support_matches_local_ids": matrix_support == info["conditions"][condition]["class_counts"],
                "printed_support_matches_matrix_labels": printed_support == matrix_support,
                "matrix_support": json.dumps(matrix_support, sort_keys=True),
            })
    write_csv(output / "historical_matrices.csv", rows)


def verify(output, redraw):
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    config = json.loads((output / "effective_config.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "pairing.json").read_text(encoding="utf-8"))
    predictions = read_rows(output / "predictions.csv")
    pred = {key(row): row for row in predictions}
    assert len(pred) == len(predictions) > 0
    cams = read_rows(output / "gradcam.csv")
    perturbations = read_rows(output / "perturbations.csv")
    diagnostics = read_rows(output / "diagnostics.csv")
    assert not any(row["step"] == "process_id" for row in diagnostics), diagnostics
    conditions = run["conditions"]
    for base, info in run["bases"].items():
        assert set(pred_key for pred_key in pred if pred_key[0] == base) == {
            (base, image_id, condition) for image_id in info["selection"] for condition in conditions}
    for row in predictions:
        base = row["base"]
        classes = config["bases"][base]["classes"]
        scores = np.array([float(row[f"logit_{i}_{class_name}"]) for i, class_name in enumerate(classes)])
        assert np.isfinite(scores).all() and len(scores) == 7
        assert classes[int(row["true_index"])] == row["true_class"]
        assert classes[int(scores.argmax())] == row["predicted_class"]
        assert scores[int(row["true_index"])] == float(row["target_logit"])
        assert row["checkpoint_sha256"] == run["bases"][base]["checkpoint_sha256"]
        assert sha256(ROOT / row["image"]) == sha256(output / row["saved_image"]) == row["image_sha256"]
        if row.get("pairing_status", "verified") == "verified":
            if row.get("pairing_method") == "exact_in_memory_rerender":
                assert not row["paired_outside_mae_rgb"] and float(row["pair_external_fraction"]) < 0.05
            else:
                assert float(row["paired_outside_mae_rgb"]) <= 12
        else:
            assert any(d["step"] == "pairing_geometry" and d["base"] == base and d["id"] == row["id"]
                       for d in diagnostics)
    scale_groups = defaultdict(list)
    numeric, true_cams = {}, {}
    for row in cams:
        assert row["target_role"] in ("true", "predicted_on_error")
        original = pred[key(row)]
        assert original.get("pairing_status", "verified") == "verified"
        index = int(row["target_index"])
        classes = config["bases"][row["base"]]["classes"]
        assert classes[index] == row["target_class"]
        assert float(row["target_logit"]) == float(original[f"logit_{index}_{classes[index]}"])
        if row["target_role"] == "true":
            assert row["target_index"] == original["true_index"]
        else:
            assert row["target_index"] == original["predicted_index"] != original["true_index"]
        if row["status"] == "failed":
            assert not row["map_npy"] and row["diagnostic"]
            continue
        cam = np.load(output / row["map_npy"], allow_pickle=False)
        shapes = {"ir_back.body1": (1, 64, 56, 56), "ir_back.body2": (1, 128, 28, 28),
                  "ir_back.body3": (1, 256, 14, 14)}
        shape = tuple(map(int, row["tensor_shape"].split("x")))
        assert shape == shapes[row["layer"]] and shape[-2:] == cam.shape
        assert np.isfinite(cam).all() and cam.min() >= 0 and np.ptp(cam) > 0
        assert row["logit_max_abs_diff"] == original["cam_logit_max_abs_diff"]
        if row["overlay_png"]:
            with Image.open(output / row["overlay_png"]) as image:
                assert image.size == (int(row["width"]), int(row["height"]))
        scale_groups[(*key(row)[:2], row["target_index"])].append((float(cam.max()), float(row["scale_max"])))
        if row["target_role"] == "true":
            numeric[key(row)] = cam
            true_cams[key(row)] = row
    for values in scale_groups.values():
        peak = max(x for x, _ in values)
        assert all(scale == peak for _, scale in values)

    mask_cache, cam_cache = {}, {}
    compared = defaultdict(dict)
    results = []
    for row in perturbations:
        original = pred[key(row)]
        assert original.get("pairing_status", "verified") == "verified"
        assert original["true_index"] == row["target_index"]
        assert original["true_class"] == row["target_class"]
        assert float(original["target_logit"]) == float(row["logit_original"])
        if row["status"] == "insufficient_visible_area":
            assert not row["logit_perturbed"] and row["mask_pixels"] == "0"
            continue
        mask_path = row["mask_npz"]
        if mask_path not in mask_cache:
            with np.load(output / mask_path, allow_pickle=False) as archive:
                masks = {region: archive[region] for region in REGIONS if region in archive}
                hmd = archive["hmd_geometry"]
            assert hmd.dtype == bool and hmd.shape == (int(row["height"]), int(row["width"]))
            assert all(mask.dtype == bool and mask.shape == hmd.shape for mask in masks.values())
            assert all(not (a & b).any() for a, b in combinations(masks.values(), 2))
            mask_cache[mask_path] = masks, hmd
        masks, hmd = mask_cache[mask_path]
        mask = masks[row["region"]]
        assert mask.sum() == int(row["mask_pixels"]) <= int(row["eligible_pixels"])
        assert int((mask & hmd).sum()) == int(row["inside_hmd_geometry_pixels"])
        assert 0 <= int(row["changed_pixels"]) <= int(row["mask_pixels"])
        assert np.isclose(float(row["drop"]), float(row["logit_original"]) - float(row["logit_perturbed"]),
                          rtol=0, atol=1e-12)
        compared[(*key(row), row["region"])][row["method"]] = float(row["drop"])
        if key(row) in numeric:
            if key(row) not in cam_cache:
                image = Image.fromarray(numeric[key(row)]).resize(mask.shape[::-1], Image.Resampling.BILINEAR)
                cam_cache[key(row)] = np.asarray(image) / float(true_cams[key(row)]["scale_max"])
            results.append({**{field: row[field] for field in (*KEY, "true_class", "region", "method", "mask_pixels")},
                            "cam_regional_mean_shared_scale": float(cam_cache[key(row)][mask].mean()),
                            "logit_drop": float(row["drop"]), "intervention_status": row["status"]})

    contrast = []
    by_id = defaultdict(dict)
    for row in predictions:
        by_id[key(row)[:2]][row["condition"]] = row
    for (base, image_id), rows in by_id.items():
        if any(row.get("pairing_status", "verified") != "verified" for row in rows.values()):
            continue
        hmd, baseline, restored = (rows[name] for name in ("HMD", "Baseline", "Real_Eyes"))
        contrast.append({"base": base, "id": image_id, "true_class": baseline["true_class"],
                         "baseline_prediction": baseline["predicted_class"], "hmd_prediction": hmd["predicted_class"],
                         "real_eyes_prediction": restored["predicted_class"],
                         "hmd_minus_baseline_logit": float(hmd["target_logit"]) - float(baseline["target_logit"]),
                         "real_eyes_minus_hmd_logit": float(restored["target_logit"]) - float(hmd["target_logit"])})
        if redraw and any(key(row) in numeric for row in rows.values()):
            images = {}
            for condition, row in rows.items():
                with Image.open(output / row["saved_image"]) as image:
                    images[condition] = np.asarray(image.convert("RGB"))
            maps = {condition: numeric[key(row)] for condition, row in rows.items() if key(row) in numeric}
            names = {condition: row["predicted_class"] for condition, row in rows.items()}
            panel(output / "figures" / base / f"{image_id}.png", base, image_id, baseline["true_class"],
                  images, maps, names, max(float(cam.max()) for cam in maps.values()),
                  baseline["layer"], Path(baseline["checkpoint"]).name)

    fills = []
    for group, drops in compared.items():
        assert set(drops) == set(METHODS)
        fills.append({**dict(zip((*KEY, "region"), group)),
                      "blur_drop": drops["blur"], "uniform_local_drop": drops["uniform_local"],
                      "uniform_gray_drop": drops["uniform_gray"],
                      "local_minus_blur": drops["uniform_local"] - drops["blur"],
                      "gray_minus_local": drops["uniform_gray"] - drops["uniform_local"]})

    ranks = []
    groups = defaultdict(list)
    for row in results:
        if row["intervention_status"] == "ok":
            groups[(*key(row), row["method"])].append(row)
    for group, rows in groups.items():
        if len(rows) < 3:
            continue
        data = [(a["cam_regional_mean_shared_scale"] - b["cam_regional_mean_shared_scale"],
                 a["logit_drop"] - b["logit_drop"]) for a, b in combinations(rows, 2)]
        products = [a * b for a, b in data if a != 0 and b != 0]
        if products:
            ranks.append({**dict(zip((*KEY, "method"), group)), "regions": len(rows),
                          "non_tied_region_pairs": len(products),
                          "concordant_pairs": sum(value > 0 for value in products),
                          "concordance": sum(value > 0 for value in products) / len(products)})

    for name, rows in (("paired_contrasts", contrast), ("fill_sensitivity", fills),
                       ("cam_by_region", results), ("cam_perturbation_agreement", ranks)):
        if rows:
            write_csv(output / f"{name}.csv", rows)
    historical_reports(output, audit)
    stats = {
        "predictions": len(predictions), "cams": dict(Counter(row["status"] for row in cams)),
        "perturbations": dict(Counter(row["status"] for row in perturbations)),
        "cam_max_abs_logit_diff": max((float(row["logit_max_abs_diff"]) for row in true_cams.values()), default=None),
        "identifiers": {base: len(info["selection"]) for base, info in run["bases"].items()},
        "verified_mask_files": len(mask_cache), "region_pairs_compared_across_fill_methods": len(compared),
        "verified": True,
    }
    write_json(output / "verification.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="Run directory name")
    parser.add_argument("--redraw", action="store_true")
    args = parser.parse_args()
    verify(run_path(args.run), args.redraw)

