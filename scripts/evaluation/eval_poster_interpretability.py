import argparse
from collections import Counter
import json
from pathlib import Path, PureWindowsPath
import platform
import random
import shutil
import subprocess
import sys
import time
from importlib.metadata import version

import cv2
import numpy as np
from PIL import Image
import torch

from scripts.utils.poster_interpretability.figures import overlay, panel
from scripts.utils.poster_interpretability.inputs import CONFIG, ROOT, discover, run_path, sha256, write_csv, write_json
from scripts.utils.poster_interpretability.model import BACKBONES, LAYERS, MEAN, STD, PREPROCESS, configure_device, gradcam, gradcam_batch, load_model, predict
from scripts.utils.poster_interpretability.perturbation import assign_masks, build_geometry, run_perturbations, score_interventions
from scripts.utils.poster_interpretability.render_check import confirm_complete_render


def parse_args():
    parser = argparse.ArgumentParser(description="Paired Grad-CAM and regional perturbations for POSTER++")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", required=True, help="New run name within the ignored results directory")
    parser.add_argument("--base", nargs="+", choices=["RAF-DB", "AffectNet+"])
    parser.add_argument("--conditions", choices=["core", "all"], default="all")
    parser.add_argument("--mode", choices=["audit", "cam", "perturb", "both"], default="both")
    parser.add_argument("--selection", choices=["paper", "stratified", "all"], default="stratified")
    parser.add_argument("--per-stratum", type=int, default=1)
    parser.add_argument("--probe-per-class", type=int, default=12)
    parser.add_argument("--layer", choices=LAYERS)
    parser.add_argument("--predicted-cam", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if min(args.per_stratum, args.probe_per_class, args.threads, args.batch_size) < 1:
        parser.error("Counts and batch size must be positive")
    try:
        run_path(args.out)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def select(model, device, pairs, spec, args, seed):
    paper_id = spec["paper_id"]
    if args.selection == "paper":
        if paper_id not in pairs:
            raise ValueError(f"Article example is outside the validated ID intersection: {paper_id}")
        return {paper_id: "figure6_anchor"}, []
    if args.selection == "all":
        return dict.fromkeys(pairs, "all_eligible"), []

    randomizer = random.Random(seed)
    probes = []
    for label in spec["classes"]:
        ids = sorted(key for key, pair in pairs.items() if pair[0] == label and key != paper_id)
        randomizer.shuffle(ids)
        probes.extend(ids[:args.probe_per_class])
    selected = {paper_id: "figure6_anchor"} if paper_id in pairs else {}
    counts = Counter()
    records = []
    for offset in range(0, len(probes), args.batch_size):
        keys = probes[offset:offset + args.batch_size]
        batch = torch.stack([PREPROCESS(read_rgb(pairs[key][1]["HMD"])) for key in keys]).to(device)
        predictions = predict(model, batch).argmax(1).tolist()
        for key, index in zip(keys, predictions):
            label = pairs[key][0]
            predicted = spec["classes"][index]
            stratum = label + ("_hmd_correct" if label == predicted else "_hmd_error")
            chosen = counts[stratum] < args.per_stratum
            records.append({"id": key, "true_class": label, "hmd_predicted": predicted,
                            "stratum": stratum, "selected": chosen})
            if chosen:
                selected[key] = stratum
                counts[stratum] += 1
    return selected, records


def verify_pixels(images, original_path, guard, hmd):
    baseline = images["Baseline"]
    if any(rgb.shape != baseline.shape for rgb in images.values()):
        raise ValueError("Image dimensions differ across conditions")
    original = np.asarray(read_rgb(original_path))
    if original.shape != baseline.shape:
        raise ValueError(f"Baseline and source image dimensions differ: {original_path}")
    source_mae = float(np.abs(original.astype("int16") - baseline).mean())
    if source_mae > 12:
        raise ValueError(f"Baseline differs from the source image: MAE={source_mae:.2f}")
    outside = ~guard
    if outside.mean() < 0.05:
        raise ValueError("Too few pixels outside the rendered area to validate pairing")
    errors = {condition: float(np.abs(rgb[outside].astype("int16") - baseline[outside]).mean())
              for condition, rgb in images.items()}
    if max(errors.values()) > 12:
        raise ValueError(f"Variant differs outside the rendered area: MAE={errors}")
    dark = float((images["HMD"][hmd].max(axis=1) <= 24).mean())
    if dark < 0.80:
        raise ValueError(f"Observed HMD differs from reconstructed geometry: dark fraction={dark:.3f}")
    return errors, source_mae, dark, float(outside.mean())


def process_id(model, device, base, key, pair, reason, spec, args, config, output, checkpoint_hash,
               predictions, cam_rows, interventions, diagnostics, *, fast=False, render=True, allow_unverified_pairs=False):
    label, paths, row = pair
    classes = spec["classes"]
    target = classes.index(label)
    pil = {condition: read_rgb(path) for condition, path in paths.items()}
    images = {condition: np.asarray(image) for condition, image in pil.items()}
    source_parts = PureWindowsPath(row["image_path"]).parts
    dataset_start = next((i for i, part in enumerate(source_parts) if part.lower() == "dataset"), -1)
    if dataset_start < 0:
        raise ValueError(f"Metadata source has no dataset/ path: {row['image_path']}")
    original_path = ROOT.joinpath(*source_parts[dataset_start:]).resolve()
    if not original_path.is_relative_to(ROOT / "dataset") or original_path.stem not in (key, key + "_aligned"):
        raise ValueError(f"Source does not match ID {key}: {original_path}")
    root = output / "samples" / base / key
    root.mkdir(parents=True)
    pairing_status = "verified"
    pairing_method = "outside_guard_band"
    geometry = {"source": spec["geometry"], "row": row}
    try:
        raw, hmd, guard = build_geometry(images["Baseline"].shape[:2], row)
        if allow_unverified_pairs and (~guard).mean() < 0.05:
            confirm_complete_render(original_path, paths, images, row, classes)
            pairing_method = "exact_in_memory_rerender"
            mae = dict.fromkeys(pil)
            source_mae = float(np.abs(np.asarray(read_rgb(original_path)).astype("int16") -
                                      images["Baseline"]).mean())
            dark = float((images["HMD"][hmd].max(axis=1) <= 24).mean())
            outside = float((~guard).mean())
        else:
            mae, source_mae, dark, outside = verify_pixels(images, original_path, guard, hmd)
        options, overlaps, minimum, area = assign_masks(images, raw, hmd)
        geometry.update(raw_overlap_pixels=overlaps, minimum_eligible_pixels=minimum, area_matched_pixels=area)
    except (ValueError, OSError, cv2.error) as exc:
        if not allow_unverified_pairs:
            raise
        pairing_status = "unverified_geometry"
        mae = dict.fromkeys(pil)
        source_mae = dark = outside = None
        diagnostics.append({"base": base, "id": key, "step": "pairing_geometry", "message": str(exc)})
        geometry.update(diagnostic=str(exc))
    write_json(root / "geometry.json", {**geometry, "pairing_method": pairing_method})
    run_cam = pairing_status == "verified" and args.mode in ("cam", "both")
    run_perturb = pairing_status == "verified" and args.mode in ("perturb", "both")
    observed = {}
    batch_results, batch_normal, deferred = {}, {}, [] if fast else None
    if fast:
        names = list(pil)
        batch = torch.stack([PREPROCESS(pil[name]) for name in names]).to(device)
        normal_all = predict(model, batch)
        if run_cam:
            try:
                batch_results = dict(zip(names, gradcam_batch(model, batch, normal_all, config["layer"],
                                                              target, args.predicted_cam,
                                                              config["atol"], config["rtol"])))
            except (ValueError, RuntimeError, AssertionError):
                # Retry each condition individually to retain a per-condition diagnosis.
                batch_results = {}
        batch_normal = dict(zip(names, normal_all.cpu().split(1)))
    true_maps, extra_maps = {}, {}
    for condition, image in pil.items():
        rgb = images[condition]
        folder = root / condition
        folder.mkdir()
        source_path = paths[condition]
        saved_path = folder / ("input" + source_path.suffix.lower())
        shutil.copyfile(source_path, saved_path)
        tensor = None if condition in batch_results else PREPROCESS(image).unsqueeze(0).to(device)
        normal = batch_normal[condition] if fast else predict(model, tensor)
        if fast and condition not in batch_results and run_cam:
            normal = predict(model, tensor)
        pred = int(normal.argmax())
        observed[condition] = classes[pred]
        metadata = {
            "base": base, "split": spec["split"], "id": key, "selection": reason, "condition": condition,
            "image": source_path.relative_to(ROOT).as_posix(), "image_sha256": sha256(saved_path),
            "saved_image": saved_path.relative_to(output).as_posix(),
            "source_image": original_path.relative_to(ROOT).as_posix(),
            "geometry_csv": spec["geometry"],
            "checkpoint": spec["checkpoint"], "checkpoint_sha256": checkpoint_hash,
            "layer": config["layer"], "true_index": target, "true_class": label,
            "predicted_index": pred, "predicted_class": classes[pred],
            "correct": pred == target, "pairing_status": pairing_status, "pairing_method": pairing_method, "paired_outside_mae_rgb": mae[condition],
            "baseline_source_mae_rgb": source_mae, "hmd_dark_fraction": dark,
            "pair_external_fraction": outside, "height": rgb.shape[0], "width": rgb.shape[1],
        }
        prediction = {**metadata, "target_logit": float(normal[0, target])}
        prediction.update({f"logit_{i}_{name}": float(normal[0, i]) for i, name in enumerate(classes)})
        predictions.append(prediction)

        if run_cam:
            targets = [target]
            if args.predicted_cam and pred != target:
                targets.append(pred)
            try:
                if condition in batch_results:
                    maps, errors, shape, max_diff = batch_results[condition]
                else:
                    maps, errors, shape, max_diff = gradcam(model, tensor, normal, config["layer"], targets,
                                                            config["atol"], config["rtol"])
                prediction.update(cam_logit_max_abs_diff=max_diff, activation_shape="x".join(map(str, shape)))
            except (ValueError, RuntimeError, AssertionError) as exc:
                maps, errors = {}, dict.fromkeys(targets, str(exc))
            for index in targets:
                role = "true" if index == target else "predicted_on_error"
                entry = {**metadata, "target_role": role, "target_index": index, "target_class": classes[index],
                         "target_logit": float(normal[0, index])}
                if index in errors:
                    diagnostics.append({**entry, "step": "gradcam", "message": errors[index]})
                    cam_rows.append({**entry, "status": "failed", "diagnostic": errors[index]})
                    continue
                cam = maps[index]
                prefix = folder / f"cam_{role}_{classes[index]}"
                np.save(prefix.with_suffix(".npy"), cam, allow_pickle=False)
                entry.update(status="ok", tensor_shape=prediction["activation_shape"],
                             logit_max_abs_diff=max_diff, raw_max=float(cam.max()), raw_mean=float(cam.mean()),
                             map_npy=prefix.with_suffix(".npy").relative_to(output).as_posix())
                cam_rows.append(entry)
                if index == target:
                    true_maps[condition] = cam
                extra_maps[(condition, index)] = (cam, entry, prefix)

        if run_perturb:
            mask_path = folder / "masks.npz"
            results = run_perturbations(model, device, rgb, options[condition], raw, minimum, area, hmd,
                                        normal, target, metadata, mask_path, args.batch_size, deferred=deferred)
            for result in results:
                if "mask_npz" in result:
                    result["mask_npz"] = mask_path.relative_to(output).as_posix()
                result["target_class"] = label
            interventions.extend(results)

    if deferred:
        for row in score_interventions(model, device, deferred, args.batch_size):
            row["mask_npz"] = Path(row["mask_npz"]).relative_to(output).as_posix()
            row["target_class"] = label
            interventions.append(row)

    scale = {}
    for (_, index), (cam, _, _) in extra_maps.items():
        scale[index] = max(scale.get(index, 0), float(cam.max()))
    for (condition, index), (cam, entry, prefix) in extra_maps.items():
        png = prefix.with_suffix(".png")
        entry.update(scale_min=0.0, scale_max=scale[index], overlay_png="")
        if render:
            Image.fromarray(overlay(images[condition], cam, scale[index])).save(png)
            entry["overlay_png"] = png.relative_to(output).as_posix()

    if render and true_maps:
        figure_folder = output / "figures" / base
        figure_folder.mkdir(parents=True, exist_ok=True)
        panel(figure_folder / f"{key}.png", base, key, label, images, true_maps, observed, scale[target],
              config["layer"], Path(spec["checkpoint"]).name)


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def main():
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["layer"] = args.layer or config["layer"]
    if config["layer"] not in LAYERS:
        raise ValueError("Choose a spatial pre-fusion IR50 layer")
    conditions = config["conditions"][:3] if args.conditions == "core" else config["conditions"]
    bases = args.base or list(config["bases"])
    output = run_path(args.out)
    output.mkdir(parents=True)
    started = time.perf_counter()
    write_json(output / "effective_config.json", config)
    indices, audits, summaries = {}, {}, {}
    for base in bases:
        indices[base], audits[base] = discover(base, config["bases"][base], conditions)
    write_json(output / "pairing.json", audits)
    if args.mode == "audit":
        print({base: audit["eligible_ids"] for base, audit in audits.items()})
        return 0

    device = configure_device(args.device, args.threads, config["seed"])
    cv2.setNumThreads(1)
    predictions, cam_rows, interventions, diagnostics, records = [], [], [], [], []
    for base in bases:
        spec = config["bases"][base]
        checkpoint = ROOT / spec["checkpoint"]
        checkpoint_hash = sha256(checkpoint)
        model = load_model(checkpoint, device)
        selected, probes = select(model, device, indices[base], spec, args, config["seed"])
        records.extend({"base": base, **row} for row in probes)
        print(f"{base} | {len(selected)} IDs | {len(conditions)} conditions | {device}", flush=True)
        for key, reason in selected.items():
            try:
                process_id(model, device, base, key, indices[base][key], reason, spec, args, config, output,
                           checkpoint_hash, predictions, cam_rows, interventions, diagnostics)
            except (OSError, ValueError, RuntimeError, AssertionError) as exc:
                diagnostics.append({"base": base, "id": key, "step": "process_id", "message": str(exc)})
                print(f"  {key}: {exc}", file=sys.stderr, flush=True)
        summaries[base] = {"checkpoint_sha256": checkpoint_hash,
                           "selection": selected, "probes": len(probes),
                           "predictions": sum(row["base"] == base for row in predictions),
                           "cam_status": dict(Counter(row["status"] for row in cam_rows if row["base"] == base)),
                           "perturbation_status": dict(Counter(row["status"] for row in interventions if row["base"] == base))}
        del model

    for name, data in (("predictions", predictions), ("gradcam", cam_rows), ("perturbations", interventions),
                       ("screening", records), ("diagnostics", diagnostics)):
        if data:
            write_csv(output / f"{name}.csv", data)
    kwargs = vars(args).copy()
    config_path = args.config.resolve()
    kwargs["config"] = config_path.relative_to(ROOT).as_posix() if config_path.is_relative_to(ROOT) else str(config_path)
    write_json(output / "run.json", {
        "argv": [Path(sys.argv[0]).name, *sys.argv[1:]], "options": kwargs, "device": str(device),
        "seconds": time.perf_counter() - started, "conditions": conditions, "bases": summaries,
        "diagnostics": len(diagnostics), "python": platform.python_version(),
        "package_versions": {name: version(name) for name in
                             ("torch", "torchvision", "numpy", "pillow", "opencv-python", "matplotlib", "timm", "thop")},
        "project_commit": git_head(ROOT), "upstream_commit": git_head(ROOT / "external/POSTER_V2"),
        "backbone_sha256": {name: sha256(ROOT / "external/POSTER_V2/models/pretrain" / name) for name in BACKBONES},
        "preprocess": {"size": [224, 224], "colors": "RGB", "resize": "PIL bilinear", "mean": MEAN, "std": STD},
    })
    print(f"Output: {output} | diagnostics: {len(diagnostics)}", flush=True)
    return int(any(row["step"] == "process_id" for row in diagnostics))


if __name__ == "__main__":
    raise SystemExit(main())

