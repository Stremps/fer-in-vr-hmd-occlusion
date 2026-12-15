import cv2
import numpy as np
from PIL import Image

from scripts.utils.poster_interpretability.model import PREPROCESS, predict
import torch

REGIONS = ("eyes", "lower_face", "hmd_edge", "control")
METHODS = ("blur", "uniform_local", "uniform_gray")


def dilate(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask.astype("uint8"), kernel).astype(bool)


def ellipse(shape, center, radii, angle):
    mask = np.zeros(shape, np.uint8)
    cv2.ellipse(mask, tuple(round(v) for v in center),
                tuple(max(1, round(v)) for v in radii), angle, 0, 360, 1, -1)
    return mask.astype(bool)


def build_geometry(shape, row):
    def value(key):
        number = float(row[key])
        if not np.isfinite(number):
            raise ValueError(f"Non-finite geometry: {key}")
        return number

    center = value("center_x"), value("center_y")
    size = value("hmd_width"), value("hmd_height")
    if min(size) <= 0:
        raise ValueError("Non-positive HMD dimensions")
    angle = value("hmd_angle")
    hmd = np.zeros(shape, np.uint8)
    corners = cv2.boxPoints((center, size, angle)).astype(np.int32)
    cv2.fillPoly(hmd, [corners], 1)
    hmd = hmd.astype(bool)
    if not hmd.any() or hmd.all():
        raise ValueError("Degenerate HMD mask")

    pupils, widths = [], []
    eyes = np.zeros(shape, bool)
    for side in ("left", "right"):
        pupil = value(f"pupil_{side}_x"), value(f"pupil_{side}_y")
        width = value(f"{side}_eye_width")
        pupils.append(pupil)
        widths.append(width)
        if width <= 0:
            raise ValueError("Non-positive eye width")
        if value(f"{side}_eye_occluded") == 0:
            eyes |= ellipse(shape, pupil, (0.5 * width, 0.275 * width),
                            value(f"{side}_eye_angle"))

    midpoint = np.mean(pupils, axis=0)
    interocular = np.linalg.norm(np.subtract(*pupils))
    if interocular < 3:
        raise ValueError("Insufficient interpupillary distance")
    down = np.array([-np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))])
    lower = ellipse(shape, midpoint + 0.88 * interocular * down,
                    (0.76 * interocular, 0.57 * interocular), angle)
    face = ellipse(shape, midpoint + 0.35 * interocular * down,
                   (0.98 * interocular, 1.34 * interocular), angle)
    radius = max(2, round(min(shape) * 0.02))
    edge = dilate(hmd, radius) & dilate(~hmd, radius)
    control = ~(face | hmd | edge | eyes | lower)
    raw = dict(zip(REGIONS, (eyes, lower, edge, control)))
    # Guard band for JPEG halo and synthetic textures extending beyond the real-eye ellipse.
    guard = dilate(hmd | eyes, max(4, round(max(widths) * 0.65)))
    return raw, hmd, guard


def assign_masks(images, raw, hmd):
    options, overlaps = {}, {}
    for i, a in enumerate(REGIONS):
        for b in REGIONS[i + 1:]:
            overlaps[f"{a}:{b}"] = int(np.count_nonzero(raw[a] & raw[b]))
    min_area = max(16, round(hmd.size * 0.001))
    max_area = max(min_area, round(hmd.size * 0.02))
    dark_reference = images["HMD"].astype("int16")
    for condition, rgb in images.items():
        if condition == "Baseline":
            visible = np.ones_like(hmd)
        elif condition == "HMD":
            visible = ~hmd
        else:
            diff = np.max(np.abs(rgb.astype("int16") - dark_reference), axis=2)
            restored = (diff >= 24) & (rgb.max(axis=2) >= 24)
            visible = ~hmd | restored
        options[condition] = {
            "eyes": raw["eyes"] & visible & ~raw["hmd_edge"],
            "lower_face": raw["lower_face"] & visible & ~raw["eyes"] & ~raw["hmd_edge"],
            "hmd_edge": raw["hmd_edge"],
            "control": raw["control"],
        }

    counts = [int(mask.sum()) for regions in options.values() for mask in regions.values()]
    common_area = min([max_area, *(n for n in counts if n >= min_area)])
    return options, overlaps, min_area, common_area


def centered_area(mask, area):
    # Padding is needed when a region touches the image border.
    padded = np.pad(mask.astype("uint8"), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    indices = np.flatnonzero(mask)
    if len(indices) < area:
        raise ValueError("Requested area exceeds the candidate mask")
    order = np.argsort(-distance.ravel()[indices], kind="stable")
    result = np.zeros(mask.size, bool)
    result[indices[order[:area]]] = True
    return result.reshape(mask.shape)


def interventions(rgb, mask):
    sigma = max(1.0, min(mask.shape) * 0.035)
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
    local = np.round(np.median(rgb[mask], axis=0)).astype("uint8")
    gray = np.array([127, 127, 127], dtype="uint8")
    for method, fill in zip(METHODS, (blurred[mask], local, gray)):
        changed = rgb.copy()
        changed[mask] = fill
        delta = np.abs(changed[mask].astype("int16") - rgb[mask].astype("int16"))
        yield method, changed, float(delta.mean()), int(np.any(delta > 0, axis=1).sum()), (
            sigma if method == "blur" else "/".join(map(str, fill)))


def run_perturbations(model, device, rgb, candidates, raw, minimum, area, hmd, normal,
                      target, metadata, mask_path, batch_size, deferred=None):
    pending, rows, masks = [], [], {}
    for region, candidate in candidates.items():
        eligible = int(candidate.sum())
        row = {**metadata, "target_index": target, "region": region,
               "raw_pixels": int(raw[region].sum()), "eligible_pixels": eligible,
               "logit_original": float(normal[0, target])}
        if eligible < minimum:
            rows.append({**row, "status": "insufficient_visible_area", "mask_pixels": 0})
            continue

        mask = centered_area(candidate, area)
        if mask.sum() != area or np.any(mask & ~candidate) or mask.shape != rgb.shape[:2]:
            raise ValueError(f"Invalid mask: {region}")
        if any(np.any(mask & other) for other in masks.values()):
            raise ValueError(f"Overlapping intervention masks: {region}")
        masks[region] = mask
        for method, changed, mean_delta, changed_pixels, parameter in interventions(rgb, mask):
            pending.append((PREPROCESS(Image.fromarray(changed)), {
                **row, "status": "ok" if changed_pixels else "no_pixel_change",
                "method": method, "mask_pixels": area, "mask_fraction": area / mask.size,
                "inside_hmd_geometry_pixels": int((mask & hmd).sum()),
                "changed_pixels": changed_pixels, "mean_abs_rgb_change": mean_delta,
                "sigma_px_or_fill_rgb": parameter, "mask_npz": mask_path.as_posix(),
            }))
    np.savez_compressed(mask_path, hmd_geometry=hmd, **masks)
    if deferred is not None:
        deferred.extend(pending)
    else:
        rows.extend(score_interventions(model, device, pending, batch_size))
    return rows


def score_interventions(model, device, pending, batch_size):
    rows = []
    for offset in range(0, len(pending), batch_size):
        block = pending[offset:offset + batch_size]
        tensor = torch.stack([tensor for tensor, _ in block]).to(device)
        perturbed = predict(model, tensor).cpu()
        for output, (_, row) in zip(perturbed, block):
            score = float(output[row["target_index"]])
            rows.append({**row, "logit_perturbed": score, "drop": row["logit_original"] - score,
                         "perturbed_predicted_index": int(output.argmax())})
    return rows

