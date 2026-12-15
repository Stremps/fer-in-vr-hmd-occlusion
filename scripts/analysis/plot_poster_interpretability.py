"""Render publication figures from the verified POSTER++ maps already on disk."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as fx
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image

from scripts.utils.poster_interpretability.inputs import PUBLICATION, run_path
BASES = ("RAF-DB", "AffectNet+")
CONDITIONS = {
    "Baseline": "Baseline", "HMD": "HMD", "Real_Eyes": "Real eyes",
    "VR_Eyes_Surprise": "Synthetic eyes\n(surprise texture)",
}
EMOTIONS = {
    "Surprise": "Surprise", "Fear": "Fear", "Disgust": "Disgust",
    "Happiness": "Happiness", "Sadness": "Sadness", "Anger": "Anger", "Neutral": "Neutral",
}
ANCHORS = {"RAF-DB": "test_0017", "AffectNet+": "646"}
DIFFS = (
    ("HMD", "Baseline", "HMD − Baseline"),
    ("Real_Eyes", "HMD", "Real eyes − HMD"),
)
INK = "#172231"
MUTED = "#4b5b6c"
SEQ = matplotlib.colormaps["magma"]
DIV = matplotlib.colormaps["PuOr_r"]
LANDMARK_TARGET = np.array([[48, 60], [112, 60]], dtype=np.float64)
CANVAS = 160


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Run:
    def __init__(self, folder):
        self.folder = folder
        check = json.loads((folder / "verification.json").read_text(encoding="utf-8"))
        if not check["verified"]:
            raise ValueError("The run must pass protocol verification.")
        self.run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        rows = read_csv(folder / "predictions.csv")
        self.predictions = {(row["base"], row["id"], row["condition"]): row for row in rows}
        rows = read_csv(folder / "gradcam.csv")
        self.cams = {(row["base"], row["id"], row["condition"]): row for row in rows
                     if row["status"] == "ok" and row["target_role"] == "true"}

    def image(self, key):
        with Image.open(self.folder / self.predictions[key]["saved_image"]) as image:
            return np.array(image.convert("RGB"))

    def map(self, key):
        row = self.cams[key]
        grid = np.load(self.folder / row["map_npy"], allow_pickle=False)
        if row["layer"] != "ir_back.body3" or grid.shape != (14, 14) or not np.isfinite(grid).all():
            raise ValueError(f"Incompatible map for the figure: {key}")
        scale = float(row["scale_max"])
        if not scale > 0 or grid.min() < 0 or grid.max() > scale:
            raise ValueError(f"Invalid scale: {key}")
        return grid / scale

    def pair(self, base, image_id, first, second):
        first_key, second_key = (base, image_id, first), (base, image_id, second)
        a, b = self.cams[first_key], self.cams[second_key]
        for field in ("checkpoint_sha256", "layer", "target_index", "scale_max", "width", "height"):
            if a[field] != b[field]:
                raise ValueError(f"Pairing mismatch in {field}: {first_key}, {second_key}")
        return self.map(first_key) - self.map(second_key)

    def landmarks(self, base, image_id):
        path = self.folder / "samples" / base / image_id / "geometry.json"
        row = json.loads(path.read_text(encoding="utf-8"))["row"]
        points = [[float(row[f"pupil_{side}_x"]), float(row[f"pupil_{side}_y"])] for side in ("left", "right")]
        return np.array(sorted(points), dtype=np.float64)

    def mask(self, base, image_id):
        path = self.folder / "samples" / base / image_id / "HMD" / "masks.npz"
        with np.load(path, allow_pickle=False) as archive:
            return archive["hmd_geometry"]


def decimal(value, digits=2, explicit=False):
    text = format(value, f"{'+' if explicit else ''}.{digits}f")
    return text.replace("-", "−")


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255


def resize(grid, shape):
    image = Image.fromarray(grid.astype(np.float32))
    return np.asarray(image.resize(shape[::-1], Image.Resampling.BILINEAR))


def blend(background, values, limit, signed=False, support=None):
    if signed:
        cmap = DIV
        scaled = np.clip(values / limit, -1, 1)
        color = cmap((scaled + 1) * 0.5)[..., :3]
        alpha = np.abs(scaled) * 0.94
    else:
        scaled = np.clip(values / limit, 0, 1)
        color = SEQ(scaled)[..., :3]
        alpha = scaled * 0.96
    if support is not None:
        alpha = alpha * support
    rgb = np.repeat(background[..., None], 3, axis=-1) if background.ndim == 2 else background
    return np.clip(rgb * (1 - alpha[..., None]) + color * alpha[..., None], 0, 1)


def heading(fig, title, subtitle):
    fig.text(0.028, 0.974, title, weight="bold", size=13, color=INK, va="top")
    fig.text(0.028, 0.921, subtitle, size=8.2, color=MUTED, va="top")


def export(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(output / f"{name}.pdf", dpi=300, facecolor="white")
    plt.close(fig)


def colorbar(fig, rect, norm, cmap, ticks, digits):
    cax = fig.add_axes(rect)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                       orientation="horizontal", ticks=ticks,
                       format=FuncFormatter(lambda value, _: decimal(value, digits)))
    bar.ax.tick_params(labelsize=7, length=2, pad=2, colors=INK)
    bar.outline.set_visible(False)


def margins(row):
    target = row["true_index"]
    rival = max(float(value) for name, value in row.items()
                if name.startswith("logit_") and name.split("_")[1] != target and value)
    return float(row["target_logit"]) - rival


def paired_panel(data, output):
    fig = plt.figure(figsize=(7.25, 5.12))
    heading(fig, "Grad-CAM by condition", "POSTER++ · pre-fusion IR50 · fixed target class per example")
    positions = fig.add_gridspec(2, 4, left=0.205, right=0.977, bottom=0.175, top=0.805,
                                 wspace=0.10, hspace=0.32)
    for i, (base, image_id) in enumerate(ANCHORS.items()):
        truth = EMOTIONS[data.predictions[base, image_id, "Baseline"]["true_class"]]
        for j, (condition, label) in enumerate(CONDITIONS.items()):
            key = base, image_id, condition
            row = data.predictions[key]
            ax = fig.add_subplot(positions[i, j])
            rgb = data.image(key)
            # Neutral reference luminance makes the sequential hue easier to read.
            luminance = 0.18 + 0.69 * gray(rgb)
            ax.imshow(blend(luminance, resize(data.map(key), rgb.shape[:2]), 1), interpolation="nearest")
            ax.axis("off")
            if i == 0:
                ax.set_title(label, size=8, weight="bold", color=INK, pad=6)
            pred = EMOTIONS[row["predicted_class"]]
            ax.text(0.5, -0.062, f"{pred}  ·  {decimal(margins(row), explicit=True)}",
                    transform=ax.transAxes, ha="center", va="top", color=INK, size=8,
                    weight="bold" if row["correct"] == "True" else "normal")
            if j == 0:
                y = positions[i, j].get_position(fig).y0 + positions[i, j].get_position(fig).height * 0.50
                fig.text(0.028, y + 0.020, base, va="center", color=INK, weight="bold", size=9)
                fig.text(0.028, y - 0.017, f"{image_id} · {truth}", va="center", color=MUTED, size=8)
    colorbar(fig, [0.30, 0.085, 0.58, 0.021], Normalize(0, 1), SEQ,
             [0, 0.25, 0.50, 0.75, 1], 2)
    fig.text(0.028, 0.018, "Color: Grad-CAM relative to the ID maximum. Below each face: prediction and target-class margin.",
             size=7.4, color=MUTED)
    export(fig, output, "01_paired_panel")


def change_panel(data, output, arrays):
    changes = {(base, image_id, first, second): data.pair(base, image_id, first, second)
               for base, image_id in ANCHORS.items() for first, second, _ in DIFFS}
    scale = max(float(np.max(np.abs(grid))) for grid in changes.values())
    if scale == 0:
        raise ValueError("All paired differences are zero.")
    fig = plt.figure(figsize=(7.25, 5.06))
    heading(fig, "Spatial change in Grad-CAM", "Paired difference · same image ID, layer and target class")
    positions = fig.add_gridspec(2, 2, left=0.235, right=0.880, bottom=0.164, top=0.827,
                                 wspace=0.14, hspace=0.16)
    for i, (base, image_id) in enumerate(ANCHORS.items()):
        rgb = data.image((base, image_id, "Baseline"))
        background = 0.50 + 0.38 * gray(rgb)
        truth = EMOTIONS[data.predictions[base, image_id, "Baseline"]["true_class"]]
        mask = data.mask(base, image_id)
        for j, (first, second, name) in enumerate(DIFFS):
            grid = changes[base, image_id, first, second]
            arrays[f"delta_{i + 1}_{j + 1}"] = grid
            ax = fig.add_subplot(positions[i, j])
            ax.imshow(blend(background, resize(grid, mask.shape), scale, signed=True), interpolation="nearest")
            outline = ax.contour(mask.astype(float), levels=[0.5], linewidths=0.9, colors="white", linestyles="--")
            outline.set_path_effects([fx.Stroke(linewidth=1.7, foreground="#344051"), fx.Normal()])
            if not i:
                ax.set_title(name, size=9, weight="bold", color=INK, pad=5)
            ax.axis("off")
            y = positions[i, j].get_position(fig).y0 + positions[i, j].get_position(fig).height * 0.50
            if not j:
                fig.text(0.028, y + 0.020, base, va="center", color=INK, weight="bold", size=9)
                fig.text(0.028, y - 0.017, f"{image_id} · {truth}", va="center", color=MUTED, size=8)
    colorbar(fig, [0.29, 0.089, 0.56, 0.021], TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale),
             DIV, [-scale, -scale / 2, 0, scale / 2, scale], 2)
    fig.text(0.028, 0.020, "Purple = decrease · orange = increase · dashed = HMD outline",
             size=7.6, color=MUTED)
    export(fig, output, "02_paired_differences")
    return scale


def similarity(pupils):
    # Two image-coordinate points fix translation, in-plane rotation and uniform scale.
    a, b = pupils
    vector = b - a
    if not np.isfinite(pupils).all() or np.linalg.norm(vector) < 3:
        raise ValueError(f"Invalid pupil coordinates: {pupils}")
    x, y = vector * ((LANDMARK_TARGET[1, 0] - LANDMARK_TARGET[0, 0]) / (vector @ vector))
    linear = np.array([[x, y], [-y, x]])
    matrix = np.column_stack((linear, LANDMARK_TARGET[0] - linear @ a))
    np.testing.assert_allclose(pupils @ matrix[:, :2].T + matrix[:, 2], LANDMARK_TARGET, atol=1e-8)
    return matrix


def warp(sample, matrix):
    return cv2.warpAffine(sample, matrix, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def atlas_data(data):
    result = {}
    for base in BASES:
        reference = []
        groups = {label: [] for label in EMOTIONS}
        members = {label: [] for label in EMOTIONS}
        coverage = []
        selection = data.run["bases"][base]["selection"]
        for image_id, stratum in selection.items():
            if stratum == "figure6_anchor":
                continue
            key = base, image_id, "Baseline"
            label = data.predictions[key]["true_class"]
            if stratum not in (f"{label}_hmd_correct", f"{label}_hmd_error"):
                raise ValueError(f"Unexpected stratum for this atlas: {base}, {image_id}, {stratum}")
            rgb = data.image(key)
            matrix = similarity(data.landmarks(base, image_id))
            support = warp(np.ones(rgb.shape[:2], dtype=np.float32), matrix) >= 0.999
            coverage.append(support)
            reference.append(warp(gray(rgb), matrix))
            delta = data.pair(base, image_id, "HMD", "Baseline")
            groups[label].append(warp(resize(delta, rgb.shape[:2]), matrix))
            members[label].append({"id": image_id, "stratum": stratum,
                                   "matrix_source_to_template": matrix.tolist()})
        for entries in members.values():
            if len(entries) != 2 or len({item["stratum"] for item in entries}) != 2:
                raise ValueError("The atlas requires one correct and one incorrect prediction per class and dataset.")
        full = np.logical_and.reduce(coverage)
        if not full.any():
            raise ValueError(f"Atlas has no common coverage: {base}")
        reference = np.where(full, 0.40 + 0.47 * np.mean(reference, axis=0), 0.97)
        averaged = {label: np.where(full, np.mean(group, axis=0), np.nan) for label, group in groups.items()}
        result[base] = reference, full, averaged, members
    return result


def atlas(data, output, arrays):
    values = atlas_data(data)
    scale = max(float(np.nanmax(np.abs(grid))) for _, _, maps, _ in values.values() for grid in maps.values())
    if scale == 0:
        raise ValueError("All atlas differences are zero.")
    fig = plt.figure(figsize=(7.25, 3.62))
    heading(fig, "Facial atlas by expression", "Mean HMD − Baseline change · 2 paired IDs per class and dataset")
    positions = fig.add_gridspec(2, 7, left=0.145, right=0.982, bottom=0.203, top=0.80,
                                 wspace=0.09, hspace=0.07)
    manifest = {}
    for i, base in enumerate(BASES):
        reference, full, maps, members = values[base]
        arrays[f"atlas_referencia_{i + 1}"] = reference
        arrays[f"atlas_suporte_{i + 1}"] = full
        manifest[base] = {"fraction_covered": float(full.mean()), "members": members}
        for j, (emotion, label) in enumerate(EMOTIONS.items()):
            ax = fig.add_subplot(positions[i, j])
            ax.imshow(blend(reference, np.nan_to_num(maps[emotion]), scale, signed=True, support=full),
                      interpolation="nearest")
            arrays[f"atlas_{i + 1}_{emotion}"] = maps[emotion]
            if not i:
                ax.set_title(label, weight="bold", size=8, pad=3, color=INK)
            if not j:
                y = positions[i, j].get_position(fig).y0 + positions[i, j].get_position(fig).height * 0.5
                fig.text(0.028, y, base, weight="bold", size=8.6, va="center", color=INK)
            ax.axis("off")
    colorbar(fig, [0.24, 0.107, 0.63, 0.025], TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale),
             DIV, [-scale, -scale / 2, 0, scale / 2, scale], 2)
    fig.text(0.028, 0.022, "Purple = decrease · orange = increase · light gray = outside common coverage",
             size=7.5, color=MUTED)
    export(fig, output, "03_expression_atlas")
    return scale, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="sample", help="Verified run to plot")
    args = parser.parse_args()
    source = run_path(args.run)
    output = PUBLICATION / args.run / "figures"
    output.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                                "axes.unicode_minus": True, "savefig.facecolor": "white"})
    data = Run(source)
    arrays = {}
    paired_panel(data, output)
    delta_scale = change_panel(data, output, arrays)
    atlas_scale, members = atlas(data, output, arrays)
    np.savez_compressed(output / "figure_data.npz", **arrays)
    manifest = {
        "source_run": source.resolve().name, "layer": "ir_back.body3", "map_shape": [14, 14],
        "anchors_by_row": ANCHORS, "delta_columns": DIFFS,
        "delta_shared_max_abs": delta_scale, "atlas_shared_max_abs": atlas_scale,
        "atlas_reference_pupils_xy": LANDMARK_TARGET.tolist(), "atlas": members,
        "checkpoints": {base: result["checkpoint_sha256"] for base, result in data.run["bases"].items()},
    }
    (output / "provenance.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Figures exported to {output}")


if __name__ == "__main__":
    main()

