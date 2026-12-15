"""Read-only reconstruction fallback when the protected exterior is too small."""
from functools import lru_cache
from pathlib import Path
import runpy

import cv2
import numpy as np

from scripts.utils.poster_interpretability.inputs import ROOT


@lru_cache(maxsize=2)
def renderer(classes):
    original = runpy.run_path(str(ROOT / "scripts/generation/03_render_scenarios.py"))
    assets = original["load_multiple_assets"](str(ROOT / "assets"), list(classes))
    if any(asset is None for sides in assets.values() for asset in sides.values()):
        raise ValueError("The reconstruction check requires all original eye textures.")
    return original["render_all_variants"], assets


def confirm_complete_render(original_path, paths, images, row, classes):
    render, assets = renderer(tuple(classes))
    original = cv2.imread(str(original_path))
    if original is None:
        raise ValueError(f"Unreadable source for reconstruction: {original_path}")
    metadata = {"image_path", "image_name", "split", "status", "emotion_label"}
    geometry = {key: int(value) if value.lstrip("-").isdigit() else float(value)
                for key, value in row.items() if key not in metadata}
    hmd, real_eyes, variants = render(original, geometry, assets, "both")
    reconstructed = {"Baseline": original, "HMD": hmd, "Real_Eyes": real_eyes, **variants}
    for condition, image in images.items():
        extension = Path(paths[condition]).suffix
        ok, encoded = cv2.imencode(extension, reconstructed[condition])
        if not ok:
            raise ValueError(f"Could not encode the reconstructed {condition} image.")
        reproduced = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if reproduced is None or not np.array_equal(reproduced[:, :, ::-1], image):
            raise ValueError(f"In-memory reconstruction differs from stored {condition} pixels.")

