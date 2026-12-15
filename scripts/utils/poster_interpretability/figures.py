import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from PIL import Image

CMAP = matplotlib.colormaps["magma"]


def overlay(rgb, cam, vmax):
    cam_image = Image.fromarray(cam).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.BILINEAR)
    intensity = np.clip(np.asarray(cam_image) / vmax, 0, 1)
    color = CMAP(intensity)[..., :3] * 255
    alpha = (0.68 * intensity)[..., None]
    return np.round(rgb * (1 - alpha) + color * alpha).astype("uint8")


def panel(path, base, key, label, images, maps, predictions, vmax, layer, checkpoint):
    columns = [name for name in ("Baseline", "HMD", "Real_Eyes", "VR_Eyes_Surprise") if name in images]
    fig, axes = plt.subplots(2, len(columns), squeeze=False, figsize=(2.8 * len(columns) + 1, 5.8),
                             layout="constrained")
    fig.suptitle(f"{base} / {key}   |   Classe-alvo: {label}\n"
                 f"POSTER++ · {checkpoint} · {layer}", fontsize=13)
    for col, condition in enumerate(columns):
        top, bottom = axes[:, col]
        top.imshow(images[condition])
        top.set_title(f"{condition}\nPrediction: {predictions[condition]}", fontsize=10)
        if condition in maps:
            bottom.imshow(overlay(images[condition], maps[condition], vmax))
        else:
            bottom.text(0.5, 0.5, "Map unavailable\nSee diagnostics", ha="center", va="center")
        top.axis("off")
        bottom.axis("off")
    if vmax > 0:
        colorbar = fig.colorbar(ScalarMappable(norm=Normalize(0, vmax), cmap=CMAP),
                                ax=axes.ravel().tolist(), shrink=0.60, pad=0.02, format="%.1e")
        colorbar.set_label("Grad-CAM bruto", fontsize=9)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)

