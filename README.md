![Facial Expression Recognition Under HMD Occlusion. POSTER++ on RAF-DB and AffectNet+.](docs/poster/img/cover.png)

When a virtual reality headset hides the upper face, does restoring the eyes help a model recognize facial expressions?

We evaluated [POSTER++](https://github.com/Talented-Q/POSTER_V2) on **6,568 photographs** under ten conditions: the original image, a simulated head-mounted display (HMD), the HMD with the original eyes reinserted, and seven variants with synthetic eye textures. We kept the labels and model weights fixed across conditions.

[Results](#results) · [Grad-CAM](#grad-cam) · [Reproduction](#reproduction) · [Full guide](docs/poster/REPRODUCTION.md)

## Results

**Restoring the original eyes recovered about one fifth of the accuracy lost to occlusion:** 20.5% on RAF-DB and 22.6% on AffectNet+. None of the seven synthetic textures outperformed the HMD-only condition on either accuracy or macro F1.

![Accuracy for the original image, HMD alone, and HMD with original eyes: 92.21%, 70.63%, and 75.07% on RAF-DB; 67.43%, 45.43%, and 50.40% on AffectNet+.](docs/poster/img/recovery.png)

The average gain hides a trade-off. Comparing predictions for the same photographs before and after reinsertion revealed **about 48 new errors for every 100 errors corrected** on both datasets.

| HMD alone → original eyes reinserted | RAF-DB | AffectNet+ |
|---|---:|---:|
| Errors corrected | 261 | 338 |
| New errors | 125 | 164 |
| Net gain in correct predictions | +136 | +174 |

For avatar animation, *which* expressions change also matters. On RAF-DB, reinsertion improved recognition of surprise but reduced recognition of neutral expressions.

<details>
<summary>Compare the seven synthetic eye textures</summary>

![Change in accuracy relative to HMD alone, in percentage points. Surprise and fear textures caused the largest drops on both datasets.](docs/poster/img/textures.png)

We applied each texture to every expression class. Among 2,739 RAF-DB images labeled as something other than surprise, the model predicted surprise **54 times** with the HMD alone and **1,978 times** with the surprise texture.

</details>

[All 20 dataset–condition combinations](docs/poster/data/classification_metrics.csv) · [Per-class metrics](docs/poster/data/per_class_metrics.csv) · [Confusion matrices](docs/poster/data/confusion_matrices.csv)

## Grad-CAM

Each row follows one photograph across four conditions. The heatmap shows positive contributions to the **ground-truth class** in the visual branch of POSTER++. The label below each map is the **predicted class**. Compare colors only within a row.

![IR50 Grad-CAM maps. For anger, predictions were anger, sadness, anger, and surprise. For happiness, predictions were neutral in the first three conditions and fear in the last.](docs/poster/img/gradcam.png)

In the first row, replacing the original eyes with the surprise texture raised the anger logit from 3.82 to 4.17. Yet the model predicted surprise, which scored 6.38. A heatmap for one class cannot explain how that class ranks against the other six.

We used still photographs and simulated occlusion. The original eyes served as an experimental control; they were not captured by a physical headset.

## Reproduction

To recalculate accuracy and macro F1 from the 20 included confusion matrices, run this command from the repository root with Python 3.11. No photographs or model weights are required.

```bash
python docs/poster/verify_results.py
```

To generate all ten conditions, audit image IDs, run POSTER++, and verify the heatmaps and perturbations, follow the [reproduction guide](docs/poster/REPRODUCTION.md). These steps require the full research repository, datasets, and checkpoints.

---

**Camile Stefany Pereira da Silva and Gustavo Camargo Domingues**
