# Reproducing the experiment

Use Bash from the root of the **full research repository**. The documentation package alone supports [figure generation](#rebuilding-the-readme-figures) and metric verification. To reproduce the two examples in the paper, complete steps 1–6 and the quick run in step 8. For a full comparison, continue through step 10.

### 1. Set up the environment

Use Python 3.11, Git, and a graphical desktop for manual review. Obtain the datasets and weights from their providers under the applicable terms: [RAF-DB](http://www.whdeng.cn/raf/model1.html), [AffectNet](https://mohammadmahoor.com/affectnet/), and [POSTER++](https://github.com/Talented-Q/POSTER_V2). Check the **AffectNet+** annotations specifically. Other annotation formats require adaptation.

Record the project revision and set up the environment:

```bash
git rev-parse HEAD
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Initialize POSTER++:

```bash
git submodule update --init --recursive
git submodule status
python -m pip check
```

Place the datasets here:

```text
dataset/RAF-DB/EmoLabel/list_partition_label.txt
dataset/RAF-DB/Image/aligned/<id>_aligned.jpg

dataset/AffectNet+/human_annotated/validation_set/images/<id>.jpg
dataset/AffectNet+/human_annotated/validation_set/annotations/<id>.json
```

Place the weights here:

```text
external/POSTER_V2/checkpoint/raf-db-model_best.pth
external/POSTER_V2/checkpoint/affectnet-7-model_best.pth
external/POSTER_V2/models/pretrain/ir50.pth
external/POSTER_V2/models/pretrain/mobilefacenet_model_best.pth.tar
```

Only the `eval_qcs_*.py` scripts require QCS weights in `external/QCS/checkpoint/`.

### 2. Repository layout

```text
assets/                              # 14 synthetic eye PNGs
configs/poster_interpretability.json # analysis settings
data_meta/                           # detection CSVs and logs
scripts/generation/
  01_extract_rafdb.py
  01_extract_affectnet.py
  02_audit_studio.py
  03_render_scenarios.py
scripts/evaluation/
  eval_poster_rafdb.py
  eval_poster_affectnet.py
  eval_poster_interpretability.py
  eval_poster_full.py
scripts/utils/poster_interpretability/ # model, pairing, and perturbations
scripts/analysis/                    # tests, verification, and figures
processed_datasets/                  # generation outputs
results/                             # evaluation outputs
```

Use `requirements.txt` for the full workflow. The original interpretability workflow uses `requirements_interpretability.txt`.

### 3. Extract metadata and generate the baseline

> **Back up the audited CSVs in `data_meta/` before extraction.** Work in a clean copy because extraction can overwrite manual corrections. To reproduce the geometry used in the paper, generate the baseline and restore the audited CSVs for the same IDs before rendering. To start from scratch, use step 4. Manual clicks can affect the results.

The generation scripts resolve default paths relative to `scripts/generation/`:

```bash
cd scripts/generation

python 01_extract_rafdb.py \
  --input-dir ../../dataset/RAF-DB \
  --output-dir ../../processed_datasets/RAF-DB \
  --meta-dir ../../data_meta \
  --split test \
  --image-type aligned

python 01_extract_affectnet.py \
  --input-dir ../../dataset/AffectNet+ \
  --output-dir ../../processed_datasets/AffectNet \
  --meta-dir ../../data_meta \
  --split val
```

Outputs:

```text
data_meta/landmarks_rafdb_test.csv
data_meta/landmarks_affectnet_val.csv
data_meta/failed_detections_rafdb_test.txt
data_meta/failed_detections_affectnet_val.txt
processed_datasets/RAF-DB/Baseline/test/<class>/<id>.jpg
processed_datasets/AffectNet/Baseline/val/<class>/<id>.jpg
```

Extraction uses MediaPipe Face Mesh with `static_image_mode=True`, one face, `refine_landmarks=True`, and a confidence threshold of `0.5`.

| Landmarks | Purpose |
|---|---|
| P234 and P454 | Distance and tilt between the temples |
| P168 | Center of the occlusion mask |
| P468 and P473 | Pupil centers |
| P133–P33 and P263–P362 | Eye widths |

The mask width and height are 1.30 and 0.70 times the distance between the temples, respectively. Manual placement uses the midpoint of the two temple clicks as the center.

The reference CSVs contain 3,068 RAF-DB records (2,965 `AUDITED`, 103 `MANUAL_SUCCESS`) and 3,500 AffectNet+ records (all `AUDITED`).

### 4. Review failed detections

From `scripts/generation/`:

```bash
python 02_audit_studio.py \
  --meta-dir ../../data_meta \
  --dataset rafdb \
  --split test \
  --only-failures

python 02_audit_studio.py \
  --meta-dir ../../data_meta \
  --dataset affectnet \
  --split val \
  --only-failures
```

Keyboard controls:

```text
SPACE  Accept geometry
C      Start four-click manual annotation
S      Mark image as IGNORED
Q      Save and quit
```

During manual annotation, left-click for a visible eye, right-click for an occluded eye, or press `O` for a fully hidden eye. Rendering accepts only `SUCCESS`, `MANUAL_SUCCESS`, and `AUDITED`.

### 5. Render the HMD, original eyes, and synthetic textures

From `scripts/generation/`, check all 14 PNGs (two per expression) before rendering. If a texture is missing on either side, the script silently substitutes the original eye, changing the experimental condition.

```bash
python 03_render_scenarios.py \
  --meta-dir ../../data_meta \
  --output-dir ../../processed_datasets \
  --assets-dir ../../assets \
  --dataset rafdb \
  --split test \
  --synthetic-side both \
  --synthetic-emotion all

python 03_render_scenarios.py \
  --meta-dir ../../data_meta \
  --output-dir ../../processed_datasets \
  --assets-dir ../../assets \
  --dataset affectnet \
  --split val \
  --synthetic-side both \
  --synthetic-emotion all

cd ../..
```

Output path:

```text
processed_datasets/<RAF-DB|AffectNet>/<condition>/<test|val>/<true_class>/<id>.jpg
```

`HMD` adds a black rectangle. `Real_Eyes` restores the eyes from the same photograph inside the rectangle. `VR_Eyes_*` applies the textures from `assets/`.

Expected total: **(3,068 + 3,500) × 10 = 65,680 images**.

### 6. Validate IDs, labels, and conditions

Run the pairing audit from the repository root:

```bash
python -B -m scripts.evaluation.eval_poster_interpretability \
  --out pairing_audit \
  --mode audit \
  --conditions all \
  --base RAF-DB AffectNet+
```

Inspect:

```text
results/POSTER_V2/interpretability/runs/pairing_audit/pairing.json
```

The audit checks for missing or extra images, duplicate IDs, inconsistent labels, invalid geometry, and differences from the official split. RAF-DB uses `list_partition_label.txt`. The AffectNet+ indexer expects a `human-label` key in the JSON annotations.

**Before continuing**, check `pairing.json` for 3,068 and 3,500 eligible IDs (`eligible_ids`), empty `class_conflict_ids` and `shared_but_ineligible` lists, and no differences in `missing_vs_baseline` or `extra_vs_baseline` across all ten conditions. Equal counts alone do not guarantee matching IDs.

### 7. Evaluate POSTER++ classification

This step produces separate reports for each condition. Skip it if you plan to run the joint classification and Grad-CAM workflow in step 9.

```bash
python scripts/evaluation/eval_poster_rafdb.py
python scripts/evaluation/eval_poster_affectnet.py
```

The scripts use the checkpoint for each dataset, `ImageFolder`, batches of 32, RGB images resized to 224 × 224, and ImageNet normalization. The highest logit determines the predicted class.

Output index mapping:

```text
RAF-DB:    Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral
AffectNet+: Neutral, Happiness, Sadness, Surprise, Fear, Disgust, Anger
```

Outputs:

```text
results/POSTER_V2/RAF-DB/report_<condition>.txt
results/POSTER_V2/RAF-DB/cm_<condition>.png
results/POSTER_V2/AffectNet/report_<condition>.txt
results/POSTER_V2/AffectNet/cm_<condition>.png
```

Reports include accuracy, macro F1, per-class metrics, and a confusion matrix. This workflow does not train the model.

### 8. Run Grad-CAM and regional perturbations

#### Tests

```bash
python -B -m unittest scripts.analysis.test_poster_interpretability
```

#### Quick run: the two examples from the paper

Choose a unique name for each run. The selection limits inference but still requires the folders and metadata for indexing all conditions.

```bash
python -B -m scripts.evaluation.eval_poster_interpretability \
  --out poster_examples --selection paper --conditions all \
  --predicted-cam --device cpu --threads 4 --batch-size 8
python -B -m scripts.analysis.verify_poster_interpretability poster_examples
```

Check for `"verified": true` in `verification.json` under `results/POSTER_V2/interpretability/runs/poster_examples/`. Compare the PNGs in `figures/` with the targets and predictions in the [Grad-CAM section](../../README.md#grad-cam). Verification checks artifact integrity, not prediction correctness.

#### Stratified sample and analysis figures

```bash
python -B -m scripts.evaluation.eval_poster_interpretability \
  --out poster_sample \
  --selection stratified \
  --conditions all \
  --predicted-cam \
  --device cpu \
  --threads 6 \
  --batch-size 8

python -B -m scripts.analysis.verify_poster_interpretability poster_sample
python -B -m scripts.analysis.plot_poster_interpretability --run poster_sample
```

The `stratified` selection uses the reference ID in the configuration file and attempts to select one correct and one incorrect HMD prediction per class and dataset. With both complete splits, this yields up to 15 IDs per dataset and 300 inputs across ten conditions.

Package a verified run:

```bash
python -B -m scripts.analysis.package_poster_interpretability \
  --runs poster_sample \
  --publication-run poster_sample
```

Main outputs:

```text
results/POSTER_V2/interpretability/runs/poster_sample/
├── pairing.json
├── effective_config.json
├── run.json
├── predictions.csv
├── gradcam.csv
├── perturbations.csv
├── diagnostics.csv
├── samples/<base>/<id>/<condition>/
└── figures/<base>/<id>.png
```

Grad-CAM uses the ground-truth logit and spatial activations from the IR50 branch before fusion. The default layer, `ir_back.body3`, produces a 14 × 14 map. The pipeline also supports `ir_back.body1` and `ir_back.body2`. Gradient computation remains enabled in `eval()` mode. For incorrect predictions, `--predicted-cam` saves a separate map for the predicted class.

Perturbations target `eyes`, `lower_face`, `hmd_edge`, and `control` using blur, the local median RGB value, or gray (127, 127, 127). The metric is:

```text
drop = original_logit − perturbed_logit
```

Regions with too little visible area receive the status `insufficient_visible_area`. Comparing Grad-CAM with logit drops is descriptive, not a causal validation.

### 9. Run the full evaluation

The reference run used an RTX 5070 with PyTorch 2.7.1+cu128 and torchvision 0.22.1. The commands below use CPU for portability. To use CUDA, replace `--device cpu` with `--device cuda` in both the initial and resume commands. Check availability first:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Allow space for input copies, grids, masks, and tables. Processing in chunks lets you resume without repeating verified chunks.

```bash
python -B -u -m scripts.evaluation.eval_poster_full \
  --out full \
  --device cpu \
  --threads 4 \
  --batch-size 24 \
  --shard-size 32

python -B -m scripts.analysis.summarize_poster_full --run full
```

After an interruption, keep the same settings, add `--resume`, and rerun aggregation when processing finishes:

```bash
python -B -u -m scripts.evaluation.eval_poster_full \
  --out full \
  --device cpu \
  --threads 4 \
  --batch-size 24 \
  --shard-size 32 \
  --resume
python -B -m scripts.analysis.summarize_poster_full --run full
```

The full run requires all 3,068 RAF-DB and 3,500 AffectNet+ IDs in all ten conditions. Aggregation writes `summary.json`, `report.md`, and tables to `results/POSTER_V2/interpretability/runs/full/complete/`.

### 10. Compare your results with the paper

```bash
RUN=results/POSTER_V2/interpretability/runs/full/complete
python docs/poster/verify_results.py "$RUN"
```

The script checks the confusion matrices, reports differences from the reference metrics, and counts corrections and new errors by ID using `tables/predictions.csv`. Compare your `summary.json` with the [reference summary](data/summary.json):

| Field | Reference | Meaning |
|---|---:|---|
| `inputs` / `paired_inputs` | 65,680 / 65,680 | Evaluated and paired inputs |
| `valid_true_cams` | 65,680 | One ground-truth map per input |
| `valid_maps` | 97,522 | Includes 31,842 additional predicted-class maps for errors |
| `valid_perturbations` | 768,124 | Interventions that changed pixels |
| `max_logit_diff` | 0 | Largest absolute logit difference recorded when instrumenting the model |

Error counts and additional map counts may vary. In the [historical comparison](data/historical_comparison.csv), accuracy matched in 19 of 20 conditions. For RAF-DB `VR_Eyes_Surprise`, accuracy rose from 32.01% to 32.04%, a net gain of one correct prediction. The README charts use the latest full study run.

To inspect one photograph, filter each table by `base`, `id`, and `condition`:

- `tables/predictions.csv`: compare the ground-truth score with the strongest competing score.
- `tables/gradcam.csv`: check the target before comparing maps. Artifact paths are relative to `runs/full/`, not `complete/tables/`.
- `tables/perturbations.csv`: match the perturbation method and include only valid interventions. For the paired difference, subtract the control drop from the lower-face drop **before** computing the median. See the [regional summary](data/perturbation_summary.csv).

## Troubleshooting

| Symptom | What to check |
|---|---|
| Generation directory not found | Run scripts 01–03 from `scripts/generation/`. The input directory is `AffectNet+`, but the processed directory is `AffectNet`. |
| Too few IDs | Check failed and ignored cases, official labels, and differences in `pairing.json`. Do not duplicate images to reach the expected count. |
| Inconsistent per-class metrics | Follow each checkpoint’s output order rather than assuming alphabetical order. |
| Run already exists | Choose another pilot name. For the full run, keep the same parameters and use `--resume`. |
| CUDA unavailable | Check PyTorch and torchvision or run on CPU. |
| Small accuracy differences | Compare software versions, weights, splits, audited geometry, textures, and settings before interpreting the difference. |

## Rebuilding the README figures

From the repository root, run:

```bash
python -m pip install matplotlib numpy
python docs/poster/figures.py
```

The script rebuilds the cover, both charts, and the Grad-CAM panel from the included data and Poppins [font files](fonts/OFL.txt).

The reference files do not include the complete image-level predictions. The transition counts and example logits come from the paper’s analysis. Rechecking transitions by ID requires a full run. For the original methods, see [POSTER++](https://doi.org/10.1016/j.patcog.2024.110951) and [Grad-CAM](https://doi.org/10.1109/ICCV.2017.74).

[Back to the README](../../README.md)
