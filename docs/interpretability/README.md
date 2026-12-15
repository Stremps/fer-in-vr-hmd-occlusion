# POSTER++ interpretability

This experiment measures class-specific Grad-CAM in the visual IR50 branch and the full model's response to regional input perturbations. It uses the original POSTER++ implementation and checkpoints in `external/POSTER_V2/`.

## Repository layout

| Path | Purpose |
| --- | --- |
| `configs/poster_interpretability.json` | Dataset paths, official split, class order, expected scenarios, layer and seed. |
| `requirements_interpretability.txt` | Separate dependencies for interpretability, using the inference environment. |
| `scripts/evaluation/eval_poster_interpretability.py` | Pairing audit, inference, Grad-CAM and regional perturbations. |
| `scripts/utils/poster_interpretability/` | Input indexing, model adapter, mask interventions and individual figure rendering. |
| `scripts/analysis/` | Output verification, article figures, distribution archive and protocol tests. |
| `docs/interpretability/` | Protocol, input inventory and figure captions. |
| `results/POSTER_V2/interpretability/` | Git-ignored runs, publication figures, summaries and delivery archives. |

The raw and rendered datasets retain their original paths. On disk, the seven synthetic conditions use the existing `VR_Eyes_<Emotion>` names. The configuration matches those names. The evaluator indexes each condition from its existing ImageFolder-style tree, checks the official labels and geometry, and intersects the IDs before sampling.

## Run from the repository root

Use a Python 3.11 environment with the versions in `requirements_interpretability.txt` and compatible PyTorch and torchvision builds. The original runs used Python 3.11.9 and PyTorch 2.7.1 on CPU. The local CUDA 11.8 build lacked native kernels for the RTX 5070. A fresh environment can be installed inside the ignored `.venv/` tree.

```powershell
python -m venv .venv
$posterPython = ".venv/Scripts/python.exe"
& $posterPython -m pip install -r requirements_interpretability.txt
& $posterPython -B -m unittest scripts.analysis.test_poster_interpretability
& $posterPython -B -m scripts.evaluation.eval_poster_interpretability --out pairing_audit --mode audit
& $posterPython -B -m scripts.evaluation.eval_poster_interpretability --out sample_new --selection stratified --conditions all --predicted-cam --device cpu --threads 6 --batch-size 8
& $posterPython -B -m scripts.analysis.verify_poster_interpretability sample_new
& $posterPython -B -m scripts.analysis.plot_poster_interpretability --run sample_new
& $posterPython -B -m scripts.analysis.package_poster_interpretability --runs sample_new --publication-run sample_new
```

Each evaluation needs a new ASCII run name. `--selection paper` runs the two article example IDs, and `--conditions core` selects Baseline, HMD and Real_Eyes. Use `--mode cam` or `--mode perturb` for a single method, `--base RAF-DB` or `--base AffectNet+` for one dataset, and `--layer ir_back.body1`, `ir_back.body2` or `ir_back.body3` for the pre-fusion scale. The article plotter expects the original sample design and all ten conditions. For a wider descriptive sample, increase the candidate pool and the number of IDs retained per stratum.

```powershell
& $posterPython -B -m scripts.evaluation.eval_poster_interpretability --out expanded_sample --selection stratified --probe-per-class 50 --per-stratum 3 --conditions all --predicted-cam --device cpu --threads 6
& $posterPython -B -m scripts.analysis.verify_poster_interpretability expanded_sample
```

`--selection all` uses the complete eligible intersection. The ten conditions span 65,680 image inputs before additional perturbation forwards. The cost includes local copies of each input, maps and figures.

## Full 65,680-input analysis

The full runner fixes the ID roster to 3,068 RAF-DB and 3,500 AffectNet+ IDs over ten conditions. It stores each verified shard before proceeding, so the completed shards survive an interruption. Use the same device, batch, thread and shard settings when resuming. The normal forward and the Grad-CAM forward use the same condition batch. Perturbations are batched after preparing the regional interventions. The existing unbatched evaluator remains available for smaller studies.

On the RTX 5070, the older CUDA 11.8 PyTorch build lacked Blackwell kernels. The full run uses Torch 2.7.1 and torchvision 0.22.1 with CUDA 12.8 (downloaded into the ignored results tree, independently of the original environment). From the root, using the existing project interpreter:

```powershell
$posterPython = "../ravdess-emotion-demo/venv_poster/Scripts/python.exe"
$runtime = "results/POSTER_V2/interpretability/runtime/cu128"
& $posterPython -B -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 --target $runtime torch==2.7.1+cu128 torchvision==0.22.1+cu128
$env:PYTHONPATH = (Resolve-Path $runtime).Path
& $posterPython -B -u -m scripts.evaluation.eval_poster_full --out full --device cuda --threads 4 --batch-size 24 --shard-size 32
& $posterPython -B -m scripts.analysis.summarize_poster_full --run full
```

Append `--resume` to the evaluation command after a graceful interruption. If a forcibly terminated worker left an `active.lock`, confirm that the process exited before clearing that lock and resuming. The worker retains any unfinished shard as an ignored interrupted directory and recalculates it. To consolidate after the current worker finishes, run the summarizer in a second terminal with `--wait`. Consolidation validates every base/ID/condition key and writes the report, complete tables and compact ZIP only after the entire roster is verified. An explicit `--partial` can write an interim snapshot without replacing the project-level ZIP.

When less than 5% of the raster lies outside the rendering guard band, the full runner can validate the pair by exact pixel agreement against an in-memory reconstruction of each condition with the original renderer and textures. It records which method passed. The original source files and rendered inputs remain read-only during these checks.

Per-ID raw maps, copied inputs and masks are kept inside the shards; overlay panels are rendered for the article examples and one deterministic representative per class and dataset. Merged table artifact paths are relative to the full run directory and reference their shard. The compact ZIP carries classification and perturbation summaries, source and documentation, representative figures and the two article cases' raw true-class maps. The complete per-image and per-intervention tables stay in the ignored full run tree.

[PyTorch 2.7 release and CUDA 12.8 support](https://pytorch.org/blog/pytorch-2-7/)

## Read an output run

- `pairing.json` and `effective_config.json` describe the audited intersection and settings.
- `run.json` records command, selection, environment, Git revisions and checkpoint hashes. The migrated `pilot`, `sample` and `scale_28` runs retain the original command in this provenance file.
- `predictions.csv`, `gradcam.csv`, `perturbations.csv` and optional `screening.csv` or `diagnostics.csv` hold primary measurements.
- `samples/<Dataset>/<ID>/<Condition>/` contains the byte-preserved input copy, raw NPY maps, overlays and binary NPZ masks. Paths in the tables point into this tree and can be resolved relative to the run folder.
- `figures/<Dataset>/` contains individual panels. `verification.json` records integrity checks.
- `paired_contrasts.csv`, `fill_sensitivity.csv`, `cam_by_region.csv`, `cam_perturbation_agreement.csv` and `historical_matrices.csv` contain derived analyses, when applicable.
- `publication/<run>/figures/` holds the three article layouts, source arrays and figure provenance. `archive/` preserves the earlier Portuguese captions, reports and ZIPs for historical reference.

[Protocol](protocol.md) · [Input and history inventory](inventory.md) · [Article figure captions](figure_captions.md)

