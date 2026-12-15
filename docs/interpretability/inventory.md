# Input inventory and historical records

| Item | Status | Location or impact |
| --- | --- | --- |
| POSTER++ source and backbone | Present | `external/POSTER_V2/models/PosterV2_7cls.py` and `models/ir50.py` inside the external checkout. The landmark features come from its MobileFaceNet. The preparation pipeline uses a separate MediaPipe Face Mesh. |
| Seven-class weights | Present | `external/POSTER_V2/checkpoint/raf-db-model_best.pth`, `affectnet-7-model_best.pth`, and the two backbone files in `external/POSTER_V2/models/pretrain/`. The verified runs identify these files by SHA-256. |
| RAF-DB labels and split | Present | `dataset/RAF-DB/EmoLabel/list_partition_label.txt`, aligned test images under `dataset/RAF-DB/Image/aligned/`, and rendered images at `processed_datasets/RAF-DB/<Condition>/test/<Emotion>/`. The 3,068 official IDs and labels agree across the ten conditions. |
| AffectNet+ labels and split | Present | `dataset/AffectNet+/human_annotated/validation_set/{images,annotations}/` and `processed_datasets/AffectNet/<Condition>/val/<Emotion>/`. The 3,500 seven-class IDs and labels agree across the ten conditions. |
| Class-index mapping | Present | `scripts/evaluation/eval_poster_rafdb.py` gives Surprise, Fear, Disgust, Happiness, Sadness, Anger and Neutral. `eval_poster_affectnet.py` gives Neutral, Happiness, Sadness, Surprise, Fear, Disgust and Anger. |
| Geometry | Present | `data_meta/landmarks_rafdb_test.csv` (2,965 AUDITED and 103 MANUAL_SUCCESS) and `data_meta/landmarks_affectnet_val.csv` (3,500 AUDITED). The geometry is consistent with the HMD raster for all 300 sample entries. |
| Alpha masks and rendering manifest | Partial | The render code and 14 eye textures are available. The historical per-image transparent raster and texture/fallback manifest were unavailable, so the protocol rebuilds the HMD geometry and estimates reinserted support from the rendered inputs. |
| Historical evaluation | Present | `results/POSTER_V2/{RAF-DB,AffectNet}/` contains aggregate reports and matrices. The confusion matrices reproduce the historic metrics and class counts. RAF-DB textual per-class reports label alphabetically ordered rows with canonical headers. |
| Historical per-image predictions | Missing | No archived per-ID predictions or hash manifest was found for the original published runs. Individual historical results cannot be matched against the new sample. |
| Original articles | Present as PDFs | Three supplied drafts were read separately from the repository. The previous Figure 6 is a manually interpolated simulation. The new article figures derive from recorded model outputs. A matching editable article source was not available. |

Historical Baseline / HMD / Real_Eyes accuracy from the existing files was 92.21% / 70.63% / 75.07% for RAF-DB and 67.43% / 45.43% / 50.40% for AffectNet+. Historical RAF-DB disgust recall changed from 115/160 (71.875%) to 24/160 (15.00%) between Baseline and HMD. These are measurements from the historical reports.

The migrated primary sample contains 15 IDs and 150 inputs per dataset, 463 valid Grad-CAM maps and 3,510 valid perturbations across the two datasets. There were 30 HMD eye-region cases below the visible-area requirement. These results are descriptive and are not a new accuracy evaluation of either full split.

