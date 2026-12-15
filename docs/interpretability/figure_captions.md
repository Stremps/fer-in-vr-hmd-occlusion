# Article figure captions

The English figures are exported as one-page PDFs and 300 dpi PNGs to `results/POSTER_V2/interpretability/publication/sample/figures/`. All figures reuse existing Grad-CAM grids at `ir_back.body3`, a 14 × 14 pre-fusion layer, for the true class. The original article Figure 6 remains an illustrative simulation.

## 01 Paired panel

Grad-CAM for the true-class logits of Anger in `test_0017` (RAF-DB) and Happiness in `646` (AffectNet+). Each row shows the same ID under Baseline, HMD, Real_Eyes and the synthetic Surprise eye texture. Each overlay is scaled by the maximum of the same ID and target across all ten conditions. The predicted class and its example's true-class margin over the highest-scoring alternative appear beneath each image. Bold labels indicate correct predictions.

## 02 Paired differences

Change in relative Grad-CAM from Baseline to HMD and from HMD to Real_Eyes, with a fixed ID, checkpoint and target. Purple and orange indicate reductions and increases, respectively. The map difference is computed on the native grid and overlaid on the corresponding Baseline. The dashed outline shows the reconstructed HMD polygon. Signed map differences compare two post-ReLU maps; a negative difference means reduced map intensity across conditions.

## 03 Expression atlas

Mean shift in relative Grad-CAM from Baseline to HMD by true expression. For each dataset and class, the overlay aggregates two paired IDs, one correct and one incorrect under HMD. Each map is aligned by pupil positions before averaging and displayed on the mean aligned Baseline face for that dataset, independent of expression. Light gray marks pixels outside the common image coverage. The atlas supports exploratory comparison in a fixed stratified sample.

`provenance.json` records the contributing IDs, transforms, scales and checkpoint hashes. `figure_data.npz` contains the four paired contrasts on the native grid and the atlas means, reference faces and common-coverage masks on a 160 × 160 grid. The colorbar represents the data before opacity blending with the grayscale image.

Reference: [Crameri et al., The misuse of colour in science communication](https://www.nature.com/articles/s41467-020-19160-7).

