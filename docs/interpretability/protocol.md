# Paired interpretability protocol

## Inputs and selection

Read RGB with PIL, resize to 224 × 224 with bilinear interpolation, run ToTensor, and use ImageNet means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). The IR50 and MobileFaceNet use the original internal 112 × 112 resize. The adapter supplies the two local backbone files during construction and loads the dataset checkpoint strictly after stripping an optional `module.` prefix. The local model runs in evaluation mode with frozen parameters.

Match each rendered image by ID, split and official emotion label, and require the accepted geometry record. Check that the selected Baseline is consistent with the source image. Check that every variant matches Baseline outside the dilated rendering guard band, with RGB MAE at most 12 and at least 5% of pixels outside the guard band. Require at least 80% dark pixels within the reconstructed HMD polygons on the HMD images.

The article sample uses seed 20261215. Take up to 12 shuffled HMD candidates per class, retain the first correct and incorrect prediction per class, and add each article example independently. Keep each selected ID and its fixed target class across conditions. The stratification deliberately balances correctness in HMD and supports descriptive comparisons.

## Grad-CAM

Use the raw true-class logit and the gradient at the output of one IR50 stage, prior to visual/landmark fusion. Spatially average the gradient over each channel, apply the channel weights to the activations, sum, then apply ReLU. The default `ir_back.body3` has shape [1, 256, 14, 14]; earlier scales are [1, 64, 56, 56] and [1, 128, 28, 28]. A forward hook captures one spatial tensor and enables gradients at that point. Match all seven instrumented logits to the original forward at atol = rtol = 1e-5. Diagnose missing gradients, non-finite values, empty maps or shape failures without writing a map for the failed target.

Save the raw float32 grid and bilinearly upsample only for the overlay. Use a zero-based scale shared by the same ID, layer and class target across all available conditions. Optionally export a separate map for the predicted class on errors. The gradient carries the effect of downstream layers while the map localizes attribution in the selected IR50 activations.

## Regional input perturbations

Rebuild the original rotated HMD polygon from the audited CSV. Use pupil-centered eye ellipses, a lower-face ellipse estimated from eye spacing, a two-sided HMD border, and a control outside the estimated face and other masks. The Baseline has the same reference border coordinates. Exclude occluded interior pixels from the eye and lower-face candidates in HMD. For reinserted eyes, approximate visible pixels inside the polygon by a maximum RGB difference of at least 24 versus HMD and a maximum RGB channel value of at least 24. The border intervention intentionally includes both sides of the polygon. Regions are made disjoint, and raw overlaps are recorded.

Keep a common pixel budget within each ID across the eligible regions and conditions. The minimum is the greater of 16 pixels and 0.1% of the image. Cap the common budget at 2% and select the most interior pixels using the distance transform. Record absences of sufficient visible area. Apply Gaussian blur (sigma 3.5% of the shorter side), the median RGB within the mask, and fixed gray RGB (127, 127, 127), always replacing only pixels within the mask. Within each intervention, save the same target's raw logit before and after; positive drop means the score fell. The model sees the altered input in both branches. Fill sensitivity and possible boundary artifacts are part of the measurement.

Summarize the mean Grad-CAM in the final regions on the shared per-ID scale. For image-condition-method groups with at least three valid regions, compare the ordering by map intensity with the ordering by logit drop over non-tied pairs. Use these descriptive associations alongside the source images and paired contrasts.

Reference: [Selvaraju et al., Grad-CAM, ICCV 2017](https://arxiv.org/abs/1610.02391).

