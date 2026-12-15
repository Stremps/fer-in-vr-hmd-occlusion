import unittest

import numpy as np
import torch

from scripts.utils.poster_interpretability.model import gradcam, gradcam_batch, map_from_gradient, predict
from scripts.utils.poster_interpretability.perturbation import REGIONS, assign_masks, centered_area, interventions


class TestProtocol(unittest.TestCase):
    def test_gradcam_matches_manual_channel_weighting(self):
        activation = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]],
                                    [[4.0, 3.0], [2.0, 1.0]]]])
        gradient = torch.tensor([[[[0.0, 0.0], [4.0, 4.0]],
                                  [[-1.0, -1.0], [-1.0, -1.0]]]])
        np.testing.assert_array_equal(map_from_gradient(activation, gradient), [[0, 1], [4, 7]])

    def test_batched_gradcam_is_sample_independent(self):
        model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.AdaptiveAvgPool2d(1),
                                    torch.nn.Flatten(), torch.nn.Linear(2, 7, bias=False))
        with torch.no_grad():
            model[-1].weight.zero_()
            model[-1].weight[0, 0] = 1
            model[-1].weight[1, 1] = 1
        model.eval().requires_grad_(False)
        batch = torch.tensor([[[[1., 2.], [3., 4.]], [[0., 1.], [3., 4.]]],
                              [[[0., 1.], [2., 3.]], [[4., 5.], [2., 1.]]]])
        normal = predict(model, batch)
        outputs = gradcam_batch(model, batch, normal, "0", 0, True, 1e-6, 1e-6)
        self.assertEqual([sorted(maps) for maps, _, _, _ in outputs], [[0], [0, 1]])
        for i, (maps, errors, shape, difference) in enumerate(outputs):
            self.assertFalse(errors)
            self.assertEqual(shape, (1, 2, 2, 2))
            self.assertEqual(difference, 0)
            isolated, _, _, _ = gradcam(model, batch[i:i + 1], normal[i:i + 1], "0",
                                        sorted(maps), 1e-6, 1e-6)
            for target in maps:
                np.testing.assert_array_equal(maps[target], isolated[target])

    def test_gradcam_reports_empty_and_bad_gradients(self):
        activation = torch.ones(1, 2, 4, 4)
        for gradient in (None, -torch.ones_like(activation), torch.full_like(activation, torch.nan)):
            with self.subTest(gradient=gradient), self.assertRaises(ValueError):
                map_from_gradient(activation, gradient)

    def test_occluded_eye_not_perturbed_and_restoration_eligible(self):
        shape = (48, 48)
        raw = {region: np.zeros(shape, bool) for region in REGIONS}
        hmd = np.zeros(shape, bool)
        hmd[8:24, 4:44] = True
        raw["eyes"][11:17, 10:18] = True
        raw["hmd_edge"][23:25, 4:44] = True
        raw["lower_face"][24:38, 14:38] = True
        raw["control"][30:42, :12] = True
        baseline = np.full((*shape, 3), 150, dtype="uint8")
        occluded = baseline.copy()
        occluded[hmd] = 0
        restored = occluded.copy()
        restored[raw["eyes"]] = 150
        masks, _, minimum, area = assign_masks(
            {"Baseline": baseline, "HMD": occluded, "Real_Eyes": restored}, raw, hmd)
        self.assertEqual(int(masks["HMD"]["eyes"].sum()), 0)
        self.assertEqual(int(masks["Real_Eyes"]["eyes"].sum()), 48)
        self.assertGreaterEqual(area, minimum)
        for regions in masks.values():
            for mask in regions.values():
                if mask.sum() >= minimum:
                    selected = centered_area(mask, area)
                    self.assertEqual(int(selected.sum()), area)
                    self.assertFalse(np.any(selected & ~mask))

    def test_interventions_write_only_inside_mask(self):
        rgb = np.arange(36 * 36 * 3, dtype="uint8").reshape(36, 36, 3)
        mask = np.zeros(rgb.shape[:2], bool)
        mask[12:24, 12:24] = True
        for method, changed, _, changed_count, _ in interventions(rgb, mask):
            with self.subTest(method=method):
                np.testing.assert_array_equal(changed[~mask], rgb[~mask])
                self.assertGreater(changed_count, 0)


if __name__ == "__main__":
    unittest.main()

