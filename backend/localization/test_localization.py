"""Synthetic-image tests for the localization prototype.

Run from backend/:  python -m unittest localization.test_localization
"""
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from localization import lesion_segmentation as ls
from localization.cam import BACKEND, cam, features_and_probs, fc_weights, grad_cam, is_healthy, suppress_lesions, tentative_lesions, to_tensor
from localization.combine import combine

SIZE, CENTRE, R = 256, (128, 128), 100
SPOTS = [((100, 100), 12), ((160, 120), 16), ((120, 175), 9)]
GREEN, BROWN, GREY = (60, 140, 50), (120, 70, 30), (128, 128, 128)


def disk(centre, r, size=SIZE):
    yy, xx = np.mgrid[:size, :size]
    return (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 <= r * r


def synthetic(background=GREY, spots=SPOTS, noise=0.0, seed=0):
    img = np.empty((SIZE, SIZE, 3), np.float32)
    img[:] = background
    leaf = disk(CENTRE, R)
    img[leaf] = GREEN
    lesion = np.zeros_like(leaf)
    for c, r in spots:
        d = disk(c, r)
        img[d] = BROWN
        lesion |= d
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), leaf, lesion


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


class LeafMaskTests(unittest.TestCase):
    def test_leaf_mask_includes_lesions(self):
        for bg in (GREY, (200, 190, 170), (170, 160, 210)):   # grey, beige, purple (PlantVillage-like)
            img, leaf, _ = synthetic(bg)
            self.assertGreater(iou(ls.leaf_mask(ls.preprocess(img)), leaf), 0.95, bg)

    def test_exg_index_also_works_on_simple_case(self):
        img, leaf, _ = synthetic()
        self.assertGreater(iou(ls.leaf_mask(ls.preprocess(img), 'exg'), leaf), 0.95)

    def test_brown_background_is_not_leaf(self):
        img, leaf, _ = synthetic((110, 80, 50))   # soil-like
        self.assertGreater(iou(ls.leaf_mask(ls.preprocess(img)), leaf), 0.9)

    def test_fill_holes_and_largest_component(self):
        m = disk((60, 60), 40, 128) & ~disk((60, 60), 10, 128)
        m |= disk((115, 115), 5, 128)
        filled = ls.fill_holes(ls.largest_component(m))
        self.assertTrue(filled[60, 60])
        self.assertFalse(filled[115, 115])


class LesionTests(unittest.TestCase):
    def test_each_method_finds_spots(self):
        img, leaf, lesion = synthetic()
        truth = 100 * lesion.sum() / leaf.sum()
        for method in ls.METHODS:
            seg = ls.segment(img, method)
            self.assertGreater(iou(seg.lesion, lesion), 0.85, method)
            self.assertEqual(len(seg.lesions), 3, method)
            self.assertAlmostEqual(seg.severity, truth, delta=1.5, msg=method)

    def test_healthy_leaf_has_no_lesions(self):
        for method in ls.METHODS:
            img, _, _ = synthetic(spots=[], noise=4.0)
            self.assertLess(ls.segment(img, method).severity, 0.5, method)

    def test_noise_robustness(self):
        img, leaf, lesion = synthetic(noise=8.0, seed=1)
        seg = ls.segment(img)
        self.assertGreater(iou(seg.lesion, lesion), 0.8)
        self.assertEqual(len(seg.lesions), 3)

    def test_clean_mask_removes_specks(self):
        m = np.zeros((200, 200), bool)
        m[50:80, 50:80] = True
        m[150, 150] = m[10, 190] = True
        out = ls.clean_mask(m)
        self.assertTrue(out[65, 65])
        self.assertFalse(out[150, 150] or out[10, 190])

    def test_components_boxes(self):
        m = np.zeros((100, 100), bool)
        m[10:20, 30:50] = True
        m[60:90, 60:70] = True
        comps = ls.components(m)
        self.assertEqual([c.box for c in comps], [(60, 60, 10, 30), (30, 10, 20, 10)])
        self.assertEqual([c.area for c in comps], [300, 200])

    def test_severity(self):
        leaf = np.ones((10, 10), bool)
        lesion = np.zeros_like(leaf)
        lesion[:2] = True
        self.assertAlmostEqual(ls.severity(lesion, leaf), 20.0)
        self.assertEqual(ls.severity(lesion, np.zeros_like(leaf)), 0.0)

    def test_otsu_threshold_separates_two_modes(self):
        v = np.r_[np.full(500, 10.0), np.full(500, 50.0)]
        t = ls.otsu_threshold(v)
        self.assertTrue(10 < t < 50)

    def test_preprocess_never_upscales(self):
        self.assertEqual(ls.preprocess(np.zeros((100, 80, 3), np.uint8)).shape, (100, 80, 3))
        self.assertEqual(ls.preprocess(np.zeros((1024, 600, 3), np.uint8)).shape[:2], (512, 300))


class CamTests(unittest.TestCase):
    def test_cam_formula(self):
        rng = np.random.default_rng(0)
        f = rng.random((512, 4, 4)).astype(np.float32)
        w = rng.normal(size=512).astype(np.float32)
        manual = np.maximum((w[:, None, None] * f).sum(0), 0)
        np.testing.assert_allclose(cam(f, w), manual / manual.max(), rtol=1e-5)
        self.assertEqual(cam(f, w, (128, 96)).shape, (96, 128))
        self.assertFalse(cam(f, -np.abs(w) * 0 - 1).any())   # all-negative -> zeros, no NaN

    def test_tentative_only_when_uncertain_healthy(self):
        for healthy, uncertain in ((True, True), (True, False), (False, True), (False, False)):
            p = {'healthy': healthy, 'uncertain': uncertain}
            self.assertEqual(tentative_lesions(p), healthy and uncertain)
            self.assertFalse(tentative_lesions(p) and suppress_lesions(p))

    def test_is_healthy(self):
        self.assertTrue(is_healthy('Tomato___healthy'))
        self.assertFalse(is_healthy('Tomato___Early_blight'))

    @unittest.skipUnless((BACKEND / 'best_model.pth').exists(), 'model weights unavailable')
    def test_real_model_features_match_forward_and_gradcam(self):
        from localization.cam import load_model
        net = load_model().network
        img, _, _ = synthetic()
        x = to_tensor(img)
        feats, probs = features_and_probs(net, x)
        self.assertEqual(feats.shape, (1, 512, 4, 4))
        with torch.inference_mode():
            ref = net(x).softmax(1).numpy()
        np.testing.assert_allclose(probs, ref, atol=1e-6)
        c = int(probs.argmax())
        w, _ = fc_weights(net)
        # GAP + single FC: Grad-CAM weights are w[c]/(h*w) -> same map after normalisation.
        np.testing.assert_allclose(grad_cam(net, x, c), cam(feats, w[c]), atol=1e-4)


class CombineTests(unittest.TestCase):
    def setUp(self):
        self.leaf = np.ones((100, 100), bool)
        self.lesion = np.zeros((100, 100), bool)
        self.lesion[10:20, 10:20] = True      # in the hot area
        self.lesion[80:90, 80:90] = True      # in the cold area
        self.cam = np.zeros((100, 100), np.float32)
        self.cam[:50, :50] = 1.0
        self.cam[15:20, :] = 0.0              # part of the first lesion is cold

    def test_healthy_prediction_draws_nothing(self):
        out = combine(self.lesion, self.leaf, self.cam, healthy=True)
        self.assertFalse(out.lesion.any())
        self.assertEqual(out.severity, 0.0)

    def test_component_mode_keeps_whole_hot_component(self):
        out = combine(self.lesion, self.leaf, self.cam, healthy=False, thr=0.4, mode='component')
        self.assertEqual(int(out.lesion.sum()), 100)     # first lesion whole, second dropped
        self.assertTrue(out.lesion[18, 15])
        self.assertEqual(len(out.rejected), 1)

    def test_pixel_mode_is_intersection(self):
        out = combine(self.lesion, self.leaf, self.cam, healthy=False, thr=0.4, mode='pixel')
        np.testing.assert_array_equal(out.lesion, self.lesion & (self.cam > 0.4))
        self.assertAlmostEqual(out.severity, 0.5)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            combine(self.lesion, self.leaf, np.zeros((10, 10), np.float32), healthy=False)


class EvalToolTests(unittest.TestCase):
    def test_metrics(self):
        from localization.eval_dice import metrics
        gt = np.zeros((10, 10), bool); gt[:5] = True
        pred = np.zeros_like(gt); pred[:5, :5] = True
        m = metrics(pred, gt)
        self.assertAlmostEqual(m['iou'], 0.5)
        self.assertAlmostEqual(m['dice'], 2 / 3)
        self.assertAlmostEqual(m['acc'], 0.75)
        self.assertEqual(metrics(np.zeros_like(gt), np.zeros_like(gt))['dice'], 1.0)

    def test_labelme_shapes(self):
        from localization.labelme_to_mask import shapes_to_masks
        data = {'imageHeight': 50, 'imageWidth': 60, 'shapes': [
            {'label': 'yaprak', 'shape_type': 'rectangle', 'points': [[5, 5], [54, 44]]},
            {'label': 'lezyon', 'shape_type': 'polygon', 'points': [[10, 10], [20, 10], [20, 20], [10, 20]]},
            {'label': 'lezyon', 'shape_type': 'circle', 'points': [[40, 30], [44, 30]]}]}
        lesion, leaf = shapes_to_masks(data)
        self.assertEqual(lesion.shape, (50, 60))
        self.assertTrue(lesion[15, 15] and lesion[30, 40] and not lesion[40, 10])
        self.assertTrue(leaf[40, 10] and not leaf[2, 2])
        self.assertEqual(int((lesion[10:21, 10:21] > 0).sum()), 121)


if __name__ == '__main__':
    unittest.main()
