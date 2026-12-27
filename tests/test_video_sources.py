"""Offline unit tests for zero-disk video streaming parsers and motion energy."""

from __future__ import annotations

import unittest

import numpy as np

from adapters.video_sources import (
    compute_motion_energy_map,
    gaussian_blur_prob_map,
    parse_saltempto_gaze_csv,
)


class VideoSourcesTests(unittest.TestCase):
    def test_parse_saltempto_gaze_csv_and_blur(self) -> None:
        csv_text = (
            "time,left_x,left_y,left_p,right_x,right_y,right_p\n"
            "600.0,960.0,540.0,4.0,960.0,540.0,4.0\n"
            "610.0,970.0,545.0,4.0,965.0,542.0,4.0\n"
            "1100.0,200.0,200.0,4.0,200.0,200.0,4.0\n"
        )
        hists = parse_saltempto_gaze_csv(csv_text, [600.0, 1100.0, 2500.0], grid=32)
        self.assertEqual(len(hists), 3)
        self.assertEqual(float(hists[0].sum()), 2.0)
        self.assertEqual(float(hists[1].sum()), 1.0)
        self.assertEqual(float(hists[2].sum()), 0.0)

        p0 = gaussian_blur_prob_map(hists[0], sigma=1.5)
        self.assertIsNotNone(p0)
        self.assertAlmostEqual(float(p0.sum()), 1.0, places=5)
        self.assertIsNone(gaussian_blur_prob_map(hists[2]))

    def test_compute_motion_energy_map_detects_moving_patch(self) -> None:
        prev_rgb = np.full((128, 128, 3), 30, dtype=np.uint8)
        cur_rgb = prev_rgb.copy()
        cur_rgb[20:60, 80:120] = 240
        prob, mean_dl = compute_motion_energy_map(prev_rgb, cur_rgb, grid=32)
        self.assertGreater(mean_dl, 0.05)
        self.assertAlmostEqual(float(prob.sum()), 1.0, places=5)
        # Peak energy should be in top-right quadrant
        self.assertGreater(float(prob[:16, 16:].sum()), 0.8)


if __name__ == "__main__":
    unittest.main()
