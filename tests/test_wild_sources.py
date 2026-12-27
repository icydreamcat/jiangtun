"""Offline unit tests for wild internet source parsers and DualSaliencyTeacher fusion math."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from adapters.saliency_teacher import (
    fuse_dual_teacher_maps,
    normalize_prob_map,
    pearson_cc,
    rasterize_box_prior,
)
from adapters.wild_sources import (
    parse_behance_rss_urls,
    parse_crello_text_boxes,
    parse_genposter_boxes,
    parse_poster100k_boxes,
    trim_letterbox_bars,
)


class WildSourcesTests(unittest.TestCase):
    def test_trim_letterbox_bars_removes_4_3_bars(self) -> None:
        arr = np.zeros((360, 480, 3), dtype=np.uint8)
        arr[45:315, :, :] = [180, 120, 60]
        img = Image.fromarray(arr, mode="RGB")
        trimmed = trim_letterbox_bars(img)
        self.assertEqual(trimmed.size[0], 480)
        self.assertLess(trimmed.size[1], 300)
        self.assertGreater(trimmed.size[1], 240)

    def test_parse_behance_rss_urls_dedupes_and_upgrades_to_808(self) -> None:
        xml = """
        <rss><item>
          <desc>https://mir-s3-cdn-cf.behance.net/projects/404/abc.jpg</desc>
          <desc>https://mir-s3-cdn-cf.behance.net/projects/404/abc.jpg</desc>
          <desc>https://mir-s3-cdn-cf.behance.net/projects/808/def.jpg</desc>
        </item></rss>
        """
        urls = parse_behance_rss_urls(xml)
        self.assertEqual(
            urls,
            [
                "https://mir-s3-cdn-cf.behance.net/projects/808/abc.jpg",
                "https://mir-s3-cdn-cf.behance.net/projects/808/def.jpg",
            ],
        )

    def test_parse_poster100k_boxes_normalizes_y1x1y2x2(self) -> None:
        boxes = parse_poster100k_boxes("[[768, 117, 890, 882], [0, 0, 5, 5]]")
        self.assertEqual(len(boxes), 1)
        x0, y0, x1, y1, w = boxes[0]
        self.assertAlmostEqual(x0, 0.117, places=3)
        self.assertAlmostEqual(y0, 0.768, places=3)
        self.assertAlmostEqual(x1, 0.882, places=3)
        self.assertAlmostEqual(y1, 0.890, places=3)
        self.assertEqual(w, 1.0)

    def test_parse_genposter_boxes_reads_psd_size_and_title_weight(self) -> None:
        layers = {
            "layer_name": ["&#wText&#wTitle", "&#wText&#wWeb"],
            "bbox": [[100, 200, 900, 400], [700, 850, 950, 900]],
            "psd_size": [[1000, 1000], [1000, 1000]],
            "font_size": [120.0, 40.0],
        }
        boxes = parse_genposter_boxes(layers)
        self.assertEqual(len(boxes), 2)
        self.assertAlmostEqual(boxes[0][4], 1.0, places=3)
        self.assertLess(boxes[1][4], boxes[0][4])

    def test_parse_crello_text_boxes_filters_to_text_elements(self) -> None:
        row = {
            "canvas_width": 1000,
            "canvas_height": 1000,
            "type": [0, 1, 1],
            "left": [0, 100, 200],
            "top": [0, 100, 500],
            "width": [1000, 600, 400],
            "height": [1000, 120, 80],
            "font_size": [0, 100, 50],
        }
        boxes = parse_crello_text_boxes(row)
        self.assertEqual(len(boxes), 2)
        self.assertAlmostEqual(boxes[0][0], 0.1, places=3)
        self.assertAlmostEqual(boxes[0][4], 1.0, places=3)
        self.assertLess(boxes[1][4], boxes[0][4])

    def test_dual_teacher_fusion_and_box_prior(self) -> None:
        g = 32
        yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
        m_a = np.exp(-0.5 * (((xx - 10) / 4.0) ** 2 + ((yy - 10) / 4.0) ** 2))
        m_b = np.exp(-0.5 * (((xx - 12) / 4.0) ** 2 + ((yy - 10) / 4.0) ** 2))
        self.assertGreater(pearson_cc(m_a, m_b), 0.7)

        b_prior = rasterize_box_prior([(0.2, 0.2, 0.8, 0.35, 1.0)], grid=g)
        self.assertIsNotNone(b_prior)
        fused, agree = fuse_dual_teacher_maps(m_a, m_b, box_prior=b_prior)
        self.assertAlmostEqual(float(fused.sum()), 1.0, places=5)
        self.assertGreater(agree, 0.7)
        self.assertEqual(fused.shape, (g, g))
        self.assertAlmostEqual(float(normalize_prob_map(fused).sum()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
