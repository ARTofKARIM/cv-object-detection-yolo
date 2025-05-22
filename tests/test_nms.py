"""Tests for NMS."""
import unittest
import numpy as np
from src.nms import compute_iou, non_max_suppression

class TestIoU(unittest.TestCase):
    def test_perfect_overlap(self):
        box = [0, 0, 10, 10]
        self.assertAlmostEqual(compute_iou(box, box), 1.0)

    def test_no_overlap(self):
        self.assertAlmostEqual(compute_iou([0,0,5,5], [10,10,15,15]), 0.0)

class TestNMS(unittest.TestCase):
    def test_basic_nms(self):
        dets = np.array([[0,0,10,10,0.9,0], [1,1,11,11,0.8,0], [50,50,60,60,0.7,1]])
        result = non_max_suppression(dets, conf_threshold=0.5, nms_threshold=0.3)
        self.assertEqual(len(result), 2)

if __name__ == "__main__":
    unittest.main()
