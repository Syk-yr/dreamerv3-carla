"""Run with HR's NumPy/OpenCV environment: python test_town12_warp_offline.py PATH_TO_WARP_UTILS.

The large images use a narrow allocation or a read-only broadcast view, not a
multi-gigabyte allocation.  The reference warp uses the identical mask in a
small image, with the affine matrix translated to the corresponding origin.
"""
import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np
try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

HELPER = Path(sys.argv.pop(1)) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else (
    Path(__file__).resolve().parents[1] / 'envs/carla_gym/core/obs_manager/birdview/warp_utils.py'
)


def matrix(angle, src_center, out_center):
    a = math.radians(angle)
    rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    translation = np.array(out_center) - rotation @ np.array(src_center)
    return np.column_stack((rotation, translation))


@unittest.skipIf(cv2 is None, 'OpenCV is not installed')
class MapWarpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('warp_utils_tested', HELPER)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_small_image_unchanged(self):
        image = np.arange(180 * 200, dtype=np.uint8).reshape(180, 200)
        for angle in (0, 37, -81):
            transform = matrix(angle, (80, 90), (64, 64))
            expected = cv2.warpAffine(image, transform, (128, 128)).astype(bool)
            np.testing.assert_array_equal(self.module.warp_map_mask(image, transform, 128), expected)

    def test_oversize_matches_small_reference_and_edges(self):
        small = np.zeros((256, 256), np.uint8)
        small[10:120, 8:92] = 255
        small[70:250, 120:220] = 255
        small[160:175, 0:256] = 255
        large = np.zeros((33000, 256), np.uint8)
        y_offset = 33000 - small.shape[0]
        large[y_offset:] = small
        # Include views at the source edge, partially outside and fully outside.
        for angle, center in ((0, (128, 128)), (37, (128, 128)),
                              (-67, (5, 249)), (0, (255, 255)),
                              (23, (-200, -200))):
            reference_matrix = matrix(angle, center, (64, 64))
            large_matrix = reference_matrix.copy()
            large_matrix[:, 2] -= reference_matrix[:, 1] * y_offset
            expected = cv2.warpAffine(small, reference_matrix, (128, 128)).astype(bool)
            actual = self.module.warp_map_mask(large, large_matrix, 128)
            # OpenCV quantizes affine coefficients, so a translated ROI can
            # differ at a few interpolation boundaries for rotated images.
            different = int(np.count_nonzero(actual != expected))
            self.assertLessEqual(different, 32, (angle, center, different))

    def test_oversize_both_dimensions(self):
        row = np.zeros(33000, dtype=np.uint8)
        row[16000:16050] = 255
        source = np.broadcast_to(row, (33000, 33000))
        ref = np.broadcast_to(row[15900:16156], (256, 256)).copy()
        for angle in (0, 45):
            reference_matrix = matrix(angle, (128, 128), (64, 64))
            transform = reference_matrix.copy()
            transform[:, 2] -= transform[:, :2] @ np.array([15900, 15900])
            expected = cv2.warpAffine(ref, reference_matrix, (128, 128)).astype(bool)
            actual = self.module.warp_map_mask(source, transform, 128)
            self.assertLessEqual(np.count_nonzero(actual != expected), 32)


if __name__ == '__main__':
    unittest.main()
