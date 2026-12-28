"""Affine warping of map masks that exceed OpenCV's image-size limit."""

import cv2 as cv
import numpy as np


def warp_map_mask(source, matrix, size):
    """Warp arrays or disk-backed datasets; read only the visible HDF5 region."""
    scale = float(np.hypot(matrix[0, 0], matrix[0, 1]))
    downsampling = scale < 0.95
    if isinstance(source, np.ndarray) and max(source.shape[:2]) < 32767:
        if downsampling:
            src = (source > 0).astype(np.uint8) * 255
            return (cv.warpAffine(src, matrix, (size, size), flags=cv.INTER_AREA) > 0)
        return cv.warpAffine(source, matrix, (size, size)).astype(bool)

    inverse = np.linalg.inv(np.vstack((matrix, [0, 0, 1])))[:2]
    corners = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float64)
    corners = corners @ inverse[:, :2].T + inverse[:, 2]
    # Include interpolation neighbours around the entire inverse-warped view.
    pad = max(5, int(np.ceil(5.0 / max(scale, 0.1))))
    x0, y0 = np.floor(corners.min(axis=0)).astype(np.int64) - pad
    x1, y1 = np.ceil(corners.max(axis=0)).astype(np.int64) + pad
    height, width = source.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((size, size), dtype=bool)

    roi_matrix = matrix.copy()
    roi_matrix[:, 2] += matrix[:, :2] @ np.array([x0, y0])
    roi = np.asarray(source[y0:y1, x0:x1], dtype=np.uint8)
    if downsampling:
        roi = (roi > 0).astype(np.uint8) * 255
        return (cv.warpAffine(roi, roi_matrix, (size, size), flags=cv.INTER_AREA) > 0)
    return cv.warpAffine(roi, roi_matrix, (size, size)).astype(bool)


#     road_mask, self._road = self.warp_affine_large_blocks(self._road, M_warp, self._width)
#     lane_mask_all, self._lane_marking_all = self.warp_affine_large_blocks(
#         self._lane_marking_all, M_warp, self._width)
#     lane_mask_broken, self._lane_marking_white_broken = self.warp_affine_large_blocks(
#         self._lane_marking_white_broken, M_warp, self._width)
