"""
utils.py
--------
Shared geometry helpers and mask cleanup.
"""

import math

import cv2
import numpy as np

from config import (
    MASK_CLEANUP_MODE,
    MASK_MIN_COMPONENT_AREA,
    MASK_MORPH_KERNEL_SIZE,
)


def distance(p1, p2):
    """Euclidean distance between two 2-D points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def calc_angle(p1, p2):
    """Angle (degrees, 0-180) of the line from *p2* to *p1*."""
    angle = math.degrees(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
    if angle < 0:
        angle += 180
    return angle


def angle_diff(a, b):
    """Smallest angular difference between two angles (0-180 range)."""
    d = abs(a - b) % 180
    return min(d, 180 - d)


def sanitize_mask(image_array, mode=None):
    """Clean a black-object/white-background mask.

    ``"light"`` removes only tiny specks and applies a small closing
    while keeping legitimate disconnected object parts. ``"none"``
    returns the input unchanged.
    """
    selected_mode = (MASK_CLEANUP_MODE if mode is None else mode).lower()
    if selected_mode not in {"none", "light"}:
        raise ValueError("mode must be 'none' or 'light'")

    if image_array.ndim == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_array

    if selected_mode == "none":
        return image_array.copy()

    object_mask = (gray < 128).astype(np.uint8) * 255
    kernel_size = max(1, int(MASK_MORPH_KERNEL_SIZE))
    if kernel_size > 1:
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        object_mask = cv2.morphologyEx(
            object_mask, cv2.MORPH_CLOSE, kernel, iterations=1
        )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        object_mask, connectivity=8
    )
    clean_object = np.zeros_like(object_mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= MASK_MIN_COMPONENT_AREA:
            clean_object[labels == label] = 255
    clean_mask = cv2.bitwise_not(clean_object)

    if image_array.ndim == 3:
        return cv2.cvtColor(clean_mask, cv2.COLOR_GRAY2BGR)
    return clean_mask
