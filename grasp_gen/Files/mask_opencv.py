"""
mask_opencv.py
--------------
Classical OpenCV mask providers (no neural networks needed).

* ``color_keying`` - remove a uniform background colour in HSV space.
  Best on green-screen / tabletop setups. Each connected component
  becomes one mask.
* ``grabcut`` - single object near the image centre, arbitrary background.
* ``watershed`` - multiple high-contrast objects, arbitrary background.

Example:
    provider = get_mask_provider("color_keying")
    masks = provider.get_masks(image_bgr)  # each (H, W) uint8, 255 = object
"""

import cv2
import numpy as np

from mask_base import MaskProvider, register_mask_provider


def largest_component(binary: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component of a binary mask."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num <= 1:
        return binary
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8) * 255


def _split_components(combined: np.ndarray, min_area: int) -> list:
    """Split a foreground mask into per-object connected components."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        combined, connectivity=8
    )
    return [
        (labels == i).astype(np.uint8) * 255
        for i in range(1, num)
        if stats[i, cv2.CC_STAT_AREA] >= min_area
    ]


def apply_color_keying(img: np.ndarray, lower: np.ndarray,
                       upper: np.ndarray) -> np.ndarray:
    """Remove background pixels in HSV ``[lower, upper]`` (V_min=0
    also catches shadows, which keep hue but drop in value).

    Returns binary mask: 255 = object, 0 = background.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    object_mask = cv2.bitwise_not(cv2.inRange(hsv, lower, upper))

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_OPEN, k_open,
                                   iterations=2)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8, 8))
    object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_CLOSE, k_close,
                                   iterations=2)

    k_open2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
    object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_OPEN, k_open2,
                                   iterations=1)
    return object_mask


def apply_grabcut(img: np.ndarray, border_frac: float = 0.10) -> np.ndarray:
    """Isolate a single foreground object with OpenCV GrabCut.

    The outermost ``border_frac`` of the image is definite background.
    Returns binary mask: 255 = object, 0 = background.
    """
    height, width = img.shape[:2]
    margin = max(1, int(min(height, width) * border_frac))
    rect = (margin, margin, width - 2 * margin, height - 2 * margin)

    gc_mask = np.zeros((height, width), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(img, gc_mask, rect, bgd_model, fgd_model,
                5, cv2.GC_INIT_WITH_RECT)
    foreground = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    return largest_component(foreground)


def apply_watershed(img: np.ndarray, min_area: int = 500) -> list:
    """Segment multiple objects via Otsu + distance-transform watershed.

    Returns a list of binary masks (255 = object), one per detected region.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh_inv = cv2.threshold(blur, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, thresh_nor = cv2.threshold(blur, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = (thresh_inv if cv2.countNonZero(thresh_inv)
              <= cv2.countNonZero(thresh_nor) else thresh_nor)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    dist_n = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
    _, sure_fg = cv2.threshold(dist_n, 0.4, 1.0, cv2.THRESH_BINARY)
    sure_fg = (sure_fg * 255).astype(np.uint8)

    unknown = cv2.subtract(sure_bg, sure_fg)

    num_markers, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(img.copy(), markers)

    masks = []
    for label in range(2, num_markers + 1):
        obj = np.where(markers == label, 255, 0).astype(np.uint8)
        if cv2.countNonZero(obj) >= min_area:
            obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, kernel, iterations=2)
            masks.append(obj)
    return masks


@register_mask_provider("color_keying")
class ColorKeyingProvider(MaskProvider):
    """Remove a uniform background colour; one mask per component."""

    def __init__(self, hsv_lower=(30, 25, 0), hsv_upper=(95, 255, 255),
                 min_area: int = 300, single_object: bool = False):
        self.hsv_lower = np.asarray(hsv_lower, dtype=np.uint8)
        self.hsv_upper = np.asarray(hsv_upper, dtype=np.uint8)
        self.min_area = int(min_area)
        self.single_object = bool(single_object)

    def get_masks(self, image_bgr: np.ndarray) -> list:
        combined = apply_color_keying(image_bgr, self.hsv_lower,
                                      self.hsv_upper)
        if self.single_object:
            return [largest_component(combined)]
        return _split_components(combined, self.min_area)


@register_mask_provider("grabcut")
class GrabCutProvider(MaskProvider):
    """Single object near the image centre, arbitrary background."""

    def __init__(self, border_frac: float = 0.10):
        self.border_frac = float(border_frac)

    def get_masks(self, image_bgr: np.ndarray) -> list:
        return [apply_grabcut(image_bgr, self.border_frac)]


@register_mask_provider("watershed")
class WatershedProvider(MaskProvider):
    """Multiple high-contrast objects, arbitrary background."""

    def __init__(self, min_area: int = 500, single_object: bool = False):
        self.min_area = int(min_area)
        self.single_object = bool(single_object)

    def get_masks(self, image_bgr: np.ndarray) -> list:
        masks = apply_watershed(image_bgr, self.min_area)
        if self.single_object and masks:
            masks = [max(masks, key=cv2.countNonZero)]
        return masks
