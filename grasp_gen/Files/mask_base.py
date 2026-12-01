"""
mask_base.py
------------
Generic mask-provider interface.

A mask provider takes an input BGR image (one or several objects) and
returns a list of binary object masks at *source resolution*:

    masks = provider.get_masks(image_bgr)  # each (H, W) uint8, 255 = object

The grasp pipeline consumes these masks without caring how they were
produced (SAM, OpenCV, manual files, a custom neural net, ...).

To add your own method, subclass ``MaskProvider`` and register it:

    from mask_base import MaskProvider, register_mask_provider

    @register_mask_provider("my_method")
    class MyProvider(MaskProvider):
        def get_masks(self, image_bgr):
            ...

    provider = get_mask_provider("my_method", my_arg=1)
"""

from abc import ABC, abstractmethod

import cv2
import numpy as np


class MaskProvider(ABC):
    """Pluggable segmentation backend."""

    name = "base"

    @abstractmethod
    def get_masks(self, image_bgr: np.ndarray) -> list:
        """Return binary masks (255 = object) at source resolution."""
        raise NotImplementedError


_MASK_REGISTRY = {}


def register_mask_provider(name: str):
    """Decorator registering a MaskProvider subclass under ``name``."""
    def decorator(cls):
        _MASK_REGISTRY[name] = cls
        cls.name = name
        return cls
    return decorator


def get_mask_provider(name: str, **kwargs) -> MaskProvider:
    """Instantiate a registered provider by name.

    Built-in provider modules (``mask_opencv``, ``mask_sam``) are imported
    lazily on first miss, so ``from mask_base import get_mask_provider``
    alone is enough for the standard methods."""
    if name not in _MASK_REGISTRY:
        for _module in ("mask_opencv", "mask_sam", "mask_sam2"):
            try:
                __import__(_module)
            except ImportError:
                pass
    try:
        cls = _MASK_REGISTRY[name]
    except KeyError:
        available = sorted(_MASK_REGISTRY) or ["<none registered>"]
        raise ValueError(
            f"Unknown mask provider {name!r}. Available: {available}"
        ) from None
    return cls(**kwargs)


@register_mask_provider("from_file")
class FromFileProvider(MaskProvider):
    """Use user-supplied mask image files (one file per object)."""

    def __init__(self, mask_paths=None, files=None):
        paths = mask_paths if mask_paths is not None else files
        if paths is None:
            paths = []
        elif isinstance(paths, str):
            paths = [paths]
        self.mask_paths = list(paths)

    def get_masks(self, image_bgr: np.ndarray) -> list:
        return masks_from_file(self.mask_paths, image_bgr.shape[:2])


def list_mask_providers() -> list:
    """Return sorted names of registered providers."""
    # Always import the built-in modules: ``from_file`` is registered by
    # this very module, so a "not yet loaded" check would be wrong.
    for _module in ("mask_opencv", "mask_sam", "mask_sam2"):
        try:
            __import__(_module)
        except ImportError:
            pass
    return sorted(_MASK_REGISTRY)


def masks_from_file(mask_paths: list, source_shape: tuple) -> list:
    """Load user-supplied mask files (any size) to source resolution.

    Accepted formats: binary images where either white or black is the
    object. Heuristic: the smaller area polarity is treated as the object,
    so both "black object on white" (pipeline convention) and "white
    object on black" files work.
    """
    source_h, source_w = int(source_shape[0]), int(source_shape[1])
    masks = []
    for path in mask_paths:
        loaded = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if loaded is None:
            raise FileNotFoundError(f"Mask file not found or unreadable: {path}")
        if loaded.shape[:2] != (source_h, source_w):
            loaded = cv2.resize(
                loaded, (source_w, source_h), interpolation=cv2.INTER_NEAREST
            )
        _, binary = cv2.threshold(loaded, 127, 255, cv2.THRESH_BINARY)
        # Force "255 = object"
        white_count = int(np.count_nonzero(binary == 255))
        black_count = int(binary.size - white_count)
        if black_count < white_count:
            binary = 255 - binary
        masks.append(binary)
    return masks
