from numbers import Integral

import cv2
import numpy as np


def analyze_mask(
    mask,
    *,
    use_aspect_ratio=True,
    use_roundness=True,
    use_circularity=True,
    use_sphericity=True,
    roundness_params=None,
    eps=0.001,
    target_dim=384,
):
    if not (np.isfinite(eps) and eps > 0):
        raise ValueError("eps must be > 0 and finite.")
    if isinstance(target_dim, bool) or not isinstance(target_dim, Integral):
        raise TypeError("target_dim must be an integer.")
    if target_dim <= 0:
        raise ValueError("target_dim must be > 0.")
    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a numpy.ndarray.")
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got {mask.ndim}D.")
    cropped = _crop_rows(mask)
    if cropped is None:
        raise ValueError("mask must be binary with values in {0, 1}.")
    mask, top = cropped
    roundness_params = roundness_params or {}
    unknown = set(roundness_params) - {
        "max_dev_thresh",
        "circle_fit_thresh",
        "alpha_ratio",
        "beta_ratio",
    }
    if unknown:
        raise ValueError(f"unknown roundness_params: {sorted(unknown)}.")
    if not all(np.isfinite(v) and v >= 0 for v in roundness_params.values()):
        raise ValueError("roundness_params must be finite and >= 0.")
    # Arrays of one element pass the checks and become numbers of the same type.
    roundness_params = {k: np.ravel(v)[0] for k, v in roundness_params.items()}

    if len(mask) == 0:
        return None

    # Imported here so that importing grainmorph does not load numba.
    from .inscribed import find_inscribed_circle
    from .mask import prepare_mask, restore_coordinates, trace_boundary
    from .metrics import (
        compute_aspect_ratio,
        compute_circularity,
        compute_roundness,
        compute_sphericity,
    )

    mask, scale, offset_x, offset_y = prepare_mask(mask, target_dim, top)
    boundary = trace_boundary(mask)
    inscribed = None
    if use_roundness or use_sphericity:
        inscribed = find_inscribed_circle(mask, boundary=boundary)

    results = {}
    if use_aspect_ratio:
        results["aspect_ratio"] = compute_aspect_ratio(mask, boundary=boundary)
    if use_roundness:
        results["roundness"] = compute_roundness(
            mask, **roundness_params, boundary=boundary, inscribed=inscribed
        )
    if use_circularity:
        results["circularity"] = compute_circularity(mask, boundary=boundary)
    if use_sphericity:
        results["sphericity"] = compute_sphericity(
            mask, eps, boundary=boundary, inscribed=inscribed
        )

    restore_coordinates(results, scale, offset_x, offset_y)
    return results


def _crop_rows(mask):
    """The rows from the first to the last with ones, as uint8, and the index of the
    first; None if a value is neither 0 nor 1.

    An image can be far larger than the particle in it, so only the search for these
    rows reads all of it.
    """
    # Subclasses such as masked arrays are read as plain data.
    mask = np.asarray(mask)
    is_float = mask.dtype.kind == "f"
    if is_float:
        rows, low = mask.max(axis=1, initial=0), mask.min(initial=0)
    elif mask.dtype.kind in "biu":
        # The values of a row OR to 0 or 1 only if each of them is 0 or 1.
        rows = np.bitwise_or.reduce(mask, axis=1)
        low = rows.min(initial=0)
    else:
        return None
    if not (low >= 0 and rows.max(initial=0) <= 1):
        return None

    occupied = np.flatnonzero(rows)
    top, bottom = (occupied[0], occupied[-1] + 1) if len(occupied) > 0 else (0, 0)
    mask = mask[top:bottom]
    if mask.dtype.itemsize == 1:
        return mask.view(np.uint8), int(top)
    ones = mask == 1
    if is_float:
        # OpenCV counts faster but takes only float32 and float64. The code tells
        # float64 from a long double of the same size.
        count = cv2.countNonZero if mask.dtype.char in "fd" else np.count_nonzero
        if np.count_nonzero(ones) < count(mask):
            return None
    return ones.view(np.uint8), int(top)
