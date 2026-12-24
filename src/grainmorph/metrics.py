import math

import cv2
import numpy as np

from .inscribed import find_inscribed_circle
from .jit import jit
from .mask import trace_boundary
from .wadell.corner import compute_corner_radii
from .wadell.discretize import discretize_boundary, orient_boundary
from .wadell.smoothing import smooth_boundary


def compute_aspect_ratio(mask, *, boundary=None):
    if boundary is None:
        boundary = trace_boundary(mask)
    # Equivalent ellipse of the pixel squares: same area and second moments. Each
    # pixel adds 1/12 of variance along each axis.
    m = cv2.moments(mask, binaryImage=True)
    xx = m["mu20"] / m["m00"] + 1 / 12
    yy = m["mu02"] / m["m00"] + 1 / 12
    xy = m["mu11"] / m["m00"]
    low, high = np.linalg.eigvalsh(np.array([[xx, xy], [xy, yy]]))
    major, minor = 4 * math.sqrt(high), 4 * math.sqrt(low)
    theta = 0.5 * math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"])
    cos, sin = math.cos(theta), math.sin(theta)

    # Contour points are pixel centers; the outline is half a pixel further out.
    u0, u1, v0, v1 = _measure_extent(boundary, cos, sin)
    corners = (
        (u0 - 0.5, v0 - 0.5),
        (u1 + 0.5, v0 - 0.5),
        (u1 + 0.5, v1 + 0.5),
        (u0 - 0.5, v1 + 0.5),
    )

    return {
        "val": major / minor,
        "ellipse": {
            "major": major,
            "minor": minor,
            "x": m["m10"] / m["m00"],
            "y": m["m01"] / m["m00"],
            "angle": math.degrees(theta),
            "bbox": [[u * cos - v * sin, u * sin + v * cos] for u, v in corners],
        },
    }


@jit
def _measure_extent(points, cos, sin):
    """Lowest and highest coordinate along the axis at that angle and across it."""
    u0 = v0 = np.inf
    u1 = v1 = -np.inf
    for i in range(len(points)):
        x, y = points[i, 0], points[i, 1]
        u, v = x * cos + y * sin, y * cos - x * sin
        u0, u1 = min(u0, u), max(u1, u)
        v0, v1 = min(v0, v), max(v1, v)
    return u0, u1, v0, v1


def compute_roundness(
    mask,
    max_dev_thresh=0.3,
    circle_fit_thresh=0.995,
    alpha_ratio=0.05,
    beta_ratio=0.001,
    *,
    boundary=None,
    inscribed=None,
):
    if boundary is None:
        boundary = trace_boundary(mask)
    if len(boundary) < 3:
        return None

    smoothed = smooth_boundary(boundary, alpha_ratio, beta_ratio)
    # Plain floats: another number type would compile the function again.
    keypoints = discretize_boundary(orient_boundary(smoothed), float(max_dev_thresh))
    if len(keypoints) < 3:
        return None

    if inscribed is None:
        inscribed = find_inscribed_circle(mask)
    radii = compute_corner_radii(
        keypoints,
        inscribed["r"],
        np.array([inscribed["x"], inscribed["y"]]),
        float(circle_fit_thresh),
    )
    if len(radii) == 0:
        return None

    return {"val": _clip_to_unit(radii.sum() / len(radii) / inscribed["r"])}


def compute_circularity(mask, *, boundary=None):
    if boundary is None:
        boundary = trace_boundary(mask)
    # The chain runs through pixel centers, half a pixel inside the outline; the
    # outward offset of a closed curve by d adds 2 * pi * d to its length.
    perimeter = _measure_smoothed(boundary) + np.pi
    area = np.count_nonzero(mask)
    return {"val": _clip_to_unit(4.0 * np.pi * area / perimeter**2)}


@jit
def _measure_smoothed(points):
    # A light Gaussian along the chain removes the pixel staircase, whose length
    # depends on the edge direction. Beyond 9 steps its weight is below 1e-17.
    num = len(points)
    reach = min(9, num // 2)
    weight = np.exp(-0.5 * np.arange(reach + 1.0) ** 2)
    if 2 * reach == num:
        # The opposite point is reached both ways but counts once.
        weight[reach] /= 2
    weight /= weight[0] + 2 * weight[1:].sum()

    length = 0.0
    x0 = y0 = x1 = y1 = 0.0
    for i in range(num + 1):
        k = i % num
        x, y = weight[0] * points[k, 0], weight[0] * points[k, 1]
        for lag in range(1, reach + 1):
            before, after = k - lag, k + lag
            if before < 0:
                before += num
            if after >= num:
                after -= num
            x += weight[lag] * (points[before, 0] + points[after, 0])
            y += weight[lag] * (points[before, 1] + points[after, 1])
        x0, y0, x1, y1 = x1, y1, x, y
        if i > 0:
            length += math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
    return length


def compute_sphericity(mask, eps, *, boundary=None, inscribed=None):
    if boundary is None:
        boundary = trace_boundary(mask)
    (x, y), r = cv2.minEnclosingCircle(cv2.convexHull(boundary))
    if r < eps:
        return None

    if inscribed is None:
        inscribed = find_inscribed_circle(mask)
    return {
        "val": _clip_to_unit(inscribed["r"] / r),
        "inscribed": inscribed,
        "enclosing": {"x": x, "y": y, "r": r},
    }


def _clip_to_unit(value):
    return float(min(max(value, 0.0), 1.0))
