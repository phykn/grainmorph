import cv2
import numpy as np

from .wadell.corner import compute_corner_radii
from .wadell.discretize import discretize_boundary, orient_boundary
from .wadell.smoothing import smooth_boundary


def compute_aspect_ratio(mask):
    # Equivalent ellipse of the pixel squares: same area and second moments. Each
    # pixel adds 1/12 of variance along each axis.
    m = cv2.moments(mask, binaryImage=True)
    cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    minor, major = 4.0 * np.sqrt(np.linalg.eigvalsh(cov + np.eye(2) / 12))
    theta = 0.5 * np.arctan2(2.0 * m["mu11"], m["mu20"] - m["mu02"])
    axes = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    projected = contours[0].reshape(-1, 2) @ axes
    # Contour points are pixel centers; the outline is half a pixel further out.
    low, high = projected.min(axis=0) - 0.5, projected.max(axis=0) + 0.5
    corners = [
        [low[0], low[1]],
        [high[0], low[1]],
        [high[0], high[1]],
        [low[0], high[1]],
    ]

    return {
        "val": float(major / minor),
        "ellipse": {
            "major": float(major),
            "minor": float(minor),
            "x": m["m10"] / m["m00"],
            "y": m["m01"] / m["m00"],
            "angle": float(np.degrees(theta)),
            "bbox": (np.array(corners) @ axes.T).tolist(),
        },
    }


def compute_roundness(
    mask,
    max_dev_thresh=0.3,
    circle_fit_thresh=0.995,
    alpha_ratio=0.05,
    beta_ratio=0.001,
):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boundary = contours[0].reshape(-1, 2).astype(np.float64)
    if len(boundary) < 3:
        return None

    smoothed = smooth_boundary(boundary, alpha_ratio, beta_ratio)
    keypoints = discretize_boundary(orient_boundary(smoothed), max_dev_thresh)
    if len(keypoints) < 3:
        return None

    inscribed = find_inscribed_circle(mask)
    radii = compute_corner_radii(
        keypoints,
        inscribed["r"],
        np.array([inscribed["x"], inscribed["y"]]),
        circle_fit_thresh,
    )
    if len(radii) == 0:
        return None

    return {"val": float(np.clip(np.mean(radii) / inscribed["r"], 0.0, 1.0))}


def compute_circularity(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = contours[0].reshape(-1, 2).astype(np.float64)
    num = len(points)
    # A light Gaussian along the chain removes the pixel staircase, whose length
    # depends on the edge direction.
    lag = np.minimum(np.arange(num), num - np.arange(num))
    kernel = np.exp(-0.5 * lag**2)
    smoothed = np.fft.ifft(
        np.fft.fft(points, axis=0) * np.fft.fft(kernel / kernel.sum())[:, None], axis=0
    ).real
    # The chain runs through pixel centers, half a pixel inside the outline; the
    # outward offset of a closed curve by d adds 2 * pi * d to its length.
    perimeter = np.linalg.norm(np.roll(smoothed, -1, axis=0) - smoothed, axis=1).sum()
    perimeter += np.pi
    area = np.count_nonzero(mask)
    return {"val": float(np.clip(4.0 * np.pi * area / perimeter**2, 0.0, 1.0))}


def compute_sphericity(mask, eps):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (x, y), r = cv2.minEnclosingCircle(cv2.convexHull(contours[0]))
    if r < eps:
        return None

    inscribed = find_inscribed_circle(mask)
    return {
        "val": float(np.clip(inscribed["r"] / r, 0.0, 1.0)),
        "inscribed": inscribed,
        "enclosing": {"x": x, "y": y, "r": r},
    }


def find_inscribed_circle(mask):
    # Doubling the grid moves pixel centers to quarter pixels, and averaging tied
    # neighbors reaches half pixels, which matters for straight edges. Padding
    # makes the image border count as background.
    fine = cv2.resize(mask, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    dist = cv2.distanceTransform(np.pad(fine, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ys, xs = np.nonzero(dist == dist.max())
    # A symmetric shape ties around its middle, so the tied pixels next to their
    # mean average to it. Separate tied regions, as in a dumbbell, leave none
    # there; then the tied pixel nearest the centroid is used.
    near = (np.abs(ys - ys.mean()) <= 1) & (np.abs(xs - xs.mean()) <= 1)
    if not near.any():
        m = cv2.moments(fine, binaryImage=True)
        cx, cy = m["m10"] / m["m00"] + 1, m["m01"] / m["m00"] + 1
        near = np.argmin(np.square(ys - cy) + np.square(xs - cx))
    y, x = ys[near].mean(), xs[near].mean()
    # Fine pixel i, counted after the pad, is centered at (i - 1) / 2 - 0.25.
    return {
        "x": float(x - 1) / 2 - 0.25,
        "y": float(y - 1) / 2 - 0.25,
        "r": float(dist.max()) / 2,
    }
