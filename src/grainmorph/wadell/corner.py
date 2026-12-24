import math

import numpy as np
from numba import objmode

from ..jit import jit


@jit
def compute_corner_radii(keypoints, r_max, r_max_pos, circle_fit_thresh):
    convex = _select_convex_points(keypoints)
    convex = convex.astype(np.float32).astype(np.float64)
    keypoints = keypoints.astype(np.float32).astype(np.float64)
    num = len(convex)
    dist_cumsum = np.zeros(num + 1)
    for i in range(num):
        dist_cumsum[i + 1] = dist_cumsum[i] + _distance(convex[i], r_max_pos)

    radii = np.empty(num // 3)
    count = 0
    start = 0
    while start + 3 <= num:
        sizes = np.arange(3, num - start + 1)
        radius, center = _fit_circles(convex[start:], sizes)
        # The longest run of points that lies on one circle makes the corner.
        found = 0
        for i in range(len(sizes) - 1, -1, -1):
            dist_mean = (dist_cumsum[start + sizes[i]] - dist_cumsum[start]) / sizes[i]
            if (
                1e-06 < radius[i] < r_max
                and _distance(center[i], r_max_pos) < dist_mean
                and _is_clear(keypoints, center[i], radius[i], circle_fit_thresh)
            ):
                radii[count] = radius[i]
                count += 1
                found = sizes[i]
                break
        start += max(found, 1)

    return radii[:count]


@jit
def _is_clear(keypoints, center, radius, circle_fit_thresh):
    for i in range(len(keypoints)):
        if not _distance(keypoints[i], center) / radius > circle_fit_thresh:
            return False
    return True


@jit
def _distance(a, b):
    dx, dy = a[0] - b[0], a[1] - b[1]
    return math.sqrt(dx * dx + dy * dy)


@jit
def _select_convex_points(keypoints):
    num = len(keypoints)
    angle = np.empty(num)
    signed_area = 0.0
    for i in range(num):
        x, y = keypoints[i, 0], keypoints[i, 1]
        after = (i + 1) % num
        dx0, dy0 = x - keypoints[i - 1, 0], y - keypoints[i - 1, 1]
        dx1, dy1 = keypoints[after, 0] - x, keypoints[after, 1] - y
        angle[i] = math.atan2(dx0 * dy1 - dy0 * dx1, dx0 * dx1 + dy0 * dy1)
        signed_area += x * keypoints[after, 1] - y * keypoints[after, 0]
    if signed_area < 0.0:
        angle = -angle

    concave = np.flatnonzero(angle < 0.0)
    first = concave[0] if len(concave) > 0 else np.argmin(angle)
    order = (np.arange(num) + first) % num
    return keypoints[order[angle[order] > 0.0]]


@jit
def _fit_circles(points, sizes):
    """Least-squares circles through the first points, one for each ascending size."""
    radius = np.empty(len(sizes))
    center = np.empty((len(sizes), 2))
    # Moments are taken relative to the first point so the centered sums stay
    # accurate for short prefixes. The exponent 3.0 calls pow as NumPy does: the last
    # bit decides whether a circle through three points clears them at a threshold of 1.
    x0, y0 = np.float64(points[0, 0]), np.float64(points[0, 1])
    sx = sy = sxx = sxy = syy = sxxx = sxxy = sxyy = syyy = 0.0
    done = 0
    for i in range(len(sizes)):
        n = sizes[i]
        for k in range(done, n):
            x, y = points[k, 0] - x0, points[k, 1] - y0
            sx += x
            sy += y
            sxx += x * x
            sxy += x * y
            syy += y * y
            sxxx += x**3.0
            sxxy += x * x * y
            sxyy += x * y * y
            syyy += y**3.0
        done = n

        mx = sx / n
        my = sy / n
        suu = sxx - n * mx * mx
        suv = sxy - n * mx * my
        svv = syy - n * my * my
        suuu = sxxx - 3 * mx * sxx + 2 * n * mx**3.0
        svvv = syyy - 3 * my * syy + 2 * n * my**3.0
        suuv = sxxy - my * sxx - 2 * mx * sxy + 2 * n * mx * mx * my
        suvv = sxyy - mx * syy - 2 * my * sxy + 2 * n * mx * my * my

        det = suu * svv - suv * suv
        # Nearly collinear prefixes make the normal equations ill-conditioned.
        if det <= 1e-06 * (suu + svv) ** 2:
            prefix = points[:n].copy()
            # Left to Python: numba's lstsq needs SciPy.
            with objmode(r="float64", c="float64[::1]"):
                r, c = _fit_circle(prefix)
            radius[i] = r
            center[i] = c
            continue

        rhs_u = 0.5 * (suuu + suvv)
        rhs_v = 0.5 * (suuv + svvv)
        uc = (svv * rhs_u - suv * rhs_v) / det
        vc = (suu * rhs_v - suv * rhs_u) / det
        radius[i] = math.sqrt(uc * uc + vc * vc + (suu + svv) / n)
        center[i, 0] = uc + mx + x0
        center[i, 1] = vc + my + y0

    return radius, center


def _fit_circle(points):
    points = points.astype(np.float64)
    low = points.min(axis=0)
    high = points.max(axis=0)
    scale = 0.5 * (high - low).max()
    if scale < 1e-12:
        return 0.0, points[0]

    offset = (high + low) * 0.5
    normed = (points - offset) / scale
    design = np.column_stack([normed, np.ones(len(normed))])
    solution, *_ = np.linalg.lstsq(
        design, np.square(normed).sum(axis=1), rcond=np.finfo(float).eps
    )

    center = 0.5 * solution[:2]
    radius = np.sqrt(solution[2] + np.square(center).sum())
    return radius * scale, center * scale + offset
