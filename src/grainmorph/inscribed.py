import math

import cv2
import numpy as np

from .jit import jit

# Beyond every pixel, with a square that fits in int64.
FAR = 2**30


def find_inscribed_circle(mask, *, boundary=None):
    if boundary is None:
        # All contours: a mask that is not prepared may have holes or more components.
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        boundary = np.concatenate(contours).reshape(-1, 2)
    # Doubling the grid moves pixel centers to quarter pixels, and averaging tied
    # neighbors reaches half pixels, which matters for straight edges.
    cover = _cover_background(np.ascontiguousarray(mask), boundary)
    dist_sq, ys, xs = _find_deepest(cover, max(mask.shape))
    y, x = _average_near_mean(ys, xs)
    if math.isnan(y):
        # Separate tied regions, as in a dumbbell, leave no tied pixel near their mean.
        y, x = _find_nearest_to_centroid(mask, ys, xs)
    # Fine pixel i, counted from one, is centered at (i - 1) / 2 - 0.25.
    return {
        "x": (x - 1) / 2 - 0.25,
        "y": (y - 1) / 2 - 0.25,
        # In float32, the precision of OpenCV's distance transform.
        "r": float(np.sqrt(np.float32(dist_sq))) / 2,
    }


def _find_nearest_to_centroid(mask, ys, xs):
    # Pixel i becomes the fine pixels 2i and 2i + 1. The sums are whole numbers, so
    # each quotient rounds as with the moments of the doubled mask.
    m = cv2.moments(mask, binaryImage=True)
    area = 4 * m["m00"]
    cx = (8 * m["m10"] + 2 * m["m00"]) / area + 1
    cy = (8 * m["m01"] + 2 * m["m00"]) / area + 1
    # In raster order, so that the first of equally near pixels wins.
    order = np.lexsort((xs, ys))
    ys, xs = ys[order], xs[order]
    nearest = np.argmin(np.square(ys - cy) + np.square(xs - cx))
    return float(ys[nearest]), float(xs[nearest])


@jit
def _cover_background(mask, boundary):
    """Rectangles that together make up the background, in pixels of the doubled grid:
    the first column, last column, first row, and last row of each.
    """
    h, w = mask.shape
    first = np.full(h, w)
    last = np.full(h, -1)
    for k in range(len(boundary)):
        x, y = boundary[k, 0], boundary[k, 1]
        first[y] = min(first[y], x)
        last[y] = max(last[y], x)

    cover = np.empty((4, 2 * h + 2 + len(boundary)), np.int64)
    count = _append(cover, 0, -1, FAR, -1, -1)
    count = _append(cover, count, -1, FAR, 2 * h, FAR)
    count = _cover_sides(cover, count, first, last)
    count = _cover_gaps(cover, count, mask, boundary, first)
    return cover[:, :count].copy()


@jit
def _cover_sides(cover, count, first, last):
    """Beside the particle every row's rectangle reaches as far up and down as it can,
    so that a single one rules out a large empty cell.
    """
    h = len(first)
    for is_left in (True, False):
        edge = first if is_left else -last
        above, below = _find_lower(edge)
        for y in range(h):
            if y > 0 and edge[y] == edge[y - 1]:
                continue
            top = 2 * above[y] + 2
            bottom = 2 * below[y] - 1 if below[y] < h else FAR
            if is_left:
                count = _append(cover, count, -1, 2 * first[y] - 1, top, bottom)
            else:
                count = _append(cover, count, 2 * last[y] + 2, FAR, top, bottom)
    return count


@jit
def _cover_gaps(cover, count, mask, boundary, first):
    """A gap between two parts of a row ends at a boundary pixel. If the last gap that
    ended in this column is as wide and in the next row, its rectangle grows.
    """
    latest = np.zeros(mask.shape[1], np.int64)
    for k in range(len(boundary)):
        x, y = boundary[k, 0], boundary[k, 1]
        start = x
        while start > first[y] and mask[y, start - 1] == 0:
            start -= 1
        if start == x:
            continue
        j = latest[x]
        if cover[0, j] == 2 * start and cover[2, j] - 2 <= 2 * y <= cover[3, j] + 1:
            cover[2, j] = min(cover[2, j], 2 * y)
            cover[3, j] = max(cover[3, j], 2 * y + 1)
        else:
            latest[x] = count
            count = _append(cover, count, 2 * start, 2 * x - 1, 2 * y, 2 * y + 1)
    return count


@jit
def _find_lower(values):
    """Index of the nearest lower value before and after each one."""
    num = len(values)
    before = np.empty(num, np.int64)
    after = np.empty(num, np.int64)
    for i in range(num):
        k = i - 1
        while k >= 0 and values[k] >= values[i]:
            k = before[k]
        before[i] = k
    for i in range(num - 1, -1, -1):
        k = i + 1
        while k < num and values[k] >= values[i]:
            k = after[k]
        after[i] = k
    return before, after


@jit
def _append(cover, count, left, right, top, bottom):
    cover[0, count] = left
    cover[1, count] = right
    cover[2, count] = top
    cover[3, count] = bottom
    return count + 1


@jit
def _find_deepest(cover, extent):
    """Pixels of the doubled grid farthest from the background, counted from one,
    with their squared distance to it.

    The maximum of a distance transform, found by splitting square cells and dropping
    those that cannot reach it.
    """
    levels = 0
    while 2**levels < 2 * extent:
        levels += 1

    # The background that matters to a cell is a part of what mattered to its parent
    # and is stored right behind it.
    num = cover.shape[1]
    near = np.empty((4, num * (levels + 1)), np.int64)
    near[:, :num] = cover
    ends = np.zeros(levels + 2, np.int64)
    ends[1] = num

    cells = np.empty((4 * levels + 4, 4), np.int64)
    cells[0] = 0, 0, 0, FAR * FAR
    top = 1
    best = 1
    ys = np.empty(16, np.int64)
    xs = np.empty(16, np.int64)
    count = 0
    while top > 0:
        top -= 1
        x, y, level, limit = cells[top]
        if limit < best:
            continue
        size = 2 ** (levels - level)
        begin = ends[level + 1]
        end = _keep_near(near, ends[level], begin, x, y, size, limit)
        ends[level + 2] = end

        half = size // 2
        bottom = top
        for i in range(4):
            u, v = x + i % 2 * half, y + i // 2 * half
            limit = _limit_depth(near, begin, end, u, v, half)
            if limit < best:
                continue
            if half == 1:
                if limit > best:
                    best = limit
                    count = 0
                if count == len(ys):
                    ys = np.append(ys, np.empty(count, np.int64))
                    xs = np.append(xs, np.empty(count, np.int64))
                ys[count], xs[count] = v + 1, u + 1
                count += 1
                continue
            # The most promising cell goes on top, to raise the bar early.
            k = top
            while k > bottom and cells[k - 1, 3] > limit:
                cells[k] = cells[k - 1]
                k -= 1
            cells[k] = u, v, level + 1, limit
            top += 1

    return best, ys[:count], xs[:count]


@jit
def _keep_near(near, begin, end, x, y, size, limit):
    """Copy the rectangles within the limit of the cell behind the others."""
    count = end
    for k in range(begin, end):
        left, right, top, bottom = near[0, k], near[1, k], near[2, k], near[3, k]
        dx = max(left - (x + size - 1), x - right, 0)
        dy = max(top - (y + size - 1), y - bottom, 0)
        if dx * dx + dy * dy <= limit:
            count = _append(near, count, left, right, top, bottom)
    return count


@jit
def _limit_depth(near, begin, end, x, y, size):
    """The squared distance to the background that no pixel of the cell exceeds;
    for a cell of one pixel, its distance.
    """
    limit = FAR * FAR
    for k in range(begin, end):
        dx = max(near[0, k] - x, x + size - 1 - near[1, k], 0)
        dy = max(near[2, k] - y, y + size - 1 - near[3, k], 0)
        limit = min(limit, dx * dx + dy * dy)
    return limit


@jit
def _average_near_mean(ys, xs):
    # A symmetric shape ties around its middle, so the tied pixels next to their
    # mean average to it.
    near = (np.abs(ys - ys.mean()) <= 1) & (np.abs(xs - xs.mean()) <= 1)
    if not near.any():
        return np.nan, np.nan
    return ys[near].mean(), xs[near].mean()
