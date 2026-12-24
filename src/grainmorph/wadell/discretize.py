import math

import numpy as np

from ..jit import jit

# Points per block in the search for the farthest one.
BLOCK = 16


def orient_boundary(boundary):
    # Discretization depends on where the boundary starts and which way it runs.
    # Both are taken from the shape, so a turned or mirrored mask measures the same:
    # start at the farthest point and run toward the half that stays farther out.
    boundary, dist = _start_at_farthest(boundary)
    # A ramp, unlike a sine, also tells the two ways apart on a rectangle.
    weight = len(boundary) / 2 - np.arange(len(boundary))
    weight[0] = 0.0
    # Left to NumPy: on a symmetric shape the sum is rounding noise, so another order
    # of adding would change the direction and with it the result.
    if np.dot(dist, weight) < 0.0:
        boundary = np.concatenate((boundary[:1], boundary[:0:-1]))
    return boundary


@jit
def _start_at_farthest(boundary):
    """The boundary from its point farthest from the centroid on, and all distances."""
    num = len(boundary)
    cx = cy = 0.0
    for i in range(num):
        cx += boundary[i, 0]
        cy += boundary[i, 1]
    cx /= num
    cy /= num

    dist = np.empty(num)
    farthest = -1.0
    start = 0
    for i in range(num):
        dx, dy = boundary[i, 0] - cx, boundary[i, 1] - cy
        # Not math.hypot, which rounds in another way.
        dist[i] = math.sqrt(dx * dx + dy * dy)
        # Rounding lets equally far points tie in spite of floating-point noise.
        rounded = np.rint(dist[i] * 1e6)
        if rounded > farthest:
            farthest = rounded
            start = i
    order = (np.arange(num) + start) % num
    return boundary[order], dist[order]


@jit
def discretize_boundary(boundary, max_dev_thresh):
    num = len(boundary)
    x = np.append(boundary[:, 0], boundary[0, 0])
    y = np.append(boundary[:, 1], boundary[0, 1])
    bulge = _measure_bulges(x, y)
    keep = np.zeros(num, np.int64)
    count = 1

    start, end = 0, num
    while start < num:
        dev, idx = _find_farthest(x, y, bulge, start, end)
        # A peak at either end would not shrink the segment.
        while dev > max_dev_thresh and start < idx < end:
            end = idx
            dev, idx = _find_farthest(x, y, bulge, start, end)

        if end < num:
            keep[count] = end
            count += 1
        start, end = end, num

    return boundary[keep[:count]]


@jit
def _measure_bulges(x, y):
    """How far the points of each block stray from the chord between its ends."""
    bulge = np.empty((len(x) - 1) // BLOCK)
    for b in range(len(bulge)):
        i = b * BLOCK
        dx, dy = (x[i + BLOCK] - x[i]) / BLOCK, (y[i + BLOCK] - y[i]) / BLOCK
        dist_sq = 0.0
        for k in range(1, BLOCK):
            u, v = x[i] + k * dx - x[i + k], y[i] + k * dy - y[i + k]
            dist_sq = max(dist_sq, u * u + v * v)
        # The margin covers rounding.
        bulge[b] = math.sqrt(dist_sq) + 1e-6
    return bulge


@jit
def _find_farthest(x, y, bulge, start, end):
    """What find_max_deviation finds between two points of the boundary, without a
    look at the blocks that cannot hold it.
    """
    x0, y0, x1, y1 = x[start], y[start], x[end], y[end]
    dx, dy = x1 - x0, y0 - y1
    chord_sq = dx * dx + dy * dy
    first, last = -(-start // BLOCK), end // BLOCK
    if last - first < 3 or chord_sq < 1e-12:
        dev, idx = find_max_deviation(
            x[start : end + 1], y[start : end + 1], x0, y0, x1, y1
        )
        return dev, start + idx

    chord = math.sqrt(chord_sq)
    offset = y1 * x0 - y0 * x1
    reached = 0.0
    for i in range(first * BLOCK, last * BLOCK + 1, BLOCK):
        reached = max(reached, abs(dy * x[i] + dx * y[i] + offset))
    # Distance to a line is convex: along the chord of a block it is highest at an
    # end, and the points stray from that chord by no more than the bulge.
    best, idx = _scan(x, y, start, first * BLOCK, dy, dx, offset, -1.0, start)
    after = abs(dy * x[first * BLOCK] + dx * y[first * BLOCK] + offset)
    for b in range(first, last):
        i = (b + 1) * BLOCK
        before, after = after, abs(dy * x[i] + dx * y[i] + offset)
        if max(before, after) + bulge[b] * chord >= max(best, reached):
            best, idx = _scan(x, y, i - BLOCK, i, dy, dx, offset, best, idx)
    best, idx = _scan(x, y, last * BLOCK, end + 1, dy, dx, offset, best, idx)
    return best / chord, idx


@jit
def find_max_deviation(x, y, x0, y0, x1, y1):
    dx = x1 - x0
    dy = y0 - y1
    chord_sq = dx * dx + dy * dy

    if chord_sq < 1e-12:
        best = -1.0
        idx = 0
        for i in range(len(x)):
            dist_sq = (x[i] - x0) ** 2 + (y[i] - y0) ** 2
            if dist_sq > best:
                best = dist_sq
                idx = i
        return math.sqrt(best), idx

    offset = y1 * x0 - y0 * x1
    best, idx = _scan(x, y, 0, len(x), dy, dx, offset, -1.0, 0)
    return best / math.sqrt(chord_sq), idx


@jit
def _scan(x, y, begin, end, dy, dx, offset, best, idx):
    # On symmetric shapes the last bit decides ties, so the order of adding matters.
    for i in range(begin, end):
        dist = abs(dy * x[i] + dx * y[i] + offset)
        if dist > best:
            best = dist
            idx = i
    return best, idx
