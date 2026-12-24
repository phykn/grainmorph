import math

import cv2
import numpy as np

from .jit import jit

# Rounding the short side to pixels costs at most half a pixel, 2.5% at this size.
MIN_SIDE = 20

# Coverage that keeps a downscaled pixel; the margin keeps half-covered ones in.
COVERED = 0.5 - 1e-4


def prepare_mask(mask, target_dim, top=0):
    """The final mask with its scale and offsets; top is the image row of the first
    row of the given mask.
    """
    # From the runs of ones, their (row, start, end) spans, to the final mask the cost
    # follows the outline instead of the area.
    runs, x, y, w, h = _keep_largest(_find_runs(mask))
    y += top
    runs = _fill_holes(runs, w, h)

    size = (w, h)
    scale = 1.0
    # The short side lands on a whole number of pixels, so both axes shrink alike.
    side = min(w, h)
    small_side = max(side * target_dim // max(w, h), min(MIN_SIDE, target_dim))
    if 1 < small_side < side:
        small_size = (round(w * small_side / side), round(h * small_side / side))
        small = _resize_runs(runs, size, small_size)
        # A mask that downscaling would split or erase keeps its size.
        if len(small) > 0 and not _label_runs(small).any():
            runs = _fill_holes(small, *small_size)
            size = small_size
            scale = side / small_side

    # Both grids share their center; coordinates count from the first pixel center.
    offset_x = x + (w - 1 - scale * (size[0] - 1)) / 2.0
    offset_y = y + (h - 1 - scale * (size[1] - 1)) / 2.0
    return _draw_runs(runs, *size), scale, offset_x, offset_y


def trace_boundary(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return contours[0].reshape(-1, 2)


def _find_runs(mask):
    padded = cv2.copyMakeBorder(mask, 0, 0, 1, 1, cv2.BORDER_CONSTANT).view(bool)
    changes = (padded[:, 1:] != padded[:, :-1]).view(np.uint8)
    # Changes come as (x, y) in raster order, a start and an end in turn.
    points = cv2.findNonZero(changes)
    if points is None:
        return np.empty((0, 3), np.int32)
    return points.reshape(-1, 4).take([1, 0, 2], axis=1)


@jit
def _label_runs(runs):
    """Index of the first run of the 4-connected component each run belongs to."""
    root = np.arange(len(runs))
    above = 0
    for i in range(len(runs)):
        row, start, end = runs[i, 0], runs[i, 1], runs[i, 2]
        while runs[above, 0] < row - 1 or (
            runs[above, 0] == row - 1 and runs[above, 2] <= start
        ):
            above += 1
        j = above
        while runs[j, 0] == row - 1 and runs[j, 1] < end:
            a, b = _find_root(root, i), _find_root(root, j)
            root[max(a, b)] = min(a, b)
            j += 1
    for i in range(len(runs)):
        root[i] = root[root[i]]
    return root


@jit
def _find_root(root, i):
    while root[i] != i:
        root[i] = root[root[i]]
        i = root[i]
    return i


@jit
def _keep_largest(runs):
    """Runs of the largest component in its own box, and that box as x, y, w, h."""
    root = _label_runs(runs)
    area = np.zeros(len(runs), np.int64)
    for i in range(len(runs)):
        area[root[i]] += runs[i, 2] - runs[i, 1]
    kept = runs[root == np.argmax(area)]
    x, y = kept[:, 1].min(), kept[0, 0]
    w, h = kept[:, 2].max() - x, kept[-1, 0] - y + 1
    kept[:, 0] -= y
    kept[:, 1:] -= x
    return kept, x, y, w, h


@jit
def _fill_holes(runs, w, h):
    # Background 4-connected to the padded border stays empty; the rest are holes.
    background = _complement(runs, w, h)
    outside = background[_label_runs(background) == 0]
    return _complement(outside, w, h)


@jit
def _complement(runs, w, h):
    """Runs of everything else on the grid padded by one pixel."""
    rest = np.empty((len(runs) + h + 2, 3), np.int32)
    count = 0
    k = 0
    for row in range(-1, h + 1):
        start = -1
        while k < len(runs) and runs[k, 0] == row:
            if runs[k, 1] > start:
                rest[count, 0], rest[count, 1], rest[count, 2] = row, start, runs[k, 1]
                count += 1
            start = runs[k, 2]
            k += 1
        if start < w + 1:
            rest[count, 0], rest[count, 1], rest[count, 2] = row, start, w + 1
            count += 1
    return rest[:count]


def _resize_runs(runs, size, small_size):
    # Area averaging keeps the outline smooth; nearest sampling would make it
    # a staircase whose length changes circularity.
    small, is_clear = _downscale(runs, size, small_size)
    if not is_clear:
        # Too close to call: such a pixel falls the way cv2.resize rounds it.
        mask = _draw_runs(runs, *size).astype(np.float32)
        mask = cv2.resize(mask, small_size, interpolation=cv2.INTER_AREA)
        small = _find_runs((mask >= COVERED).view(np.uint8))
    return small


@jit
def _downscale(runs, size, small_size):
    """Runs of the pixels that cv2.INTER_AREA leaves covered, and whether each is
    farther from the threshold than OpenCV's rounding reaches.
    """
    w, h = small_size
    cell_x, before_x, total_x = _area_weights(size[0], w)
    cell_y, before_y, total_y = _area_weights(size[1], h)

    # Each end of a run changes the cell it falls in by a part of the row's weight
    # and every cell after it by all of it.
    partial = np.zeros((h, w + 1))
    after = np.zeros((h, w + 2))
    for k in range(len(runs)):
        row = runs[k, 0]
        for i in range(cell_y[row], min(cell_y[row + 1] + 1, h)):
            low = before_y[row] if i == cell_y[row] else 0.0
            high = before_y[row + 1] if i == cell_y[row + 1] else total_y[i]
            for x, weight in ((runs[k, 1], high - low), (runs[k, 2], low - high)):
                j = cell_x[x]
                partial[i, j] += weight * (total_x[j] - before_x[x])
                after[i, j + 1] += weight

    # OpenCV sums in float32 and so rounds once per pixel along either axis, by at
    # most 2**-25 below a sum of 1.
    margin = (size[0] / w + size[1] / h + 8) * 2.0**-25
    small = np.empty((h * (w + 1), 3), np.int32)
    count = 0
    is_clear = True
    for i in range(h):
        weight = 0.0
        inside = False
        for j in range(w + 1):
            weight += after[i, j]
            coverage = weight * total_x[j] + partial[i, j]
            if abs(coverage - COVERED) < margin:
                is_clear = False
            covered = coverage >= COVERED
            if covered and not inside:
                small[count, 0], small[count, 1] = i, j
            elif inside and not covered:
                small[count, 2] = j
                count += 1
            inside = covered
    return small[:count], is_clear


@jit
def _area_weights(size, small):
    """The weights of cv2.INTER_AREA along one axis.

    For every pixel edge, the cell it lies in and the weight of that cell before the
    edge; for every cell, its total weight.
    """
    cell = np.full(size + 1, small)
    before = np.zeros(size + 1)
    total = np.zeros(small + 1)
    scale = 1.0 / (small / size)
    for i in range(small):
        low = i * scale
        high = low + scale
        width = min(scale, size - low)
        last = min(math.floor(high), size - 1)
        first = min(math.ceil(low), last)
        # OpenCV drops overlaps this thin and keeps its weights in float32.
        if first - low > 1e-3:
            total[i] = np.float32((first - low) / width)
        for x in range(first, last + 1):
            cell[x], before[x] = i, total[i]
            overlap = 1.0 if x < last else min(high - last, 1.0, width)
            if overlap > 1e-3:
                total[i] += np.float32(overlap / width)
    return cell, before, total


@jit
def _draw_runs(runs, w, h):
    mask = np.zeros((h, w), np.uint8)
    for k in range(len(runs)):
        mask[runs[k, 0], runs[k, 1] : runs[k, 2]] = 1
    return mask


def restore_coordinates(results, scale, offset_x, offset_y):
    sphericity = results.get("sphericity")
    if sphericity:
        for key in ("inscribed", "enclosing"):
            circle = sphericity[key]
            circle["x"] = float(circle["x"] * scale + offset_x)
            circle["y"] = float(circle["y"] * scale + offset_y)
            circle["r"] = float(circle["r"] * scale)

    aspect_ratio = results.get("aspect_ratio")
    if aspect_ratio:
        ellipse = aspect_ratio["ellipse"]
        ellipse["x"] = float(ellipse["x"] * scale + offset_x)
        ellipse["y"] = float(ellipse["y"] * scale + offset_y)
        for key in ("major", "minor"):
            ellipse[key] = float(ellipse[key] * scale)
        ellipse["bbox"] = [
            [float(x * scale + offset_x), float(y * scale + offset_y)]
            for x, y in ellipse["bbox"]
        ]
