import cv2
import numpy as np

from grainmorph.inscribed import (
    _cover_background,
    _find_deepest,
    find_inscribed_circle,
)
from grainmorph.mask import prepare_mask, trace_boundary


def _create_masks():
    rng = np.random.default_rng(0)
    for shape in ((1, 1), (1, 9), (4, 5), (30, 41), (90, 70)):
        for density in (0.6, 0.8, 0.97):
            mask = rng.random(shape) < density
            mask[0, 0] = True
            yield mask
    for sigma in (3, 8, 15):
        noise = cv2.GaussianBlur(rng.standard_normal((150, 210)), (0, 0), sigma)
        yield noise > 0
    comb = np.ones((60, 120), dtype=bool)
    comb[8:, ::7] = False
    yield comb
    yield comb.T
    for ends in (((3, 5), (180, 97)), ((3, 90), (180, 88)), ((10, 3), (90, 190))):
        yield cv2.line(np.zeros((200, 200), dtype=np.uint8), *ends, 1, 5)


def test_deepest_pixels_match_the_distance_transform():
    for i, mask in enumerate(_create_masks()):
        mask, *_ = prepare_mask(mask.astype(np.uint8), 384)
        fine = cv2.resize(mask, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        dist = cv2.distanceTransform(
            np.pad(fine, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )

        # On some processors OpenCV's square roots are off in the last bit.
        expected_sq = np.rint(np.square(dist, dtype=np.float64))

        cover = _cover_background(mask, trace_boundary(mask))
        dist_sq, ys, xs = _find_deepest(cover, max(mask.shape))

        assert dist_sq == expected_sq.max(), i
        order = np.lexsort((xs, ys))
        np.testing.assert_array_equal(
            np.stack([ys, xs], axis=1)[order],
            np.argwhere(expected_sq == expected_sq.max()),
            err_msg=str(i),
        )


def test_mask_with_holes_and_more_components():
    noise = np.random.default_rng(0).standard_normal((120, 160))
    mask = (cv2.GaussianBlur(noise, (0, 0), 5) > -0.03).astype(np.uint8)
    fine = cv2.resize(mask, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    dist = cv2.distanceTransform(np.pad(fine, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    assert cv2.connectedComponents(mask)[0] > 2
    assert cv2.connectedComponents(1 - mask, connectivity=4)[0] > 2
    # The outer contour alone would miss the holes.
    assert find_inscribed_circle(mask)["r"] == float(dist.max()) / 2


def test_first_of_two_equal_disks_wins():
    mask = np.zeros((33, 99), dtype=np.uint8)
    cv2.circle(mask, (16, 16), 14, 1, -1)
    cv2.circle(mask, (82, 16), 14, 1, -1)
    mask[14:19, 16:82] = 1

    assert find_inscribed_circle(mask)["x"] < 49


def test_separate_ties_resolve_by_the_centroid_of_the_doubled_mask():
    rng = np.random.default_rng(0)
    checked = 0
    for i in range(150):
        box = cv2.boxPoints(((50, 50), rng.uniform(15, 65, 2), rng.uniform(0, 90)))
        mask = np.zeros((101, 101), dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(box).astype(np.int32)], 1)
        fine = cv2.resize(mask, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        dist = cv2.distanceTransform(fine, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        tied = np.argwhere(dist == dist.max())
        if (np.abs(tied - tied.mean(axis=0)) <= 1).all(axis=1).any():
            continue

        circle = find_inscribed_circle(mask)

        m = cv2.moments(fine, binaryImage=True)
        centroid = np.array([m["m01"], m["m10"]]) / m["m00"]
        y, x = tied[np.argmin(np.square(tied - centroid).sum(axis=1))]
        assert (circle["x"], circle["y"]) == (x / 2 - 0.25, y / 2 - 0.25), i
        checked += 1
    assert checked > 50


def test_radius_has_the_precision_of_the_distance_transform():
    plus = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

    assert find_inscribed_circle(plus)["r"] == float(np.float32(np.sqrt(2))) / 2
