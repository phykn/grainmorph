import numpy as np
import pytest

from grainmorph.wadell.discretize import discretize_boundary, find_max_deviation


def _discretize_by_full_scans(boundary, max_dev_thresh):
    closed = np.concatenate([boundary, boundary[:1]])
    keep = [0]
    start, end = 0, len(boundary)
    while start < len(boundary):
        while True:
            x, y = closed[start : end + 1].T
            dev, idx = find_max_deviation(x, y, x[0], y[0], x[-1], y[-1])
            if not (dev > max_dev_thresh and 0 < idx < end - start):
                break
            end = start + idx
        if end < len(boundary):
            keep.append(end)
        start, end = end, len(boundary)
    return boundary[keep]


def test_discretize_keeps_exactly_the_corners_of_a_square():
    side = np.arange(10.0)
    zeros = np.zeros(10)
    boundary = np.concatenate(
        [
            np.stack([side, zeros], 1),
            np.stack([zeros + 10, side], 1),
            np.stack([10 - side, zeros + 10], 1),
            np.stack([zeros, 10 - side], 1),
        ]
    )

    keypoints = discretize_boundary(boundary, 0.3)

    assert keypoints.tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]


@pytest.mark.parametrize("angle", [0, 30, 90, 135])
@pytest.mark.parametrize("offset", [(0, 0), (13, -7)])
def test_max_deviation_is_invariant_to_rigid_transforms(angle, offset):
    points = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]])
    theta = np.deg2rad(angle)
    axes = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    x, y = (points @ axes.T + offset).T

    deviation, idx = find_max_deviation(x, y, x[0], y[0], x[-1], y[-1])

    assert deviation == pytest.approx(2.0)
    assert idx == 1


def test_max_deviation_with_coincident_endpoints():
    x = np.array([1.0, 4.0, 1.0])
    y = np.array([2.0, 6.0, 2.0])

    assert find_max_deviation(x, y, 1.0, 2.0, 1.0, 2.0) == (5.0, 1)


@pytest.mark.parametrize("max_dev_thresh", [0.0, 0.3, 4.0])
@pytest.mark.parametrize("num", [3, 47, 48, 500, 2000])
def test_discretize_matches_full_scans(num, max_dev_thresh):
    rng = np.random.default_rng(num)
    angle = np.arange(num) * 2 * np.pi / num
    boundaries = []
    for noise in (0.0, 0.2, 5.0):
        radius = num / 6 * (1 + 0.2 * np.cos(3 * angle)) + rng.normal(0, noise, num)
        smooth = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
        # Whole coordinates make many points equally far from a chord.
        boundaries += [smooth, np.rint(smooth)]

    for i, boundary in enumerate(boundaries):
        np.testing.assert_array_equal(
            discretize_boundary(boundary, max_dev_thresh),
            _discretize_by_full_scans(boundary, max_dev_thresh),
            err_msg=str(i),
        )


def test_discretize_matches_full_scans_in_rounding_noise():
    # On a line there and back all deviations are noise, and a peak at the end point
    # stops the split.
    steps = np.abs(np.arange(500) - 250.0)
    for seed in range(40):
        slope, origin = np.random.default_rng(seed).normal(size=(2, 2))
        boundary = np.outer(steps, slope) + origin

        np.testing.assert_array_equal(
            discretize_boundary(boundary, 0.0),
            _discretize_by_full_scans(boundary, 0.0),
            err_msg=str(seed),
        )
